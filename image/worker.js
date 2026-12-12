// image/worker.js
//
// SD-Turbo text-to-image (512x512) on WebGPU, in its own module worker so the
// chat stays smooth. Its onnxruntime-web is separate from the one inside
// transformers.js (own module, own wasm, own GPUDevice).
// Based on the onnxruntime-web SD-Turbo demo (github.com/guschmue/ort-webgpu).
// Messages in:  { type: 'generate', id, prompt, steps, seed } | { type: 'cancel' } | { type: 'download', id }
// Messages out: { type: 'progress', id, phase: 'download'|'step', loaded, total } |
//               { type: 'done', id, blob (null when cancelled) } | { type: 'error', id, message }

import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/ort.webgpu.min.mjs';
import { AutoTokenizer, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/';
ort.env.logLevel = 'error';
env.allowLocalModels = false;

const BASE = 'https://huggingface.co/schmuell/sd-turbo-ort-web/resolve/main/';
const TOKENIZER = 'Xenova/clip-vit-base-patch16'; // same CLIP tokenizer as the demo
// Sizes from the Hugging Face file list. ponytail: hardcoded, update if the repo changes.
const FILES = { text_encoder: 681393168, unet: 1733430199, vae_decoder: 99094314 };
const TOTAL = Object.values(FILES).reduce((a, b) => a + b, 0);
const SHAPES = { // the demo's free-dimension overrides
    text_encoder: { batch_size: 1 },
    unet: { batch_size: 1, num_channels: 4, height: 64, width: 64, sequence_length: 77 },
    vae_decoder: { batch_size: 1, num_channels_latent: 4, height_latent: 64, width_latent: 64 }
};
const CACHE = 'transformers-cache'; // sw.js keeps caches with this name across versions
const P = 4 * 64 * 64, SIZE = 512, VAE_SCALE = 0.18215;

// Euler sigmas of the SD 2.1 schedule (scaled_linear, 1000 steps, "trailing" spacing).
const SIGMA = (() => {
    let ac = 1;
    return Array.from({ length: 1000 }, (_, i) => {
        const s = Math.sqrt(0.00085) + (Math.sqrt(0.012) - Math.sqrt(0.00085)) * i / 999;
        ac *= 1 - s * s;
        return Math.sqrt((1 - ac) / ac);
    });
})();

// Free the old Chitra Tiny files (744 MB) that earlier versions cached.
async function dropOldModel() {
    const cache = await caches.open(CACHE);
    for (const req of await cache.keys()) if (req.url.includes('Chitra-Tiny')) await cache.delete(req);
}

let model = null;      // { tok, enc, unet, vae } once loaded
let loading = null;    // load promise, shared by requests that arrive mid-load
let current = null;   // id of the request that may run; a newer request or a cancel stops older ones

// One file: from Cache Storage, or streamed from the network into one buffer.
async function fetchModel(name, done, report) {
    const url = `${BASE}${name}/model.onnx`;
    const cache = await caches.open(CACHE);
    const hit = await cache.match(url);
    if (hit) return new Uint8Array(await hit.arrayBuffer());

    const res = await fetch(url);
    if (!res.ok) throw new Error(`Download failed (${res.status}) for ${name}`);
    const size = Number(res.headers.get('content-length')) || FILES[name];
    const buf = new Uint8Array(size);
    const reader = res.body.getReader();
    let got = 0;
    for (;;) {
        const { done: end, value } = await reader.read();
        if (end) break;
        if (got + value.length > size) throw new Error(`${name}: more bytes than expected`);
        buf.set(value, got);
        got += value.length;
        report(done + got);
    }
    if (got !== size) throw new Error(`${name}: download incomplete (${got} of ${size} bytes)`);
    try {
        await cache.put(url, new Response(buf, { headers: { 'content-type': 'application/octet-stream' } }));
    } catch (e) {
        console.warn('[image] Could not cache', name, '- it will download again next time:', e);
    }
    return buf;
}

async function load(report) {
    const adapter = navigator.gpu && await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('Image generation needs WebGPU, which this browser does not offer.');
    await dropOldModel();
    const tok = await AutoTokenizer.from_pretrained(TOKENIZER);
    const sessions = {};
    let done = 0;
    // One at a time: the WebGPU EP fails on concurrent create, and each buffer is freed before the next.
    for (const name of Object.keys(FILES)) {
        let bytes = await fetchModel(name, done, report);
        sessions[name] = await ort.InferenceSession.create(bytes, {
            executionProviders: ['webgpu'],
            freeDimensionOverrides: SHAPES[name],
            enableMemPattern: false,
            enableCpuMemArena: false,
            extra: { session: { // the demo's settings: keep the 1.7 GB UNet from being copied twice
                disable_prepacking: '1',
                use_device_allocator_for_initializers: '1',
                use_ort_model_bytes_directly: '1',
                use_ort_model_bytes_for_initializers: '1'
            } }
        });
        bytes = null;
        done += FILES[name];
        report(done);
    }
    return { tok, enc: sessions.text_encoder, unet: sessions.unet, vae: sessions.vae_decoder };
}

function mulberry32(a) {
    return () => {
        a |= 0; a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

// Euler sampling, no guidance (SD-Turbo is trained for 1-4 steps without it). One image.
async function generate({ id, prompt, steps = 2, seed }, post) {
    steps = Math.min(4, Math.max(1, steps | 0));
    const e = model.tok(prompt, { max_length: 77, truncation: true });
    const ids = new Int32Array(77); // padded with 0 ("!"), the SD 2.1 pad token; the UNet expects 77
    ids.set(Array.from(e.input_ids.data, Number));
    const { last_hidden_state: text } = await model.enc.run({ input_ids: new ort.Tensor('int32', ids, [1, ids.length]) });

    const ts = Array.from({ length: steps }, (_, i) => Math.round(1000 - i * 1000 / steps) - 1);
    const u = mulberry32(seed ?? (Math.random() * 2 ** 32) >>> 0);
    const x = new Float32Array(P);
    for (let i = 0; i < P; i++) x[i] = SIGMA[999] * Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u()); // 1-u: never log(0)

    const xin = new Float32Array(P);
    for (let s = 0; s < steps; s++) {
        if (current !== id) { text.dispose?.(); return null; }
        const sigma = SIGMA[ts[s]], next = s + 1 < steps ? SIGMA[ts[s + 1]] : 0;
        const k = 1 / Math.sqrt(sigma * sigma + 1);
        for (let i = 0; i < P; i++) xin[i] = x[i] * k;
        const { out_sample } = await model.unet.run({
            sample: new ort.Tensor('float32', xin, [1, 4, 64, 64]),
            timestep: new ort.Tensor('int64', [BigInt(ts[s])], [1]),
            encoder_hidden_states: text
        });
        const eps = out_sample.data;
        for (let i = 0; i < P; i++) x[i] += (next - sigma) * eps[i];
        out_sample.dispose?.();
        post({ type: 'progress', phase: 'step', loaded: s + 1, total: steps });
    }
    text.dispose?.();
    if (current !== id) return null;

    for (let i = 0; i < P; i++) x[i] /= VAE_SCALE;
    const { sample } = await model.vae.run({ latent_sample: new ort.Tensor('float32', x, [1, 4, 64, 64]) });
    const img = sample.data, N = SIZE * SIZE;
    const rgba = new Uint8ClampedArray(N * 4);
    for (let p = 0; p < N; p++) {
        rgba[p * 4] = Math.round(img[p] * 127.5 + 127.5);
        rgba[p * 4 + 1] = Math.round(img[N + p] * 127.5 + 127.5);
        rgba[p * 4 + 2] = Math.round(img[2 * N + p] * 127.5 + 127.5);
        rgba[p * 4 + 3] = 255;
    }
    sample.dispose?.();
    const canvas = new OffscreenCanvas(SIZE, SIZE);
    canvas.getContext('2d').putImageData(new ImageData(rgba, SIZE, SIZE), 0, 0);
    return canvas.convertToBlob({ type: 'image/png' });
}

self.onmessage = async ({ data }) => {
    if (data.type === 'cancel') { current = null; return; }
    const post = (m) => self.postMessage({ ...m, id: data.id });
    if (data.type === 'download') { // setup window: fill the cache, create no sessions
        try {
            await dropOldModel();
            let done = 0;
            for (const name of Object.keys(FILES)) {
                await fetchModel(name, done, (loaded) => post({ type: 'progress', loaded, total: TOTAL }));
                done += FILES[name];
                post({ type: 'progress', loaded: done, total: TOTAL });
            }
            await AutoTokenizer.from_pretrained(TOKENIZER); // tokenizer files go into the transformers.js cache
            post({ type: 'done', blob: null });
        } catch (e) { post({ type: 'error', message: e?.message || String(e) }); }
        return;
    }
    if (data.type !== 'generate') return;
    current = data.id;
    try {
        if (!model) {
            loading ??= load((loaded) => post({ type: 'progress', phase: 'download', loaded, total: TOTAL }));
            model = await loading;
        }
        const blob = await generate(data, post);
        post({ type: 'done', blob });
    } catch (e) {
        loading = null;
        post({ type: 'error', message: e?.message || String(e) });
    }
};
