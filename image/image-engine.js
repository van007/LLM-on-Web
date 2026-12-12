// image/image-engine.js
//
// Text-to-image with SD-Turbo (512x512, WebGPU only). The work runs in
// image/worker.js, started on the first request, like the lazy voice model.
// The model (~2.5 GB) downloads once and stays in Cache Storage.

let worker = null;
let nextId = 0;
export let imageLoaded = false; // true after the first image: the model is in memory

// True when the model files are already in Cache Storage (worker.js stores them there).
export async function imageCached() {
    try { return !!(await caches.match('https://huggingface.co/schmuell/sd-turbo-ort-web/resolve/main/unet/model.onnx')); } catch { return false; }
}

// True when this browser can run the image model (WebGPU with an adapter).
export async function imageSupported() {
    try { return !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch { return false; }
}

// Download the model files into Cache Storage only (no GPU memory). onProgress(loaded, total).
export function downloadImageModel(onProgress) {
    const w = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    return new Promise((resolve, reject) => {
        w.onmessage = ({ data }) => {
            if (data.type === 'progress') onProgress?.(data.loaded, data.total);
            else { w.terminate(); data.type === 'done' ? resolve() : reject(new Error(data.message)); }
        };
        w.onerror = (e) => { w.terminate(); reject(new Error(e.message || 'Image worker failed to start')); };
        w.postMessage({ type: 'download', id: 0 });
    });
}

// Returns a PNG Blob, or null when stopped. onProgress({ phase: 'download'|'step', loaded, total }).
export function generateImage(prompt, { signal, onProgress, steps = 2, seed } = {}) {
    if (!worker) {
        navigator.storage?.persist?.(); // 2.5 GB: ask the browser not to evict it
        worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    }
    const id = ++nextId;
    return new Promise((resolve, reject) => {
        const w = worker;
        const finish = () => { w.removeEventListener('message', onMessage); w.removeEventListener('error', onError); signal?.removeEventListener('abort', onAbort); };
        const onError = (e) => { finish(); if (worker === w) worker = null; reject(new Error(e.message || 'Image worker failed to start')); };
        const onAbort = () => { w.postMessage({ type: 'cancel' }); finish(); resolve(null); };
        const onMessage = ({ data }) => {
            if (data.id !== id) return;
            if (data.type === 'progress') onProgress?.(data);
            else if (data.type === 'done') { finish(); if (data.blob) imageLoaded = true; resolve(data.blob); }
            else if (data.type === 'error') { finish(); reject(new Error(data.message)); }
        };
        if (signal?.aborted) return resolve(null);
        signal?.addEventListener('abort', onAbort);
        w.addEventListener('message', onMessage);
        w.addEventListener('error', onError);
        w.postMessage({ type: 'generate', id, prompt, steps, seed });
    });
}
