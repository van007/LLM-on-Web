// onboarding/setup.js
//
// First-run setup window. It shows the model sizes before anything downloads,
// waits for the user to start, shows progress, and closes only when the app
// is ready. It opens only when the model files are not in the browser cache.

const HF = 'https://huggingface.co/';
// Download sizes in bytes, from the Hugging Face file list (q4 LLM, q8 embedder).
// ponytail: hardcoded, update when a model or dtype in app.js changes.
const MODELS = {
    llm:      { size: 668e6, probe: 'onnx-community/Qwen3.5-0.8B-ONNX/resolve/main/onnx/decoder_model_merged_q4.onnx_data' },
    embedder: { size: 55e6,  probe: 'onnx-community/granite-embedding-small-english-r2-ONNX/resolve/main/onnx/model_quantized.onnx_data' }
};
const MB = (b) => `${Math.round(b / 1e6)} MB`;
// Optional models: downloaded in the setup window only when the user ticks them.
const OPTIONAL = {
    tts:   { size: navigator.gpu ? 326e6 : 92e6 }, // fp32 on WebGPU, q8 on WASM (tts-engine.js)
    image: { size: 2514e6 }                        // SD-Turbo ONNX files (image/worker.js)
};
const CORE = Object.values(MODELS).reduce((a, m) => a + m.size, 0);

async function cached() {
    if (!('caches' in window)) return false;
    try {
        const hits = await Promise.all(Object.values(MODELS).map(m => caches.match(HF + m.probe)));
        return hits.every(Boolean);
    } catch { return false; }
}

// Returns null when the models are already cached. Otherwise opens the window
// and returns { started, progress(event), done(), fail() }.
export async function openSetup() {
    if (await cached()) return null;

    const dlg = document.getElementById('setupDialog');
    const go = dlg.querySelector('#setupGo');
    const status = dlg.querySelector('.setup-status');
    const row = (type) => dlg.querySelector(`[data-model="${type}"]`);
    let finished = false;

    row('tts').querySelector('[data-size]').textContent = MB(OPTIONAL.tts.size);
    if (!navigator.gpu) row('image').remove(); // image model needs WebGPU
    const picks = [...dlg.querySelectorAll('[data-opt]')];
    const chosen = () => picks.filter(c => c.checked).map(c => c.dataset.opt);
    const label = () => { go.textContent = `Download ${MB(CORE + chosen().reduce((a, t) => a + OPTIONAL[t].size, 0))}`; };
    picks.forEach(c => c.addEventListener('change', label));
    label();
    // The window stays until setup ends: block Esc, and reopen if the browser forces a close.
    dlg.addEventListener('cancel', (e) => e.preventDefault());
    dlg.addEventListener('close', () => { if (!finished) dlg.showModal(); });
    dlg.showModal();
    go.focus();

    const started = new Promise((resolve) => go.addEventListener('click', () => {
        if (dlg.dataset.state === 'error') return location.reload();
        dlg.dataset.state = 'loading';
        picks.forEach(c => { c.disabled = true; });
        go.disabled = true;
        go.textContent = 'Downloading…';
        status.textContent = 'Downloading. Keep this tab open.';
        resolve();
    }));

    return {
        started,
        progress(e) {
            const r = row(e.type);
            if (!r || r.dataset.done) return;
            const bar = r.querySelector('progress');
            if (e.status === 'progress' && e.loaded) {
                const v = Math.min(e.loaded / MODELS[e.type].size, 1);
                bar.value = v;
                r.querySelector('[data-size]').textContent = `${MB(v * MODELS[e.type].size)} of ${MB(MODELS[e.type].size)}`;
            } else if (e.status === 'ready') {
                bar.value = 1;
                r.dataset.done = '1';
                r.querySelector('[data-size]').textContent = 'Ready';
                if (Object.keys(MODELS).every(t => row(t).dataset.done)) status.textContent = 'Starting the models…';
            }
        },
        // Core models are ready: download the chosen optional models, then close.
        // A failed optional model does not block: it downloads again on first use.
        async done() {
            for (const type of chosen()) {
                const r = row(type);
                const bar = r.querySelector('progress');
                const size = r.querySelector('[data-size]');
                const show = (loaded, total) => { bar.value = Math.min(loaded / total, 1); size.textContent = `${MB(Math.min(loaded, total))} of ${MB(total)}`; };
                status.textContent = 'Downloading the optional models…';
                try {
                    if (type === 'tts') {
                        const { default: tts } = await import('../tts/tts-engine.js');
                        const files = {};
                        await tts.initialize((e) => {
                            if (e.status !== 'progress' || !e.total) return;
                            files[e.file] = e;
                            const all = Object.values(files);
                            show(all.reduce((a, f) => a + f.loaded, 0), Math.max(OPTIONAL.tts.size, all.reduce((a, f) => a + f.total, 0)));
                        });
                    } else {
                        const { downloadImageModel } = await import('../image/image-engine.js');
                        await downloadImageModel(show);
                    }
                    bar.value = 1;
                    r.dataset.done = '1';
                    size.textContent = 'Ready';
                } catch (err) {
                    console.warn('[setup] Optional model failed:', type, err);
                    size.textContent = 'Later';
                    r.querySelector('.setup-meta').textContent = 'Download stopped. It will try again on first use.';
                }
            }
            finished = true;
            dlg.close();
        },
        fail() {
            dlg.dataset.state = 'error';
            status.textContent = 'Setup stopped. Check your connection, then reload.';
            go.disabled = false;
            go.textContent = 'Reload';
            go.focus();
        }
    };
}
