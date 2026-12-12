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

    dlg.querySelector('[data-voice-size]').textContent = navigator.gpu ? '326 MB' : '92 MB';
    // The window stays until setup ends: block Esc, and reopen if the browser forces a close.
    dlg.addEventListener('cancel', (e) => e.preventDefault());
    dlg.addEventListener('close', () => { if (!finished) dlg.showModal(); });
    dlg.showModal();
    go.focus();

    const started = new Promise((resolve) => go.addEventListener('click', () => {
        if (dlg.dataset.state === 'error') return location.reload();
        dlg.dataset.state = 'loading';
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
        done() {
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
