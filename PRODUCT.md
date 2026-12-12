# Product

<!-- impeccable:product-schema 1 -->

> Inferred from CLAUDE.md, README.md and the workflow brief (no user interview was run). Treat each line as a confirmed-by-repository fact, not a user-approved one.

## Platform

web (installable PWA; desktop and mobile browsers)

## Users

People who want an AI assistant without sending their words or documents to a server: privacy-minded individuals, people on restricted or offline machines, and tinkerers curious about running models in the browser. They come to chat, ask questions about their own files, and have replies read aloud.

## Product Purpose

LLM on Web runs a language model, an embedding model and a text-to-speech model entirely in the browser. It offers chat, document Q&A through retrieval (RAG), speech playback and image generation (SD-Turbo, WebGPU only), all processed locally. Success: the models load, the reply streams, and nothing the user types or uploads leaves the device.

## Positioning

100% on-device. No backend, no account, no API key. After the first model download it works offline. A hosted chatbot cannot truthfully make this claim.

## Operating Context

- Mode: Operate. A working tool, used in sessions: load models (minutes on first run), chat, upload documents, tune generation, listen.
- First run downloads hundreds of MB of model files; status and progress must stay legible during that wait.
- Settings live in a side panel: backend (WebGPU/WASM), model choice, temperature, top-p, max tokens, RAG toggle and threshold, document upload and management, chat and cache actions.
- A first-launch guided tour and a header help menu explain the interface.
- Light and dark themes, following the system or a saved choice.

## Capabilities and Constraints

- Models: Qwen3.5-0.8B (LLM), Granite Embedding Small R2 (384-dim embeddings), Kokoro-82M v1.0 (TTS), SD-Turbo (images, WebGPU only).
- WebGPU with automatic WASM fallback. Streaming generation with stop.
- RAG over TXT, MD, PDF (and HTML, JSON, code via the parser); vectors in IndexedDB.
- TTS per assistant message with streaming for long replies; download a message as Markdown or its audio as WAV.
- Pure browser ES modules, no build step, no package manager; dependencies load from CDN (Transformers.js, kokoro-js, PDF.js).
- Requires cross-origin isolation (COOP/COEP require-corp): every asset must be same-origin or CORP-compatible. No new network hosts.
- Service worker precaches the app shell for offline use.
- Self-hosted fonts only (no third-party font origin).

## Brand Commitments

- Name: "LLM on Web".
- Privacy promise, stated plainly in the product: "A private assistant that runs entirely in your browser. No data ever leaves your device."
- Licence: MPL 2.0.

## Evidence on Hand

- Screenshots and a user guide: docs/USER_GUIDE.md, docs/images/.
- No users, testimonials, benchmarks or performance figures exist; do not invent them.
