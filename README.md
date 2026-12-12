<div align="center">
  <img src="assets/icons/icon.svg" alt="LLM on Web logo: a green speech bubble with a little sprout" width="112" height="112">
  <h1>LLM on Web</h1>
  <p><strong>Your own AI helper that lives inside your web browser.</strong></p>
  <p>No account. No server. Your words stay on your computer.</p>
  <p>
    <img src="https://img.shields.io/badge/Privacy-100%25%20on%20your%20device-2f6b4f?style=for-the-badge" alt="Privacy: 100% on your device">
    <img src="https://img.shields.io/badge/Works-Offline-2f6b4f?style=for-the-badge" alt="Works offline">
    <img src="https://img.shields.io/badge/License-MPL%202.0-2f6b4f?style=for-the-badge" alt="License MPL 2.0">
  </p>
</div>

<p align="center">
  <img src="assets/og-image.jpg" alt="LLM on Web banner: green hills in the mist" width="100%">
</p>

---

## 🌱 What is it?

Most AI chat apps send your messages to a big computer far away.
**LLM on Web is different.** The AI runs right on *your* computer, inside your browser.

Think of it like this: other apps phone a friend for the answer. This app *is* the friend, and it sits next to you.

That means:
- 🔒 **It is private.** Nobody else sees what you type.
- ✈️ **It works offline.** After the first download, you can use it with no internet.
- 💸 **It is free.** There is nothing to sign up for.

---

## 📸 What it looks like

<p align="center">
  <img src="assets/screenshots/home.jpg" alt="The start screen: a sprout on green hills, quick idea buttons, and a message box" width="100%">
  <br><em>The start screen. Tap a quick idea or type your own question.</em>
</p>

<table>
  <tr>
    <td width="50%"><img src="assets/screenshots/wikipedia.jpg" alt="The AI answers 'What caused the Great Emu War?' after a Wikipedia search"></td>
    <td width="50%"><img src="assets/screenshots/image.jpg" alt="The AI made an oil painting of a lighthouse on a cliff at sunset"></td>
  </tr>
  <tr>
    <td align="center"><em>📚 It looked up the Great Emu War on Wikipedia.</em></td>
    <td align="center"><em>🎨 It painted a lighthouse at sunset.</em></td>
  </tr>
  <tr>
    <td><img src="assets/screenshots/settings.jpg" alt="The Settings panel with model, temperature, Thinking and Max Tokens"></td>
    <td><img src="assets/screenshots/dark.jpg" alt="Dark mode with the Chats list open on the left"></td>
  </tr>
  <tr>
    <td align="center"><em>⚙️ Settings: change how the AI talks.</em></td>
    <td align="center"><em>🌙 Dark mode, with your old chats on the left.</em></td>
  </tr>
</table>

---

## ✨ What can it do?

| | Feature | What it means |
|---|---|---|
| 💬 | **Chat** | Ask questions. Get answers. Like texting a smart friend. |
| 🤔 | **Thinking** | Turn it on and the AI "thinks out loud" first. You can peek at its thoughts. |
| 📄 | **Read your files** | Drop in a file (like a PDF or a text file). Ask questions about it. |
| 📚 | **Wikipedia** | Press the **W** button. The AI looks up facts on Wikipedia before it answers. |
| 🎨 | **Make pictures** | Press **Image** and type an idea, like *"a cat in space"*. You get a picture! |
| 🔊 | **Read out loud** | Press play on an answer. The AI reads it to you in a real-sounding voice. |
| 💾 | **Save stuff** | Download an answer as text, or the voice as a sound file. |
| 🗂️ | **Old chats** | Your past chats are saved, so you can go back to them. |
| ⚡ | **Quick ideas** | Not sure what to ask? Tap a ready-made question to start. |
| 🌙 | **Dark mode** | Switch to a dark screen for night time. |
| 📱 | **Install it** | Add it to your computer or phone like a normal app. |
| 🧭 | **Guided tour** | A short tour shows you where every button is. |

---

## 🚀 How to start

### The easy way (Python)

You need [Python 3](https://www.python.org/) on your computer.
Open a terminal and type:

```bash
git clone https://github.com/van007/LLM-on-Web.git
cd LLM-on-Web
python3 -m http.server 8080
```

Then open **http://localhost:8080** in Chrome or Edge.

### The Docker way

If you have [Docker](https://www.docker.com/), type:

```bash
docker compose up --build
```

Then open **http://localhost:8080**.

### The first time you open it

The app asks you which AI "brains" to download. This happens **only once**.

| Brain | What it does | Size |
|---|---|---|
| Chat brain | Talks to you | 668 MB |
| Search brain | Finds the right parts of your files | 55 MB |
| Voice brain *(you can skip it)* | Reads answers out loud | 326 MB |
| Picture brain *(you can skip it)* | Makes pictures | 2.5 GB |

> 💡 **Tip:** That is a big download. Use Wi-Fi, not phone data.

---

## 🖥️ What computer do I need?

- A newer browser: **Chrome** or **Edge** work best. Safari and Firefox work too.
- **WebGPU** makes it fast. (WebGPU = a way for the browser to use your graphics card.) Most new computers have it.
- No WebGPU? The app still works. It is just slower.
- **Pictures need WebGPU.** No WebGPU means no pictures.

---

## 🛟 Help! Something is wrong

| Problem | Try this |
|---|---|
| It will not load | Check your internet for the first download. Then reload the page. |
| It is slow | Close other tabs. Use Chrome or Edge. Lower "Max Tokens" in Settings. |
| A PDF file does not work | Some PDFs are only pictures of text. Copy the text out and paste it in. |
| No **Image** button | Your browser has no WebGPU. Try Chrome on a newer computer. |

---

## 🛠️ For grown-up developers

<details>
<summary>Click to see how it is built</summary>

### Tech
- Plain JavaScript (ES modules). No build step. No `package.json`.
- Libraries come from a CDN: [Transformers.js](https://github.com/huggingface/transformers.js) 4.3.2, [kokoro-js](https://github.com/hexgrad/kokoro) 1.2.1, [PDF.js](https://mozilla.github.io/pdf.js/) 6.5.438, onnxruntime-web (for images).
- Needs COOP/COEP headers (see `_headers`, `vercel.json`, `nginx.conf`).

### Models
| Job | Model |
|---|---|
| Chat | [onnx-community/Qwen3.5-0.8B-ONNX](https://huggingface.co/onnx-community/Qwen3.5-0.8B-ONNX) |
| Embeddings | [onnx-community/granite-embedding-small-english-r2-ONNX](https://huggingface.co/onnx-community/granite-embedding-small-english-r2-ONNX) (384 dims) |
| Voice | [onnx-community/Kokoro-82M-v1.0-ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) |
| Pictures | [schmuell/sd-turbo-ort-web](https://huggingface.co/schmuell/sd-turbo-ort-web) (SD-Turbo, 512×512). License: Stability AI Non-Commercial Research Community License |

### Folders
```
app.js          Main app: loads models, wires up the buttons
index.html      The page
styles/         CSS
sw.js           Service worker (offline support)
llm/            Chat model loading and text generation
embeddings/     Turns text into vectors, stores them in IndexedDB
rag/            Finds file parts for a question; Wikipedia search
tts/            Text-to-speech and audio playback
image/          Picture generation (runs in a Web Worker)
onboarding/     First-run setup window and guided tour
ui/             Chat screen and saved chats
utils/          File reading, text chunking, IndexedDB helpers
assets/         Logo, fonts, backgrounds, screenshots
```

### Deploy
- **Vercel:** `vercel`
- **Netlify:** `netlify deploy`
- **Docker:** `docker compose up --build`

### Privacy
- No analytics. No tracking.
- Network calls: model downloads (Hugging Face and CDNs), and Wikipedia only when you turn on **W**.

### More help
See the [User Guide](docs/USER_GUIDE.md).

</details>

---

## 🤝 Want to help?

Ideas and fixes are welcome! Open an issue or a pull request on GitHub.

## 📄 License

Copyright © 2025 Varun Nidhi.
This project uses the [Mozilla Public License 2.0](LICENSE).

## 🙏 Thank you

- [Hugging Face](https://huggingface.co) and [Transformers.js](https://github.com/huggingface/transformers.js) for running AI in the browser
- [Kokoro](https://github.com/hexgrad/kokoro) for the voice
- [PDF.js](https://mozilla.github.io/pdf.js/) for reading PDFs
- Qwen (Alibaba), Granite (IBM), Kokoro (hexgrad) and SD-Turbo (Stability AI) for the models
