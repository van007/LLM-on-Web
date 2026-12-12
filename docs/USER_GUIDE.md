<div align="center">
  <img src="../assets/icons/icon.svg" alt="LLM on Web logo: a green speech bubble with a little sprout" width="96" height="96">
  <h1>LLM on Web: User Guide</h1>
  <p><em>Everything you can do with your own private AI helper, one step at a time.</em></p>
</div>

---

## Contents

1. [What is LLM on Web?](#1-what-is-llm-on-web)
2. [The first time you open it](#2-the-first-time-you-open-it)
3. [Chatting](#3-chatting)
4. [Thinking](#4-thinking)
5. [Wikipedia facts](#5-wikipedia-facts)
6. [Asking about your own files](#6-asking-about-your-own-files)
7. [Making pictures](#7-making-pictures)
8. [Reading answers out loud](#8-reading-answers-out-loud)
9. [Your old chats](#9-your-old-chats)
10. [Settings](#10-settings)
11. [The status pill](#11-the-status-pill)
12. [Help and the guided tour](#12-help-and-the-guided-tour)
13. [Light and dark mode](#13-light-and-dark-mode)
14. [Install it as an app](#14-install-it-as-an-app)
15. [Something is wrong](#15-something-is-wrong)

---

## 1. What is LLM on Web?

LLM on Web is an AI helper that runs **inside your web browser**.

Most AI apps send your words to a computer far away. This one does not. The AI runs on **your** computer.

That means:
- 🔒 **It is private.** Nobody else sees what you type.
- ✈️ **It works offline.** After the first download, you do not need the internet.
- 💸 **It is free.** No account. No sign-up.

It can:
- 💬 **Chat** with you
- 📚 **Look up facts** on Wikipedia
- 📄 **Answer questions about your files**
- 🎨 **Make pictures**
- 🔊 **Read answers out loud**

---

## 2. The first time you open it

The app needs to download its AI "brains" first. This happens **only once**.

A setup window asks which brains you want:

| Brain | What it does | Size | Do I need it? |
|---|---|---|---|
| Language model | Talks to you | 668 MB | Yes |
| Search model | Finds the right parts of your files | 55 MB | Yes |
| Voice model | Reads answers out loud | 326 MB | You choose |
| Image model | Makes pictures | 2.5 GB | You choose |

Tick the ones you want, then press **Download**.

> 💡 **Tip:** That is a big download. Use Wi-Fi, not phone data.

> 💡 **Tip:** The Image model only shows up if your browser has **WebGPU**. (WebGPU = a way for the browser to use your graphics card.)

When the pill in the top-right corner says **Ready**, you can start.

![The start screen: a sprout on green hills, quick idea buttons, and a message box](../assets/screenshots/home.jpg)

---

## 3. Chatting

1. Click the message box at the bottom.
2. Type your question.
3. Press **Enter** to send. (Press **Shift + Enter** for a new line.)

The answer appears word by word.

- To stop an answer early, press the **■ Stop** button.
- The **Tokens** counter shows how long the chat is. (A token is about ¾ of a word.)
- Not sure what to ask? Tap one of the **quick ideas** above the message box.

---

## 4. Thinking

When **Thinking** is on, the AI thinks out loud before it answers. This often gives better answers, but it takes longer.

- While it thinks, you see a small **Thinking…** box. Click it to read the AI's thoughts.
- When it is done, the box says how long it thought, for example **Thought for 4.5s**.
- To turn Thinking off or on, open **Settings** and use the **Thinking: Off / On** switch.

---

## 5. Wikipedia facts

Small AI models sometimes get facts wrong. Wikipedia helps.

1. Press the **W** button next to the message box. It lights up.
2. Ask your question and send it.
3. The AI looks up your question on Wikipedia first. Then it answers using what it found.

![The AI answers 'What caused the Great Emu War?' after a Wikipedia search](../assets/screenshots/wikipedia.jpg)

> 🔒 **Privacy note:** When **W** is on, your question goes to wikipedia.org. That is the only time the app sends your words off your computer.

> ⚠️ Small AI models can still make mistakes. Check important facts yourself.

---

## 6. Asking about your own files

You can give the AI your own files. Then you can ask questions about them.

1. Open **Settings** (the ⚙️ gear, top-right).
2. Scroll down to **Documents**.
3. Drop a file on the box, or click the box to choose a file.
4. Close Settings and ask a question about your file.

![The Documents part of Settings with one uploaded file](images/documents.jpg)

The AI searches your files **by itself** before every answer. If part of a file matches your question, the AI uses it, and you see where the answer came from.

![An answer that uses the uploaded document, with play and download buttons](images/document-answer.jpg)

**Files you can add:** `.txt`, `.md` and `.pdf`.

**Similarity Threshold:** this slider decides how close a match must be.
- **Lower** = the AI uses more parts of your files.
- **Higher** = the AI uses only parts that match very well.

**Managing files:** under **Document management** you see every file you added. Press the 🗑️ bin to remove one.

> 💡 **Try it:** the project has a test file called `sample-document.txt`. Add it, then ask *"What are the key features of LLM on Web?"*

---

## 7. Making pictures

1. Press the **Image** button (🖼️) next to the **W** button. It lights up.
2. Describe the picture you want, like *"a lighthouse on a cliff at sunset, oil painting"*.
3. Send it.

You get a 512 × 512 picture. Press the ⬇️ download button under it to save it.

![The AI made an oil painting of a lighthouse on a cliff at sunset](../assets/screenshots/image.jpg)

- The first picture downloads the Image model (2.5 GB), if you did not get it at setup.
- Pictures need **WebGPU**. Without it, the Image button is hidden.
- Want better pictures? In Settings, set **Steps** higher (1 to 4). Higher is slower but sharper.

---

## 8. Reading answers out loud

Under each answer there is a small row of buttons:

| Button | What it does |
|---|---|
| ▶️ **Play** | Reads the answer out loud. Press again to pause. |
| 📄 **Download text** | Saves the answer as a text file (`.md`). |
| 🔊 **Download audio** | After it reads the answer, saves the voice as a sound file (`.wav`). |

For long answers, the voice starts right away while the rest is still being made.

---

## 9. Your old chats

The app saves your chats on your computer.

1. Press the **☰ panel** button in the top-left corner.
2. The **Chats** list opens. It shows each chat with its date.
3. Click a chat to open it again. Press **+ New chat** to start fresh.
4. To delete a chat, hover over it and press the bin.

![Dark mode with the Chats list open on the left](../assets/screenshots/dark.jpg)

---

## 10. Settings

Press the ⚙️ **gear** in the top-right corner. Every setting has a small **i**. Hover over it to read what it does.

![The Settings panel](../assets/screenshots/settings.jpg)

### Models

| Setting | What it means |
|---|---|
| **Backend** | **Auto-detect** is best. **WebGPU** uses your graphics card (fast). **WASM** works everywhere (slower). |
| **Language Model** | The brain that talks: Qwen3.5-0.8B. |
| **Speech, image and search models** | Click to see the voice, picture and search brains. |

### How the AI answers

| Setting | Range | What it does |
|---|---|---|
| **Temperature** | 0 to 2 | Low = careful and the same each time. High = creative and surprising. Or tap **Precise**, **Balanced** or **Creative**. |
| **Thinking** | Off / On | Lets the AI think before it answers. See [Thinking](#4-thinking). |
| **Top-p** | 0 to 1 | Another "how creative" knob. Most people can leave it alone. |
| **Max Tokens** | 64 to 16,384 | The longest answer allowed. Lower = shorter and faster. |

### Pictures

| Setting | Range | What it does |
|---|---|---|
| **Steps** | 1 to 4 | How many times the picture is improved. 1 is fastest. Default is 2. |

### Buttons at the bottom

| Button | What it does |
|---|---|
| **Clear Chat** | Empties the chat on screen. |
| **Export Chat** | Saves the whole chat as a file. |
| **Warm Up Model** | Gets the AI ready, so the first answer is faster. |
| **Clear Model Cache** | Deletes the downloaded brains. You must download them again after this. |

---

## 11. The status pill

The pill in the top-right corner tells you what the app is doing: **Loading**, **Ready** or **Generating…**

Click it to see more: which brains are loaded, your settings, and how many files you added.

![The status details: models, settings and documents](images/status.jpg)

---

## 12. Help and the guided tour

The first time you open the app, a short **tour** shows you where everything is.

To see it again, press the **?** button in the top-right corner:
- **Replay tour**: the whole tour again.
- **Tour the settings**: a short tour of just the Settings panel.

![The help menu with Replay tour and Tour the settings](images/help.jpg)

---

## 13. Light and dark mode

Press the 🌙 / ☀️ button in the top-right corner to switch. The app remembers your choice.

---

## 14. Install it as an app

You can add LLM on Web to your computer or phone like a normal app.

1. Open it in **Chrome** or **Edge**. (Safari works too.)
2. Click the **install** icon in the address bar. Or open the browser menu and choose **Install LLM on Web**.

It then opens in its own window. After the first download, it works offline.

---

## 15. Something is wrong

| Problem | Try this |
|---|---|
| It will not load | You need the internet for the first download. Check it, then reload the page. |
| It is very slow | Close other tabs. Use Chrome or Edge. In Settings, make sure **Backend** is not set to **WASM**. Lower **Max Tokens**. |
| Answers take long to start | **Thinking** is on. Turn it off in Settings for quicker answers. |
| "The reply ran out of tokens while thinking" | The AI thought so long that it had no room left to answer. Turn **Thinking** off, or raise **Max Tokens** in Settings, then ask again. |
| A fact is wrong | Turn on **W** (Wikipedia) and ask again. |
| My PDF does not work | Some PDFs are only pictures of text. Copy the text into a `.txt` file and add that. |
| There is no Image button | Your browser has no WebGPU. Try Chrome on a newer computer. |
| My picture does not appear | The first picture downloads 2.5 GB. Keep the tab open until it is done. |
| No sound | The Voice model downloads on first use. Wait a moment, then press Play again. |

---

<div align="center">
  <sub>LLM on Web runs on your device. No tracking. It only goes online to download the AI brains, and to ask Wikipedia when you turn on <b>W</b>.</sub>
</div>
