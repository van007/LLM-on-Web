import { SimpleStore } from '../utils/idb.js';
import { chatEngine } from '../llm/chat-engine.js';
import { modelLoader } from '../llm/loader.js';
import { ragPipeline } from '../rag/rag.js';
import { vectorStore } from '../embeddings/store.js';
import { searchWikipedia } from '../rag/wikipedia.js';
import { addTTSButton, stopAllTTS } from '../tts/tts-ui.js';
import { generateImage } from '../image/image-engine.js';
import logger from '../utils/logger.js';

// Qwen3.5 thinks first: the prompt opens <think>, the reply closes it with </think>.
// With thinking off, the prompt closes <think> itself, so all output is the answer.
function splitThinking(text, thinkingOn = true) {
    if (!thinkingOn) return { thinking: '', answer: text.trim(), done: true };
    const i = text.indexOf('</think>');
    const thinking = (i === -1 ? text : text.slice(0, i)).replace('<think>', '').trim();
    return { thinking, answer: i === -1 ? '' : text.slice(i + 8).trim(), done: i !== -1 };
}

class ChatUI {
    constructor() {
        this.elements = null;
        this.chatStore = null;
        this.isGenerating = false;
        this.abortController = null;
        this.currentSessionId = null;
        this.ragThreshold = 0.2;
        this.currentSources = [];
        this.chatTokens = 0;
    }

    async initialize(elements) {
        this.elements = elements;

        // Initialize chat store
        this.chatStore = new SimpleStore('llm-web-chats', 'messages', 1);
        await this.chatStore.init('id', [
            { name: 'sessionId', keyPath: 'sessionId' },
            { name: 'timestamp', keyPath: 'timestamp' }
        ]);

        // Keep the landing so "New chat" and session switches can bring it back
        this.welcomeTemplate = this.elements.chatTranscript.querySelector('.welcome-message')?.cloneNode(true);

        // Start new session or restore last
        await this.initSession();

        // Bind input events
        this.bindInputEvents();

        // Every save, delete or clear changes the chat's token total
        document.addEventListener('chats-changed', () => this.refreshTokenCount());

        return true;
    }

    bindInputEvents() {
        // Auto-resize textarea
        this.elements.chatInput.addEventListener('input', () => {
            this.autoResizeInput();
        });

        // Note: clearChatBtn and exportChatBtn event listeners are handled in app.js
        // to avoid duplicate event listeners
    }

    // Every visit opens on the landing; old chats live in the chats panel.
    async initSession() {
        this.currentSessionId = this.generateSessionId();
    }

    showWelcome() {
        this.elements.chatTranscript.replaceChildren();
        if (this.welcomeTemplate) {
            const welcome = this.welcomeTemplate.cloneNode(true);
            welcome.querySelector('.loading-status')?.remove();
            this.elements.chatTranscript.appendChild(welcome);
        }
    }

    // One entry per session: title = first user message, newest first.
    async listSessions() {
        const sessions = new Map();
        for (const msg of await this.chatStore.getAll()) {
            const s = sessions.get(msg.sessionId) || { id: msg.sessionId, title: '', first: Infinity, created: Infinity, updated: 0 };
            s.created = Math.min(s.created, msg.timestamp);
            if (msg.role === 'user' && msg.timestamp < s.first) {
                s.first = msg.timestamp;
                s.title = msg.content;
            }
            s.updated = Math.max(s.updated, msg.timestamp);
            sessions.set(msg.sessionId, s);
        }
        return [...sessions.values()].sort((a, b) => b.updated - a.updated);
    }

    async switchSession(sessionId) {
        if (this.isGenerating) return false;
        stopAllTTS();
        this.currentSessionId = sessionId;
        this.showWelcome();
        await this.restoreSession(sessionId);
        await this.refreshTokenCount();
        return true;
    }

    async deleteSession(sessionId) {
        const ok = await this.showConfirm('Delete this chat? This cannot be undone.', 'Delete chat', {
            type: 'danger', confirmText: 'Delete', cancelText: 'Cancel'
        });
        if (!ok) return false;
        if (sessionId === this.currentSessionId) {
            if (this.isGenerating) return false;
            stopAllTTS();
            this.currentSessionId = this.generateSessionId();
            this.showWelcome();
        }
        const messages = await this.chatStore.getAll();
        for (const msg of messages.filter(m => m.sessionId === sessionId)) {
            await this.chatStore.delete(msg.id);
        }
        document.dispatchEvent(new Event('chats-changed'));
        return true;
    }

    newSession() {
        return this.switchSession(this.generateSessionId());
    }

    generateSessionId() {
        return `session_${Date.now()}_${Math.random().toString(36).substring(2, 11)}`;
    }

    async restoreSession(sessionId) {
        const messages = await this.chatStore.getAll();
        const sessionMessages = messages
            .filter(msg => msg.sessionId === sessionId)
            .sort((a, b) => a.timestamp - b.timestamp);

        if (sessionMessages.length > 0) {
            // Clear welcome message
            const welcomeMessage = this.elements.chatTranscript.querySelector('.welcome-message');
            if (welcomeMessage) {
                welcomeMessage.remove();
            }

            // Restore messages
            sessionMessages.forEach((msg, index) => {
                const messageElement = this.createMessageElement(msg.role, msg.content);
                if (msg.thinking) {
                    messageElement.querySelector('.message-content').prepend(this.createThinkingBlock(msg.thinking, 'Thinking'));
                }
                if (msg.sources && msg.sources.length > 0) {
                    this.addSourcesToMessage(messageElement, msg.sources);
                }
                if (msg.image) this.addImageToMessage(messageElement, msg.image.blob, msg.image.prompt);
                this.elements.chatTranscript.appendChild(messageElement);

                // Add TTS button for assistant messages in history
                if (msg.role === 'assistant' && msg.content) {
                    const messageId = messageElement.dataset.messageId;
                    addTTSButton(messageElement, msg.content, messageId);
                }
            });

            this.scrollToBottom();
        }
    }

    async sendMessage(content, { useWikipedia = false, useImage = false } = {}) {
        if (this.isGenerating) {
            logger.warn('Generation already in progress');
            return;
        }

        // RAG is automatic: search only when there are documents to search.
        const shouldUseRAG = ((await vectorStore.getStats().catch(() => null))?.chunks || 0) > 0;

        // Clear welcome message
        const welcomeMessage = this.elements.chatTranscript.querySelector('.welcome-message');
        if (welcomeMessage) {
            welcomeMessage.remove();
        }

        // Add user message
        this.renderMessage('user', content);
        await this.saveMessage('user', content);

        // Prepare for generation
        this.isGenerating = true;
        this.abortController = new AbortController();
        this.updateGeneratingState(true);

        const startTime = performance.now();
        let responseText = '';
        let sources = [];

        try {
            if (useImage) return await this.sendImageReply(content);

            // Reply box first: its label says what happens before thinking starts.
            const messageElement = this.createMessageElement('assistant', '');
            const contentElement = messageElement.querySelector('.message-content');
            const thinkingElement = this.createThinkingBlock('', 'Thinking…', true);
            const answerElement = document.createElement('div');
            answerElement.className = 'message-answer';
            contentElement.append(thinkingElement, answerElement);
            this.elements.chatTranscript.appendChild(messageElement);
            this.scrollToBottom();
            let thoughtSeconds = null;
            let thinkStart = performance.now();
            const thinkingBody = thinkingElement.querySelector('.thinking-body');
            // Opening the box mid-stream jumps to the newest thinking.
            thinkingElement.addEventListener('toggle', () => { thinkingBody.scrollTop = thinkingBody.scrollHeight; });

            // Gather context: your documents (automatic) and Wikipedia (only when asked).
            let context = '';
            const showNote = (text) => {
                const note = document.createElement('div');
                note.className = 'rag-status';
                note.textContent = text;
                messageElement.before(note);
                setTimeout(() => note.remove(), 5000);
            };

            if (shouldUseRAG) {
                this.setThinkingLabel(thinkingElement, 'Searching your documents…', true);
                const ragResult = await ragPipeline.processQuery(content, {
                    maxContextTokens: 1500,
                    topK: 5,
                    threshold: this.ragThreshold
                });
                if (ragResult.context && ragResult.sources.length > 0) {
                    context = ragResult.context;
                    sources = ragResult.sources;
                }
            }

            if (useWikipedia) {
                this.setThinkingLabel(thinkingElement, 'Searching Wikipedia…', true);
                try {
                    const wiki = await searchWikipedia(content);
                    context += (context ? '\n' : '') + wiki.context;
                    sources = [...sources, ...wiki.sources];
                    if (!wiki.sources.length) showNote('No Wikipedia articles found');
                } catch (error) {
                    logger.warn('[ChatUI] Wikipedia search failed:', error);
                    showNote('Could not reach Wikipedia. Answering without it.');
                }
            }

            // History already holds this user message (saved above).
            const history = await this.getConversationHistory();
            const last = history[history.length - 1];
            if (last?.role !== 'user' || last.content !== content) history.push({ role: 'user', content });
            const messages = context
                ? [ragPipeline.buildPromptWithContext(content, context)[0], ...history.slice(1)]
                : history;

            // Stopped while searching: drop the empty reply, do not start the model.
            if (this.abortController.signal.aborted) {
                messageElement.remove();
                return;
            }

            // Generate response with streaming
            const thinkingOn = document.querySelector('.preset[data-think="false"]')?.getAttribute('aria-pressed') !== 'true';
            await chatEngine.generateStream({
                messages,
                params: {
                    maxNewTokens: this.elements.maxTokensSlider?.value || 4096,
                    temperature: parseFloat(this.elements.temperatureSlider?.value || 0.7),
                    topP: parseFloat(this.elements.topPSlider?.value || 0.9),
                    thinking: thinkingOn
                },
                onToken: (token, stats) => {
                    if (!responseText) {
                        if (!thinkingOn) thinkingElement.remove();
                        thinkStart = performance.now();
                        this.setThinkingLabel(thinkingElement, 'Thinking…', true);
                    }
                    responseText += token;
                    const { thinking, answer, done } = splitThinking(responseText, thinkingOn);
                    // Follow the end only while the reader is already at the bottom.
                    const atEnd = thinkingBody.scrollHeight - thinkingBody.scrollTop - thinkingBody.clientHeight < 24;
                    thinkingBody.textContent = thinking;
                    if (atEnd) thinkingBody.scrollTop = thinkingBody.scrollHeight;
                    if (!done) thinkingElement.querySelector('.thinking-peek').textContent = thinking.slice(-160).replace(/\s+/g, ' ');
                    if (done && thoughtSeconds === null) {
                        thoughtSeconds = ((performance.now() - thinkStart) / 1000).toFixed(1);
                        this.setThinkingLabel(thinkingElement, `Thought for ${thoughtSeconds}s`, false);
                    }
                    answerElement.innerHTML = this.renderMarkdown(answer);
                    this.scrollToBottom();

                    // Update stats
                    this.showTokens(this.chatTokens + stats.totalTokens);
                    if (this.elements.timeCounter && this.elements.timeCounter.style.display !== 'none') {
                        const elapsed = ((performance.now() - startTime) / 1000).toFixed(1);
                        this.elements.timeCounter.textContent = `Time: ${elapsed}s`;
                    }
                },
                onDone: async (stats) => {
                    const { thinking, answer } = splitThinking(stats.text || responseText, thinkingOn);
                    if (stats.aborted && !thinking && !answer) { messageElement.remove(); return; } // stopped before any word
                    thinkingElement.querySelector('.thinking-body').textContent = thinking;
                    if (!thinking) thinkingElement.remove();
                    else if (!answer) {
                        this.setThinkingLabel(thinkingElement, 'Stopped while thinking', false);
                        answerElement.innerHTML = '<p class="thinking-cutoff">The reply ran out of tokens while thinking. Open Settings (gear, top right), raise Max Tokens under Generation parameters, and ask again.</p>';
                    }

                    // Add TTS button for the complete message (the answer only, not the thinking)
                    const messageId = messageElement.dataset.messageId || `msg_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
                    messageElement.dataset.messageId = messageId;
                    if (answer) addTTSButton(messageElement, answer, messageId);

                    // Add sources if available
                    if (sources && sources.length > 0) {
                        this.addSourcesToMessage(messageElement, sources);
                        logger.log(`[ChatUI] Response generated with ${sources.length} sources`);
                    }

                    // Save assistant message
                    await this.saveMessage('assistant', answer, sources, thinking);

                    // Update final stats
                    if (stats.tokensPerSecond) {
                        logger.log(`Generation stats: ${stats.tokens} tokens in ${(stats.time / 1000).toFixed(1)}s (${stats.tokensPerSecond.toFixed(1)} tok/s`);
                    }
                },
                onError: (error) => {
                    logger.error('Generation error:', error);
                    contentElement.textContent = 'Sorry, an error occurred while generating the response.';
                },
                signal: this.abortController.signal
            });

        } catch (error) {
            logger.error('Chat error:', error);
            this.renderMessage('assistant', 'Sorry, an error occurred. Please try again.');
        } finally {
            this.isGenerating = false;
            this.abortController = null;
            this.updateGeneratingState(false);
        }
    }

    // Image reply (SD-Turbo): the progress label, then the picture and a Download button.
    async sendImageReply(prompt) {
        const messageElement = this.createMessageElement('assistant', '');
        const status = this.createThinkingBlock('', 'Starting the image model…', true);
        messageElement.querySelector('.message-content').append(status);
        this.elements.chatTranscript.appendChild(messageElement);
        this.scrollToBottom();
        const MB = (b) => Math.round(b / 1e6);
        try {
            const blob = await generateImage(prompt, {
                steps: parseInt(document.getElementById('imageStepsSlider')?.value || 2),
                signal: this.abortController.signal,
                onProgress: ({ phase, loaded, total }) => this.setThinkingLabel(status, phase === 'download'
                    ? `Downloading the image model (once): ${MB(loaded)} of ${MB(total)} MB`
                    : `Drawing… step ${loaded} of ${total}`, true)
            });
            if (!blob) { messageElement.remove(); return; } // stopped
            status.remove();
            this.addImageToMessage(messageElement, blob, prompt);
            this.scrollToBottom();
            await this.saveMessage('assistant', '', null, null, { blob, prompt });
        } catch (error) {
            logger.error('[ChatUI] Image generation failed:', error);
            status.remove();
            messageElement.querySelector('.message-content').textContent = `Could not make the image: ${error.message}`;
        }
    }

    addImageToMessage(messageElement, blob, prompt) {
        const url = URL.createObjectURL(blob);
        const img = Object.assign(document.createElement('img'), { className: 'message-image', src: url, alt: prompt, width: 512, height: 512 });
        const download = Object.assign(document.createElement('a'), {
            className: 'tts-action-btn download-image-btn', href: url, download: 'image.png', title: 'Download image'
        });
        download.setAttribute('aria-label', 'Download image as PNG');
        download.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>';
        messageElement.querySelector('.message-content').append(img);
        messageElement.append(download);
    }

    async stopGeneration() {
        if (this.abortController) {
            this.abortController.abort();
            chatEngine.stop();
        }
    }

    renderMessage(role, content, sources = null) {
        const messageElement = this.createMessageElement(role, content);

        if (sources && sources.length > 0) {
            this.addSourcesToMessage(messageElement, sources);
        }

        this.elements.chatTranscript.appendChild(messageElement);
        this.scrollToBottom();
    }

    createMessageElement(role, content) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message message-${role}`;

        const messageId = `msg_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
        messageDiv.dataset.messageId = messageId;

        const roleLabel = document.createElement('div');
        roleLabel.className = 'message-role';
        roleLabel.textContent = role === 'user' ? 'You' : 'Assistant';

        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';

        if (content) {
            contentDiv.innerHTML = this.renderMarkdown(content);
        }

        messageDiv.appendChild(roleLabel);
        messageDiv.appendChild(contentDiv);

        if (role === 'assistant' && content) {
            addTTSButton(messageDiv, content, messageId);
        }

        return messageDiv;
    }

    addSourcesToMessage(messageElement, sources) {
        const sourcesPanel = document.createElement('div');
        sourcesPanel.className = 'sources-panel';

        const header = document.createElement('div');
        header.className = 'sources-header';
        header.textContent = `Sources (${sources.length})`;
        header.style.cursor = 'pointer';

        const list = document.createElement('div');
        list.className = 'sources-list';
        list.style.display = 'none';

        sources.forEach((source, index) => {
            const item = document.createElement('div');
            item.className = 'source-item';
            const relevance = source.relevance ? ` (${(source.relevance * 100).toFixed(0)}% relevant)` : '';
            item.textContent = `${index + 1}. `;
            const name = source.url ? Object.assign(document.createElement('a'), { href: source.url, target: '_blank', rel: 'noopener' }) : document.createElement('span');
            name.textContent = source.name;
            item.append(name, relevance);
            list.appendChild(item);
        });

        header.addEventListener('click', () => {
            list.style.display = list.style.display === 'none' ? 'block' : 'none';
        });

        sourcesPanel.appendChild(header);
        sourcesPanel.appendChild(list);
        messageElement.appendChild(sourcesPanel);
    }

    renderMarkdown(text) {
        // Basic markdown rendering
        let html = text;

        // Escape HTML
        html = html.replace(/</g, '&lt;').replace(/>/g, '&gt;');

        // Code blocks
        html = html.replace(/```(\w+)?\n([\s\S]*?)```/g, (_, lang, code) => {
            const languageLabel = lang ? `<span class="code-lang">${lang}</span>` : '';
            return `<pre><code>${languageLabel}${code.trim()}</code></pre>`;
        });

        // Bullet lists (* - +), before italics eat the "* " markers; skip code blocks
        // ponytail: nested items are flattened into one list; add nesting if answers need it
        html = html.replace(/(<pre>[\s\S]*?<\/pre>)|(?:^[ \t]*[*+-][ \t]+.*(?:\n|$))+/gm, (m, pre) => {
            if (pre) return pre;
            const items = m.trim().split('\n').map(line => `<li>${line.replace(/^[ \t]*[*+-][ \t]+/, '')}</li>`);
            return `<ul>${items.join('')}</ul>`;
        });

        // Inline code
        html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

        // Bold
        html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

        // Italic
        html = html.replace(/\*([^*]+)\*/g, '<em>$1</em>');

        // Links
        html = html.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2" target="_blank">$1</a>');

        // Headings (# to ######, shown as h1-h4); skip code blocks, eat the newline so no extra <br>
        html = html.replace(/(<pre>[\s\S]*?<\/pre>)|^(#{1,6})[ \t]+(.+?)[ \t#]*(?:\n|$)/gm, (m, pre, hashes, title) => {
            if (pre) return pre;
            const level = Math.min(hashes.length, 4);
            return `<h${level}>${title}</h${level}>`;
        });

        // Line breaks
        html = html.replace(/\n/g, '<br>');

        return html;
    }

    updateGeneratingState(isGenerating) {
        if (this.elements.sendBtn) {
            this.elements.sendBtn.style.display = isGenerating ? 'none' : 'inline-flex';
        }
        if (this.elements.stopBtn) {
            this.elements.stopBtn.style.display = isGenerating ? 'inline-flex' : 'none';
        }
        if (this.elements.timeCounter) {
            this.elements.timeCounter.style.display = isGenerating ? 'inline-flex' : 'none';
        }
    }

    // Real tokenizer when the model is loaded, else a rough 4-chars-per-token guess
    countTokens(text) {
        const tokenizer = modelLoader.getTextGenerationPipeline()?.tokenizer;
        return tokenizer ? tokenizer.encode(text).length : Math.ceil(text.length / 4);
    }

    showTokens(n) {
        if (this.elements.tokenCounter) this.elements.tokenCounter.textContent = `Tokens: ${n}`;
    }

    // Token total of every saved message in the open chat (new chat = 0)
    // Folded box that holds the model's thinking, kept apart from the answer.
    createThinkingBlock(thinking, label, active = false) {
        const details = document.createElement('details');
        details.className = 'thinking';
        details.innerHTML = '<summary><span class="thinking-dot" aria-hidden="true"></span><span class="thinking-label"></span><span class="thinking-peek" aria-hidden="true"></span></summary><div class="thinking-body"></div>';
        details.querySelector('.thinking-body').textContent = thinking;
        this.setThinkingLabel(details, label, active);
        return details;
    }

    setThinkingLabel(details, label, active) {
        details.querySelector('.thinking-label').textContent = label;
        details.classList.toggle('is-thinking', active);
        if (!active) details.querySelector('.thinking-peek').textContent = '';
    }

    async refreshTokenCount() {
        const sessionId = this.currentSessionId;
        const messages = (await this.chatStore.getAll()).filter(m => m.sessionId === sessionId);
        if (sessionId !== this.currentSessionId) return; // chat changed while reading
        this.chatTokens = messages.reduce((n, m) => n + this.countTokens((m.thinking || '') + (m.content || '')), 0);
        this.showTokens(this.chatTokens);
    }

    async getConversationHistory() {
        const messages = await this.chatStore.getAll();
        const sessionMessages = messages
            .filter(msg => msg.sessionId === this.currentSessionId)
            .sort((a, b) => a.timestamp - b.timestamp)
            .filter((msg, i, all) => !msg.image && !all[i + 1]?.image) // image turns are not text the model should see
            .map(msg => ({
                role: msg.role,
                content: msg.content
            }));

        // Add system message if not present
        if (sessionMessages.length === 0 || sessionMessages[0].role !== 'system') {
            sessionMessages.unshift({
                role: 'system',
                content: 'You are a helpful assistant running locally in the browser.'
            });
        }

        return sessionMessages;
    }

    async saveMessage(role, content, sources = null, thinking = null, image = null) {
        const message = {
            id: `${this.currentSessionId}_${Date.now()}`,
            sessionId: this.currentSessionId,
            role,
            content,
            sources,
            ...(thinking && { thinking }),
            ...(image && { image }), // { blob, prompt }: IndexedDB stores the PNG Blob as is
            timestamp: Date.now()
        };

        await this.chatStore.put(message);
        document.dispatchEvent(new Event('chats-changed'));
        return message;
    }

    showConfirm(message, title = 'Confirm', options = {}) {
        const {
            confirmText = 'OK',
            cancelText = 'Cancel',
            type = 'default'
        } = options;

        return new Promise((resolve) => {
            // Create backdrop
            const backdrop = document.createElement('div');
            backdrop.style.cssText = `
                position: fixed;
                inset: 0;
                background: var(--scrim);
                z-index: 9999;
                opacity: 0;
                transition: opacity 0.3s ease;
            `;

            // Create modal
            const modal = document.createElement('div');
            modal.style.cssText = `
                position: fixed;
                top: 50%;
                left: 50%;
                transform: translate(-50%, -50%) scale(0.9);
                background: var(--surface);
                padding: 0;
                border-radius: var(--radius-card);
                box-shadow: var(--shadow-3);
                z-index: 10000;
                min-width: 320px;
                max-width: 500px;
                opacity: 0;
                transition: all 0.3s ease;
            `;

            // Modal header
            const header = document.createElement('div');
            header.style.cssText = `
                padding: 20px;
            `;
            const titleEl = document.createElement('h3');
            titleEl.textContent = title;
            titleEl.style.cssText = `
                margin: 0;
                color: ${type === 'danger' ? 'var(--danger)' : 'var(--text-primary)'};
                font-size: 1.1rem;
            `;
            header.appendChild(titleEl);

            // Modal body
            const body = document.createElement('div');
            body.style.cssText = `
                padding: 20px;
                max-height: 400px;
                overflow-y: auto;
            `;
            const messageEl = document.createElement('p');
            messageEl.style.cssText = `
                margin: 0;
                color: var(--text-secondary);
                white-space: pre-wrap;
                line-height: 1.5;
            `;
            messageEl.textContent = message;
            body.appendChild(messageEl);

            // Modal footer
            const footer = document.createElement('div');
            footer.style.cssText = `
                padding: 15px 20px;
                display: flex;
                justify-content: flex-end;
                gap: 10px;
            `;

            const cancelBtn = document.createElement('button');
            cancelBtn.textContent = cancelText;
            cancelBtn.className = 'btn btn-secondary';
            cancelBtn.style.cssText = `
                min-width: 80px;
                padding: 8px 16px;
            `;

            const confirmBtn = document.createElement('button');
            confirmBtn.textContent = confirmText;
            confirmBtn.className = type === 'danger' ? 'btn btn-danger' : 'btn btn-primary';
            confirmBtn.style.cssText = `
                min-width: 80px;
                padding: 8px 16px;
            `;

            footer.appendChild(cancelBtn);
            footer.appendChild(confirmBtn);

            // Assemble modal
            modal.appendChild(header);
            modal.appendChild(body);
            modal.appendChild(footer);

            // Add to DOM
            document.body.appendChild(backdrop);
            document.body.appendChild(modal);

            // Trigger animation
            requestAnimationFrame(() => {
                backdrop.style.opacity = '1';
                modal.style.opacity = '1';
                modal.style.transform = 'translate(-50%, -50%) scale(1)';
            });

            // Event handlers
            const close = (result) => {
                backdrop.style.opacity = '0';
                modal.style.opacity = '0';
                modal.style.transform = 'translate(-50%, -50%) scale(0.9)';
                setTimeout(() => {
                    backdrop.remove();
                    modal.remove();
                    resolve(result);
                }, 300);
            };

            confirmBtn.addEventListener('click', () => close(true));
            cancelBtn.addEventListener('click', () => close(false));
            backdrop.addEventListener('click', () => close(false));

            // Keyboard support
            const handleKeydown = (e) => {
                if (e.key === 'Escape') {
                    close(false);
                    document.removeEventListener('keydown', handleKeydown);
                } else if (e.key === 'Enter' && e.target !== cancelBtn) {
                    close(true);
                    document.removeEventListener('keydown', handleKeydown);
                }
            };
            document.addEventListener('keydown', handleKeydown);

            // Focus cancel button by default for safety
            cancelBtn.focus();
        });
    }

    async clearChat() {
        const confirmed = await this.showConfirm('Clear chat history? This cannot be undone.', 'Clear Chat', {
            type: 'danger',
            confirmText: 'Clear',
            cancelText: 'Cancel'
        });

        if (!confirmed) {
            return;
        }

        // Stop all TTS playback
        stopAllTTS();

        // Clear current session messages
        const messages = await this.chatStore.getAll();
        const sessionMessages = messages.filter(msg => msg.sessionId === this.currentSessionId);

        for (const msg of sessionMessages) {
            await this.chatStore.delete(msg.id);
        }

        this.showWelcome();

        // Start new session
        this.currentSessionId = this.generateSessionId();
        document.dispatchEvent(new Event('chats-changed'));
    }

    async exportChat() {
        const messages = await this.chatStore.getAll();
        const sessionMessages = messages
            .filter(msg => msg.sessionId === this.currentSessionId)
            .sort((a, b) => a.timestamp - b.timestamp);

        const exportData = {
            sessionId: this.currentSessionId,
            exportedAt: new Date().toISOString(),
            messages: await Promise.all(sessionMessages.map(async msg => ({
                role: msg.role,
                content: msg.content,
                timestamp: new Date(msg.timestamp).toISOString(),
                sources: msg.sources,
                ...(msg.image && { image: { prompt: msg.image.prompt, png: await blobToDataURL(msg.image.blob) } })
            })))
        };

        const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `chat-${this.currentSessionId}-${Date.now()}.json`;
        a.click();
        URL.revokeObjectURL(url);
    }

    autoResizeInput() {
        const input = this.elements.chatInput;
        input.style.height = 'auto';
        input.style.height = Math.min(input.scrollHeight, 120) + 'px';
    }

    scrollToBottom() {
        if (this.elements.chatTranscript) {
            this.elements.chatTranscript.scrollTop = this.elements.chatTranscript.scrollHeight;
        }
    }

    setRAGThreshold(threshold) {
        this.ragThreshold = threshold;
        logger.log(`[ChatUI] RAG threshold set to ${threshold}`);
    }

    async getStats() {
        const messageCount = await this.chatStore.count();
        const vectorStats = await vectorStore.getStats();

        return {
            messages: messageCount,
            sessions: 1, // Current session
            ...vectorStats
        };
    }
}

// Create singleton instance
const chatUI = new ChatUI();

export { chatUI, ChatUI };

export async function initializeChatUI(elements) {
    await chatUI.initialize(elements);
    return chatUI;  // Return the chatUI instance, not the initialization result
}

function blobToDataURL(blob) {
    return new Promise((resolve) => { const r = new FileReader(); r.onload = () => resolve(r.result); r.readAsDataURL(blob); });
}

export async function sendChatMessage(content, options) {
    return chatUI.sendMessage(content, options);
}

export async function stopChatGeneration() {
    return chatUI.stopGeneration();
}