export const meta = {
  name: 'organic-redesign',
  description: 'Restyle every LLM on Web element to an organic, alive look (refs 001/002), verify in the browser, record DESIGN.md',
  whenToUse: 'One-shot visual refresh of the LLM on Web PWA. Run on a branch, with Docker up on :8080.',
  phases: [
    { title: 'Foundation', detail: 'PRODUCT.md, direction, tokens, living backdrop, split styles.css by area' },
    { title: 'Elements', detail: '5 parallel agents, each owns one CSS file' },
    { title: 'Verify', detail: 'one browser QA agent checks the DONE list' },
    { title: 'Fix', detail: 'apply QA fixes, then re-verify once' },
    { title: 'Document', detail: 'DESIGN.md from the shipped CSS' },
  ],
}

// ---------- Shared context ----------
const ROOT = '/Users/varunnidhi/Developer/LLM-on-Web'
const APP_URL = 'http://localhost:8080/'   // Docker; folder is mounted, edits are live
const WORK = `${ROOT}/.impeccable/redesign`  // baselines, direction, screenshots
const REFS = ['/Users/varunnidhi/Downloads/llmonweb-ref001.webp', '/Users/varunnidhi/Downloads/llmonweb-ref002.webp']
const FLOOR = '/Users/varunnidhi/.claude/skills/impeccable/reference/craft-floor.md'

const DIRECTION = `
DIRECTION (fixed; do not re-decide):
- Mood: organic and alive. A calm living landscape behind floating, soft, rounded surfaces. Refs: ${REFS.join(' , ')}.
  Take the mood, not the content: no Loory/StratEdge names, no photos, no copied layouts.
- Accent: meadow/sage green, held in ONE token (--accent). The orange accent is retired.
- Neutrals: soft mist backdrop (light) / deep night-teal backdrop (dark). Surfaces near-white (light) / lifted slate (dark).
- Shape: big radii (panels 24px, cards 20px, controls 12-14px, pills 999px). Soft layered shadows replace hairline editorial borders.
  Retire --radius-sharp and the hairline-first look; do not layer the new look on top of it.
- Type: Geist for display and UI, Geist Mono only for numbers/code. Bricolage Grotesque is retired (remove its files from fonts.css and sw.js).
  No ALL-CAPS mono eyebrows (craft-floor ban); use soft tag pills instead.
- Backdrop: ORIGINAL layered inline-SVG rolling hills (3-4 layers) at the bottom of the viewport + soft sky/mist gradient.
  Theme-aware via tokens. Layers drift slowly (40-90s loops) using transform only. It sits behind content and never lowers text contrast.
- "Alive" cues: breathing status orb, rise-in for messages and popovers, gentle hover lift, flowing fill on progress bars, soft green focus halo.
- Motion budget: animate transform and opacity only. No animated blur, filter or backdrop-filter. Pause the backdrop drift while a
  reply is generating (CSS :has() on the visible stop button is fine). Everything static under prefers-reduced-motion.
`

const RULES = `
HARD RULES (every agent):
- Pure ES modules, no build step, no new dependency, no new network host. All assets local (COEP require-corp + offline).
- Keep every element id. Keep every class that JS creates or toggles (list: ${WORK}/classes-before.txt). No logic changes in app.js, ui/*.js, tts/*.js, llm/*, rag/*, embeddings/*.
  Presentational markup changes in index.html are allowed only inside your own region.
- Restyle only what exists. Do not add search, folders, avatars, upgrade buttons or any feature from the refs.
- Light and dark themes both work ([data-theme] + prefers-color-scheme, same pattern as today).
- Read ${FLOOR} once before your first edit and obey it.
- Use tokens from styles/tokens.css. Never hard-code a colour that a token covers.
- index.html is shared: edit only your region, with unique anchors. If an Edit fails because the file changed, re-read and retry.
`

const DONE = `
DONE LOOKS LIKE (all must be true):
1. Every element in the inventory below is restyled; each area reports every element as done.
2. Element ids: ${WORK}/ids-before.txt equals the ids in index.html now.
3. Every class in ${WORK}/classes-before.txt still has a CSS rule.
4. At ${APP_URL} the status reaches "Ready". Sending "Say hi in five words" streams a reply. TTS play works. No console errors.
5. Network: no host outside ${WORK}/hosts-before.txt.
6. Screenshots exist for light + dark, desktop 1440x900 + mobile 390x844, in 4 states: welcome, chat with a reply, sidebar open, tour step 1.
7. Text contrast meets WCAG AA in both themes, including text over the backdrop.
8. prefers-reduced-motion: backdrop static, no rise/slide animations.
9. Animations use transform/opacity only; backdrop drift pauses while generating.
10. sw.js CACHE version bumped; every new CSS file is precached; Bricolage removed; a reload works offline.
11. Mobile <=768px: no horizontal scroll, composer reachable, sidebar becomes a sheet, tour card is a bottom sheet.
12. Onboarding tour anchors and spotlights the right element on every step.
13. PRODUCT.md and DESIGN.md exist and match the shipped CSS.
`

// Each area owns ONE css file. Elements = "each element to be updated".
const AREAS = [
  {
    key: 'shell', file: 'styles/shell.css', html: 'the <header class="app-header"> block',
    elements: [
      'App frame: content floats over the backdrop; no hard page bar',
      'Logo + title (.app-icon, .app-title, .app-title-accent): Geist display, accent word in --accent',
      'Status pill (#statusPill, .status-indicator, .status-text): glass-free soft pill with a breathing orb; loading = slow pulse, ready = steady glow, error = red, no pulse',
      'Status details popover (#statusDetails, .status-section, .status-item, .status-label, .status-value): floating rounded card, rise-in',
      'Theme toggle + settings button (.icon-btn, .theme-toggle, .settings-btn): soft white square buttons like ref001 top-right',
      'Header layout on mobile: no wrap, no overflow',
      'PWA chrome: <meta name="theme-color"> (index.html, incl. the two inline scripts that set it per theme) and theme_color/background_color in manifest.webmanifest match the new backdrop',
      'App icons (assets/icons/icon.svg + PNGs): check for the old orange; if present, recolour to the new accent (regenerate PNGs from the svg with sips)',
    ],
  },
  {
    key: 'conversation', file: 'styles/conversation.css', html: 'the .welcome-message block inside #chatTranscript',
    elements: [
      'Welcome state (.welcome-message, .welcome-eyebrow, h2, .welcome-accent, .welcome-lede): centred greeting like ref001; eyebrow becomes a soft green tag pill; keep the copy',
      'Capability chips (.capability-chips, .capability-chip): white rounded chips with small line icons, like ref001 prompt chips (stay non-interactive)',
      'Loading line (.loading-status): soft text with a flowing shimmer',
      'Transcript layout (#chatTranscript): comfortable width, room for the backdrop at the bottom',
      'User message (.message.user, .message-role, .message-content): tinted rounded bubble, right side',
      'Assistant message: readable white/slate rounded card over the backdrop, rise-in on arrival, soft caret while streaming',
      'Markdown inside messages: headings, lists, links, tables, inline code, code blocks, copy button',
      'Sources (.sources-panel, .sources-header, .sources-list, .source-item, .no-sources-note) and .rag-status',
      'Feedback (.error-message, .success-message)',
      'TTS (.tts-controls, .tts-button-row, .tts-button, .tts-action-btn, .download-chat-btn, .download-audio-btn, .tts-progress-container, .tts-progress-bar, .tts-progress-fill, .tts-progress-text): round icon buttons, flowing green fill',
    ],
  },
  {
    key: 'composer', file: 'styles/composer.css', html: 'the .chat-input-container block',
    elements: [
      'Input card (.chat-input-container, .input-wrapper): white rounded card, soft shadow, green focus halo, like ref001',
      'Textarea (.chat-input) and placeholder',
      'Send button: round green button with arrow, clear disabled state',
      'Stop button: round ink button with a square icon',
      'Counters (.input-stats, #tokenCounter, #timeCounter): small muted Geist Mono',
      'Mobile: docked to the bottom with safe-area padding',
    ],
  },
  {
    key: 'sidebar', file: 'styles/sidebar.css', html: 'the <aside class="sidebar"> block',
    elements: [
      'Panel (#sidebar, .sidebar, .open): floating rounded card inset from the edges, like ref001 left panel; slide+fade in; mobile sheet with scrim',
      'Sidebar header and close toggle (.sidebar-header, .sidebar-toggle)',
      'Section titles (.settings-section h3): quiet sentence-case labels',
      'Selects and fields (.form-group, .form-control): soft filled fields like ref001 search box',
      'Sliders (.slider): green filled track, round thumb',
      'Toggles (.toggle-label, .toggle-switch, .toggle-text): green pill switch',
      'Info icons and tooltips (.info-icon, .tooltip, .tooltip-left, .tooltip-right, .label-with-info, .field-hint)',
      'Drop zone (#fileDropZone, .drop-zone-content, .drop-icon, .drop-hint, .drag-over): rounded dashed well, drag-over = green wash + lift',
      'Document stats and list (.documents-info, .document-list-container, .document-list, .no-documents, document items)',
      'Action rows (.document-actions, .action-buttons)',
    ],
  },
  {
    key: 'onboarding', file: 'styles/onboarding.css', html: 'none (JS builds the tour)',
    elements: [
      'Tour root and dim (.ob-root), spotlight cutout (radius follows the new cards)',
      'Tour card (.ob-card, .ob-card--center), beak, step dots, buttons',
      'Live state line inside the card',
      'Mobile bottom sheet',
      'Help button and menu (.ob-help, .ob-help-btn, .ob-help-menu): same icon-button family as the header',
    ],
  },
]

const inventory = AREAS.map(a => `[${a.key} → ${a.file}]\n- ` + a.elements.join('\n- ')).join('\n\n')

// ---------- Phase 1: Foundation (alone: it creates the files the others own) ----------
phase('Foundation')
const foundation = await agent(`
You set up the foundation for a full visual refresh of the LLM on Web PWA in ${ROOT}. Look at both refs first.
${DIRECTION}
${RULES}

Do, in order:
0. Run \`git -C ${ROOT} branch --show-current\`. If it prints "main", STOP: return boots_clean=false and notes="on main".
   Add ".impeccable" and ".claude" lines to ${ROOT}/.dockerignore (nginx must not serve them).
1. Baselines in ${WORK}/ (create the folder): ids-before.txt (every id in index.html + ids JS sets), classes-before.txt
   (every class JS creates/toggles: grep className, classList, class= in *.js), hosts-before.txt (every https host the code calls).
2. PRODUCT.md at the root, from CLAUDE.md and README.md: product truth only (users, purpose, privacy promise, constraints). No visual rules.
   Mode: Operate. State in your notes that answers were inferred from the brief.
3. ${WORK}/direction.md: read /Users/varunnidhi/.claude/skills/impeccable/reference/new-work-world.md, then write the DIRECTION above
   as its direction contract (THESIS, OWN-WORLD, STORY, FIRST VIEWPORT, FORM), made concrete: exact token values for both themes,
   motion durations, shadow scale. Every later agent and the documenter read this file.
4. Split styles.css into styles/tokens.css, styles/base.css, ${AREAS.map(a => a.file).join(', ')}. Move rules by area, then delete styles.css.
   Link them from index.html in that order. Update sw.js precache list and bump its CACHE version.
5. Write the NEW tokens.css (both themes, retire old values and aliases where nothing needs them) and base.css: body, type, focus ring,
   scrollbars, shared .btn / .btn-primary (ink pill like ref001 "New chat") / .btn-secondary / .btn-danger, shared .icon-btn, and the backdrop.
6. Backdrop: add the inline SVG hills + sky to index.html just inside <body> (aria-hidden, pointer-events none), styled in base.css.
7. Retire Bricolage: remove its @font-face, files and sw.js entries.
8. Load ${APP_URL}, confirm the app still boots with no console errors.
Do NOT restyle area elements beyond what moving + new tokens does; the area agents do that next.`,
  {
    label: 'foundation', phase: 'Foundation', effort: 'high',
    schema: {
      type: 'object',
      properties: {
        files_written: { type: 'array', items: { type: 'string' } },
        token_summary: { type: 'string' },
        boots_clean: { type: 'boolean' },
        notes: { type: 'string' },
      },
      required: ['files_written', 'token_summary', 'boots_clean', 'notes'],
    },
  })
if (!foundation || !foundation.boots_clean) {
  log('Foundation failed or app does not boot. Stopping before element work.')
  return { stopped: 'foundation', foundation }
}
log(`Foundation done: ${foundation.token_summary}`)

// ---------- Phase 2: Elements (parallel, one file each) ----------
phase('Elements')
const AREA_SCHEMA = {
  type: 'object',
  properties: {
    elements: {
      type: 'array',
      items: {
        type: 'object',
        properties: { name: { type: 'string' }, status: { type: 'string', enum: ['done', 'blocked'] }, note: { type: 'string' } },
        required: ['name', 'status', 'note'],
      },
    },
    html_changed: { type: 'boolean' },
  },
  required: ['elements', 'html_changed'],
}
const areaResults = await parallel(AREAS.map(a => () => agent(`
You restyle the "${a.key}" area of the LLM on Web PWA in ${ROOT}. Look at both refs and ${WORK}/direction.md first.
${DIRECTION}
${RULES}

You own ONLY ${a.file}. Your index.html region: ${a.html}. Do not touch other CSS files; tokens.css and base.css are read-only for you
(if you need a token, say so in a note and use a local custom property).

Update EACH element below. Report every one as done or blocked:
- ${a.elements.join('\n- ')}

${DONE}

Do NOT use Chrome: five agents run at once and would fight over one browser, its localStorage and the GPU.
To look at your work, use only: /Users/varunnidhi/.claude/skills/impeccable/scripts/impeccable shot ${APP_URL} --viewport 1440x900,390x844 --out ${WORK}/shots-${a.key}
(welcome state, current theme). Read the CSS carefully for the other states and dark theme. The QA agent checks those in the browser.`,
  { label: `area:${a.key}`, phase: 'Elements', schema: AREA_SCHEMA })
  .then(r => r && ({ area: a.key, ...r }))))

const blocked = areaResults.filter(Boolean).flatMap(r => r.elements.filter(e => e.status === 'blocked').map(e => `${r.area}: ${e.name} (${e.note})`))
const missingAreas = AREAS.filter((a, i) => !areaResults[i]).map(a => a.key)
if (missingAreas.length) log(`Areas with no result: ${missingAreas.join(', ')}`)
if (blocked.length) log(`Blocked elements: ${blocked.length}`)

// ---------- Phase 3: Verify (one browser agent) ----------
const QA_SCHEMA = {
  type: 'object',
  properties: {
    pass: { type: 'boolean' },
    checks: {
      type: 'array',
      items: { type: 'object', properties: { item: { type: 'string' }, pass: { type: 'boolean' }, evidence: { type: 'string' } }, required: ['item', 'pass', 'evidence'] },
    },
    fixes: {
      type: 'array',
      items: { type: 'object', properties: { file: { type: 'string' }, element: { type: 'string' }, problem: { type: 'string' }, fix: { type: 'string' } }, required: ['file', 'element', 'problem', 'fix'] },
    },
  },
  required: ['pass', 'checks', 'fixes'],
}
const qaPrompt = (round) => `
You are the only QA agent for the LLM on Web redesign (round ${round}) in ${ROOT}. Edit nothing.
${DIRECTION}
${DONE}

ELEMENT INVENTORY:
${inventory}

Known blocked elements from the build: ${blocked.length ? blocked.join('; ') : 'none'}.

How:
- Grep/diff for checks 2, 3, 10 (ids, classes, sw.js).
- Browser checks: open ${APP_URL} in ONE new Chrome tab (claude-in-chrome tools, load in one ToolSearch call); wait for "Ready";
  run the send test; read console and network. The tour auto-starts on first launch (localStorage key "llm-web-onboarded");
  use its Skip button before the non-tour shots, and the help menu to restart it for the tour shots. Switch theme with the toggle, resize for mobile, open the sidebar, start the tour
  from the help menu. Emulate reduced motion where you can; otherwise read the CSS for it.
- Screenshots: ${'/Users/varunnidhi/.claude/skills/impeccable/scripts/impeccable'} shot ${APP_URL} --viewport 1440x900,390x844 --out ${WORK}/shots-r${round}
  for the welcome state; Chrome screenshots for the other states. Save under ${WORK}/shots-r${round}/.
- Hold the screenshots against ${FLOOR} and the refs' mood. Ugly, flat or lifeless counts as a failure too.
Return one check per DONE item and one fix per real problem (file + element + exact change). pass = every check passes.
Close your tab at the end.`

phase('Verify')
let qa = await agent(qaPrompt(1), { label: 'qa:1', phase: 'Verify', effort: 'high', schema: QA_SCHEMA })

// ---------- Phase 4: Fix, then re-verify once ----------
let fixReport = null
if (qa && qa.fixes.length) {
  phase('Fix')
  fixReport = await agent(`
Apply these QA fixes to the LLM on Web redesign in ${ROOT}. Apply each one; skip none silently.
${DIRECTION}
${RULES}
${DONE}
FIXES:
${JSON.stringify(qa.fixes, null, 2)}
Return one line per fix: applied / not applied + why.`, { label: 'fix', phase: 'Fix' })
  phase('Verify')
  qa = await agent(qaPrompt(2), { label: 'qa:2', phase: 'Verify', effort: 'high', schema: QA_SCHEMA })
}

// ---------- Phase 5: Document ----------
phase('Document')
const doc = await agent(`
Project root: ${ROOT}. Artifact: index.html, styles/*.css. PRODUCT.md: ${ROOT}/PRODUCT.md.
Spec: /Users/varunnidhi/.claude/skills/impeccable/reference/document.md. Boundary: project root. No DESIGN.md exists yet.
Direction contract (THESIS, OWN-WORLD, STORY, FIRST VIEWPORT, FORM): read ${WORK}/direction.md.`, { label: 'document', phase: 'Document', agentType: 'impeccable-documenter' })

const failed = qa ? qa.checks.filter(c => !c.pass) : []
return {
  done: !!qa && qa.pass && !blocked.length && !missingAreas.length,
  failed_checks: failed,
  open_fixes: qa ? qa.fixes : 'qa did not run',
  blocked,
  missingAreas,
  fixReport,
  doc,
  shots: `${WORK}/shots-r${fixReport ? 2 : 1}/`,
}
