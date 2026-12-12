# Direction: organic refresh (LLM on Web)

Surface: the whole app, one screen. Mode: **Operate**, so the build is code-led with no comps. The world contributes only type, palette, density and one signature move. It never changes the layout, the navigation model or the controls.

Pin: this direction was pinned whole by the workflow brief ("DIRECTION (fixed; do not re-decide)"). No concept-seed roll was run and no decision page was shown. The pin came from the brief and was not separately confirmed with the user.

## Direction contract

**THESIS.** A private assistant that feels like a quiet place, not a console. Floating soft surfaces sit over a calm living landscape. The product's promise is "nothing leaves your device", and the screen supports it by feeling grounded, local and unhurried. It refuses the category default: a grey chat column with hairline dividers and a single loud accent. It also refuses the editorial, hairline-first look this app had before (cream, orange, mono eyebrows, 4px corners).

**OWN-WORLD.** A mist-green sky fading into four original rolling-hill layers at the bottom of the viewport. Near-white surfaces (light) or lifted slate surfaces (dark) float above it with big radii and soft layered shadows. Borders are not the primary edge. The only hue is a meadow green held in `--accent`. Black-ink pills are used for primary actions, soft white squares for icon buttons, and soft tag pills where an eyebrow used to be. With all content removed, you would still recognise it as a misty meadow at dawn (or a teal night) under rounded white cards.

**STORY.** The visitor sees what this is (a local AI that runs in the browser) and sees the model loading calmly, with the status orb breathing. Once it is ready, they type into the floating composer and watch the reply rise in as a card. They can hear it read aloud and download it. They can open settings to tune generation or drop in documents for RAG. At no point does the screen suggest that data leaves the device.

**FIRST VIEWPORT.** At the top, a transparent header band holds the logo and title on the left. On the right are the status pill with its breathing orb, then the help, theme and settings buttons as soft 40px white squares. The page has no hard bar. In the centre column (max 860px), the welcome state sits optically centred: a soft green tag pill ("100% on-device · no server", sentence case), the Geist 600 display heading at `--text-display` with "locally" in `--accent-ink`, the lede at 65ch, three white capability chips, and the loading line. The floating composer card sits in the bottom third, above the hill band, and is the primary action. The hills fill the bottom 30vh behind everything. They are the signature move.

**Signature move.** The living backdrop. Four hill layers drift by parallax (far 1.2%, near 4% of their width) on 40 to 90s alternate loops. The drift pauses while a reply is generating, so the land holds its breath while the model speaks. Under reduced motion it is completely static.

**FORM.** Pinned. `seed: none (pinned)`: "Mood: organic and alive. A calm living landscape behind floating, soft, rounded surfaces." Refs (mood only, never content or layout): llmonweb-ref001.webp (floating panels over green hills, ink "New chat" pill, soft white square icon buttons, green round send), llmonweb-ref002.webp (sky into hills, soft green tag pills, big-radius cards).

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance.

---

## Tokens (styles/tokens.css is the source of truth)

| Token | Light | Dark | Use |
|---|---|---|---|
| `--bg` | `#E9F1EC` | `#0C1A1B` | page ground under the backdrop |
| `--sky-top` / `--sky-bottom` | `#D6E6E2` / `#EEF4F0` | `#081314` / `#12282A` | backdrop gradient |
| `--mist` | `#F6FAF7` | `#183335` | radial glow over far hills |
| `--hill-1..4` (far to near) | `#CFE0D5` `#AFCDB8` `#8CB99A` `#67A27B` | `#173532` `#1C4237` `#21503D` `#265C44` | hill fills |
| `--surface` | `#FBFCFA` | `#1A2A2C` | floating cards, panels, icon buttons |
| `--surface-sunk` | `#EEF2EF` | `#142224` | filled fields, wells, code |
| `--ink` | `#15201B` | `#E8F0EC` | text; ink-pill fill |
| `--ink-secondary` | `#56635C` | `#9DB0A8` | muted text |
| `--line` | `#DCE4DF` | `#2A3B3D` | rare quiet divider only |
| `--accent` | `#2D7553` | `#7CC79B` | THE hue. Fills, rings, active states |
| `--on-accent` | `#FFFFFF` | `#0E1A16` | text/icon on accent fill |
| `--accent-hover` | mix(accent 84%, ink) | same formula | hover on accent fills |
| `--accent-ink` | mix(accent 80%, ink) | same formula | accent-coloured text, esp. on tints |
| `--accent-soft` | mix(accent 12%, surface), opaque | same | tinted surfaces that carry text (user bubble, tag pill) |
| `--accent-wash` | accent 10%, transparent | same | halos and hover washes only, never under text |
| `--success` / `--warning` | `#2D7553` / `#B5701A` | `#2D7553` / `#E0A44A` | state dots; warning is never body text |
| `--danger` / `--on-danger` | `#C23B2C` / `#FFF` | same | danger fills (JS toasts use white on it) |
| `--danger-ink` | `#A8322A` | `#FF8A7A` | danger as text |
| `--scrim` | `rgb(16 32 26 / .45)` | `rgb(0 0 0 / .6)` | onboarding dim, mobile sheet scrim |
| `--selection` | mix(accent 26%, surface) | same | ::selection |

Measured contrast: ink on surface 16.3 (light) and 12.8 (dark). Ink-secondary on surface 6.1 and 6.5; on bg 5.3 and 7.8. Accent text on surface 5.2 and 7.4; on bg 4.7 and 8.9. On-accent on accent 5.5 and 8.9. Accent-ink on accent-soft 6.3 (light).

Kept only for JS inline `cssText` (do not use in CSS): `--border`, `--radius`, `--text-primary`, `--text-secondary`.
Retired: `--radius-sharp`, `--radius-input`, `--hairline`, `--hairline-w`, `--shadow-pop`, `--primary-*`, `--secondary-color`, `--background`, `--accent-color`, every orange value, Bricolage Grotesque.

### Shape

| Token | Value | Use |
|---|---|---|
| `--radius-panel` | 24px | sidebar, status popover, tour card, composer card |
| `--radius-card` | 20px | message cards, sources, doc list, drop zone |
| `--radius-control-lg` | 14px | icon buttons, larger fields |
| `--radius-control` | 12px | selects, inputs, document rows |
| `--radius-xs` | 6px | inline code only |
| `--radius-pill` | 999px | buttons, chips, tag pills, status pill, toggles |

### Shadow scale (always offset + soft blur, plus a 1px `--edge` ring; dark multiplies alpha by 3)

- `--shadow-1`: resting controls (icon buttons, chips, secondary buttons).
- `--shadow-2`: cards and the hover state of controls.
- `--shadow-3`: floating panels and popovers (sidebar, status details, tour card, help menu, composer).

Do not use zero-offset coloured glows for depth. `--focus-halo` (4px accent wash) is a focus signal only.

### Type

- Geist 400/500/600 for display and UI; there is no 700 or above (that would be faux bold). Geist Mono 400/500 for numbers, token counts, timings, file sizes and code only. Never use it as an "eyebrow" costume.
- Scale: `--text-xs` .75rem (the floor for meta text, never smaller), `--text-sm` .875rem, `--text-md` 1rem, `--text-lg` 1.125rem, `--text-xl` 1.375rem, `--text-display` clamp(2rem, 4.5vw, 3rem).
- Headings: weight 600, -0.02em tracking, `text-wrap: balance`. Body line-height 1.6, measure 65–75ch.
- **Banned:** ALL-CAPS mono labels (`.welcome-eyebrow`, `.message-role`, `.status-section h4`, `.settings-section h3`, `.sources-header`, `.code-lang`, `.ob-counter`, `.ob-eyebrow`). Use sentence case. Where a label must stand out, use a soft tag pill: `--accent-soft` background, `--accent-ink` text, `--radius-pill`, `--text-xs` and weight 500.

### Motion (transform and opacity only)

| Token | Value | Use |
|---|---|---|
| `--ease-out` | cubic-bezier(.16, 1, .3, 1) | every entrance and hover |
| `--ease-in-out` | cubic-bezier(.65, 0, .35, 1) | backdrop drift |
| `--dur-fast` | 140ms | hover lift, press |
| `--dur` | 220ms | state changes, toggles, sheet/sidebar slide |
| `--dur-slow` | 420ms | `rise-in` for messages, popovers, tour card |
| `--dur-breathe` | 3.6s | status orb |
| `--dur-flow` | 1.8s | progress sheen |
| `--lift` | translateY(-2px) | gentle hover lift |

Shared keyframes in base.css: `rise-in` (opacity 0, translateY(8px) to rest), `breathe` (a halo pseudo-element scaling 1 to 2.4 while fading; put it on `::after` of the orb so the orb itself stays solid), `flow` (translateX(-100%) to 100%, for a sheen pseudo-element inside a progress fill), and `hill-drift`.

"Alive" cues and their owners:
- Breathing status orb: shell.css. Loading breathes; ready shows a steady accent dot with no motion; error is `--danger` with no motion.
- `rise-in` on messages and popovers: conversation.css, shell.css, onboarding.css.
- Hover lift: base.css `.btn` and `.icon-btn`; areas reuse `--lift`.
- Flowing fill on progress bars: conversation.css.
- Green focus halo: base `:focus-visible`, plus `--focus-halo` on fields and the composer.

There is one authored moment, the backdrop. Everything else stays subtle. Do not animate blur, filter, backdrop-filter, width, height, top or left. Do not use glass or blur. Under `prefers-reduced-motion`, everything is static (base.css forces it globally).

## Backdrop rules (base.css + index.html, owned by Foundation)

- `.backdrop` is fixed at `z-index: -1` and holds four inline SVG `.backdrop-hill--1..4` layers at the bottom. The band is `--backdrop-height` = clamp(150px, 30vh, 320px), or clamp(110px, 22vh, 220px) at 768px and below.
- The drift pauses while generating: `:root:has(#stopBtn[style*="inline-flex"]) .backdrop-hill { animation-play-state: paused }`.
- **Contrast rule (binding for every area):** no text sits directly on the hill band. Muted or accent text measured 2.1:1 on the near light hill. Any text that can land in the bottom 30vh (composer, counters, the transcript scrolling behind it, the tour sheet) must ride on an opaque `--surface` or `--accent-soft` surface. Above the hills (the sky), ink and ink-secondary pass AA in both themes.
- Areas must not paint opaque full-bleed backgrounds (header bar, composer strip, main column) that hide the landscape. Float cards instead.

## Area hand-off

- shell.css: the header is transparent over the sky with no bottom border. The status pill is a `--surface` pill with `--shadow-1`. Its popover is a `--radius-panel` card with `--shadow-3` and `rise-in`. `.settings-btn[aria-expanded="true"]` uses an accent fill. Update `<meta name="theme-color">` to the new grounds: light `#D6E6E2` (sky-top), dark `#081314`.
- conversation.css: messages become cards (assistant: `--surface` with `--shadow-2` and `--radius-card`; user: `--accent-soft` bubble aligned right). Kill `.message-role::after` hairlines and the user message's left-border bar (craft-floor ban).
- composer.css: a floating `--surface` card with `--radius-panel` and `--shadow-3`, plus `--focus-halo` on focus-within. Send is a round `--accent` button and stop is a round ink button. `.btn-primary` is now an ink pill globally, so the composer scopes its own send style.
- sidebar.css: a floating inset panel (`--radius-panel`, `--shadow-3`). Fields are filled `--surface-sunk` with no border. Toggles and sliders are accent. `.drop-hint` and `.field-hint` must be at least `--text-xs`.
- onboarding.css: the dim uses `--scrim`. The spotlight radius follows the target, the card uses `--radius-panel`, and on mobile it becomes a bottom sheet with rounded top corners. Replace the `.ob-status` left-border bar with an `--accent-soft` tinted block.
