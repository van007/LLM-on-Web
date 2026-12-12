# DESIGN.md

Design system for LLM on Web (organic refresh). The source of truth is
`styles/tokens.css`; every value below is copied from it or from the area
stylesheets named alongside. If they disagree, the CSS wins and this file is stale.

Mood: organic and alive. A calm living landscape behind floating, soft, rounded
surfaces. One accent hue (meadow green) held in `--accent`.

## Stylesheets

| File | Owns |
|---|---|
| `styles/tokens.css` | All tokens, light and dark |
| `styles/base.css` | Reset, type, browser surfaces, shared buttons, shared keyframes, living backdrop, reduced motion |
| `styles/shell.css` | Header, app icon, status pill and details |
| `styles/conversation.css` | Welcome, messages, sources, RAG status, toasts, TTS controls, progress |
| `styles/composer.css` | Chat input container and controls |
| `styles/sidebar.css` | Settings sidebar, form controls, toggles, drop zone, document list |
| `styles/onboarding.css` | Guided tour card, spotlight, help menu |

## Colour tokens

Light is the default. Dark applies via `[data-theme="dark"]`, or via
`prefers-color-scheme: dark` when `data-theme` is not `"light"`.

| Token | Light | Dark | Role |
|---|---|---|---|
| `--bg` | `#E9F1EC` | `#0C1A1B` | Backdrop base |
| `--sky-top` | `#D6E6E2` | `#081314` | Sky gradient, top of viewport |
| `--sky-bottom` | `#EEF4F0` | `#12282A` | Mist near the horizon |
| `--mist` | `#F6FAF7` | `#183335` | Soft glow over the far hills |
| `--hill-1` | `#CFE0D5` | `#173532` | Farthest hill, palest |
| `--hill-2` | `#AFCDB8` | `#1C4237` | |
| `--hill-3` | `#8CB99A` | `#21503D` | |
| `--hill-4` | `#67A27B` | `#265C44` | Nearest hill, deepest |
| `--surface` | `#FBFCFA` | `#1A2A2C` | Floating cards and panels |
| `--surface-sunk` | `#EEF2EF` | `#142224` | Filled fields, wells, code |
| `--ink` | `#15201B` | `#E8F0EC` | Primary text |
| `--ink-secondary` | `#56635C` | `#9DB0A8` | Muted text |
| `--line` | `#DCE4DF` | `#2A3B3D` | Rare quiet dividers, never the primary edge |
| `--accent` | `#2D7553` | `#7CC79B` | The only hue |
| `--on-accent` | `#FFFFFF` | `#0E1A16` | Text on accent fills |
| `--success` | `#2D7553` | (inherits light) | Same value as light accent |
| `--warning` | `#B5701A` | `#E0A44A` | Dots and icons only |
| `--danger` | `#C23B2C` | (inherits light) | Fill with white text |
| `--on-danger` | `#FFFFFF` | (inherits light) | |
| `--danger-ink` | `#A8322A` | `#FF8A7A` | Danger as text on surfaces |
| `--scrim` | `rgb(16 32 26 / 0.45)` | `rgb(0 0 0 / 0.6)` | Modal and sheet backdrop |
| `--shadow-rgb` | `24 48 38` | `0 0 0` | Shadow colour channels |
| `--shadow-k` | `1` | `3` | Shadow strength multiplier |
| `--edge` | `rgb(24 48 38 / 0.05)` | `rgb(255 255 255 / 0.06)` | 1px perimeter ring inside shadows |

Light contrast notes from tokens.css: `--ink-secondary` 6.1:1 on surface, 5.3:1 on bg;
`--accent` 5.2:1 on surface, 4.7:1 on bg, white text on accent 5.5:1; white on `--danger` 5.3:1.

### Derived from `--accent` (both themes)

| Token | Value | Role |
|---|---|---|
| `--accent-hover` | `color-mix(in oklab, var(--accent) 84%, var(--ink))` | Hover fill |
| `--accent-ink` | `color-mix(in oklab, var(--accent) 80%, var(--ink))` | Accent as text on tints |
| `--accent-wash` | `color-mix(in srgb, var(--accent) 10%, transparent)` | Halos and hover washes, never under text |
| `--accent-soft` | `color-mix(in srgb, var(--accent) 12%, var(--surface))` | Opaque tint that may carry text |
| `--selection` | `color-mix(in srgb, var(--accent) 26%, var(--surface))` | Text selection |
| `--focus-ring` | `2px solid var(--accent)` | Focus outline |
| `--focus-halo` | `0 0 0 4px var(--accent-wash)` | Soft green focus halo |

Legacy aliases kept only for JS inline styles (do not use in CSS):
`--border` = `--line`, `--radius` = `--radius-control`, `--text-primary` = `--ink`,
`--text-secondary` = `--ink-secondary`.

## Shape

| Token | Value | Used for |
|---|---|---|
| `--radius-panel` | 24px | Composer, sidebar, status details, tour card |
| `--radius-card` | 20px | Messages, loading status, drop zone, document list, help menu, spotlight |
| `--radius-control-lg` | 14px | Icon buttons, code blocks, sources panel, tooltips |
| `--radius-control` | 12px | Inputs, form controls, document items, error message, app icon |
| `--radius-xs` | 6px | Inline code |
| `--radius-pill` | 999px | Buttons, status pill, chips, tags, RAG status, toggles, progress bars |
| `--space` | 8px | Base spacing unit, use multiples |

No hairline-first editorial borders and no `--radius-sharp`. Edges come from the
shadow scale, whose first layer is a 1px `--edge` ring.

## Shadows

Always an offset plus a soft blur, plus the 1px edge ring. Dark raises strength via `--shadow-k: 3`.

```css
--shadow-1: 0 0 0 1px var(--edge),
            0 1px 2px rgb(var(--shadow-rgb) / calc(0.06 * var(--shadow-k))),
            0 2px 8px -2px rgb(var(--shadow-rgb) / calc(0.08 * var(--shadow-k)));
--shadow-2: 0 0 0 1px var(--edge),
            0 1px 2px rgb(var(--shadow-rgb) / calc(0.05 * var(--shadow-k))),
            0 8px 20px -6px rgb(var(--shadow-rgb) / calc(0.12 * var(--shadow-k))),
            0 20px 40px -16px rgb(var(--shadow-rgb) / calc(0.12 * var(--shadow-k)));
--shadow-3: 0 0 0 1px var(--edge),
            0 2px 4px rgb(var(--shadow-rgb) / calc(0.06 * var(--shadow-k))),
            0 16px 32px -8px rgb(var(--shadow-rgb) / calc(0.16 * var(--shadow-k))),
            0 40px 72px -24px rgb(var(--shadow-rgb) / calc(0.20 * var(--shadow-k)));
```

## Type

Self-hosted in `assets/fonts/fonts.css` (offline, no font CDN). Bricolage Grotesque is retired.

| Token | Value | Role |
|---|---|---|
| `--font-display` | `'Geist', ui-sans-serif, system-ui, sans-serif` | Headings |
| `--font-body` | `'Geist', ui-sans-serif, system-ui, sans-serif` | UI and body |
| `--font-mono` | `'Geist Mono', ui-monospace, 'SF Mono', Menlo, monospace` | Numbers and code only |

Weights shipped: Geist 400, 500, 600; Geist Mono 400, 500. Never request 700+.

Scale: `--text-xs` 0.75rem, `--text-sm` 0.875rem, `--text-md` 1rem, `--text-lg` 1.125rem,
`--text-xl` 1.375rem, `--text-display` `clamp(2rem, 4.5vw, 3rem)`.

No ALL-CAPS mono eyebrows. Labels use soft tag pills. No emoji or Unicode glyphs as
icons: markers are CSS (dots via `::before`, the sources chevron via `::after`) or inline SVG.

## Motion

Animate `transform` and `opacity` only. No animated blur, filter, backdrop-filter,
colour, background or shadow: those change instantly. Transition lists contain
only `transform`/`opacity` (plus `visibility 0s` steps where a panel hides).

| Token | Value | Role |
|---|---|---|
| `--ease-out` | `cubic-bezier(0.16, 1, 0.3, 1)` | Exponential ease-out |
| `--ease-in-out` | `cubic-bezier(0.65, 0, 0.35, 1)` | Backdrop drift, flow |
| `--dur-fast` | 140ms | Hover, press |
| `--dur` | 220ms | State changes, toggles |
| `--dur-slow` | 420ms | Rise-in for messages and popovers |
| `--dur-breathe` | 3.6s | Status orb |
| `--dur-flow` | 1.8s | Progress sheen |
| `--transition` | `var(--dur) var(--ease-out)` | Shorthand |
| `--lift` | `translateY(-2px)` | Gentle hover lift |

Shared keyframes (`styles/base.css`): `rise-in` (opacity 0 + translateY 8px to rest),
`breathe` (status orb halo, scale 1 to 2.4 and fade), `flow` (sheen translateX -100% to 100%),
`hill-drift` (translate3d ±`--drift-x`). Tour: `ob-fade-in`, `ob-rise-center`,
`ob-sheet-up`, `ob-sheet-down`.

### Living backdrop

`.backdrop` is fixed behind everything (`z-index: -1`): a radial `--mist` glow over a
`--sky-top` to `--sky-bottom` linear gradient, plus four original inline-SVG hill layers
of height `--backdrop-height` (`clamp(150px, 30vh, 320px)`; mobile `clamp(110px, 22vh, 220px)`).
Text never sits directly on the hills; every text block over the hill band rides on a surface.

| Layer | Colour | `--drift-x` | `--drift-time` | Delay |
|---|---|---|---|---|
| `.backdrop-hill--1` | `--hill-1` | 1.2% | 90s | -20s |
| `.backdrop-hill--2` | `--hill-2` | 2% | 70s | -45s |
| `.backdrop-hill--3` | `--hill-3` | 3% | 55s | -10s |
| `.backdrop-hill--4` | `--hill-4` | 4% | 40s | -30s |

Each runs `hill-drift` with `--ease-in-out`, `infinite alternate`.

**Pause while generating** (`styles/base.css`, "Hold still while a reply is generating"):

```css
:root:has(#stopBtn[style*="inline-flex"]) .backdrop-hill {
    animation-play-state: paused;
}
```

### Reduced motion

`@media (prefers-reduced-motion: reduce)` in `styles/base.css` sets
`animation: none !important; transition: none !important; scroll-behavior: auto !important`
on every element and pseudo-element. The backdrop is static, and there are no rise-in or sheet slides.

## Mobile (max-width: 768px)

- **Composer** (`styles/composer.css`): docked to the bottom edge, `margin: 0`,
  padding `12px 12px calc(10px + env(safe-area-inset-bottom, 0px)) 16px`,
  radius `var(--radius-panel) var(--radius-panel) 0 0`. Focus halo drawn inset so it does not clip.
- **Sidebar** (`styles/sidebar.css`): a sheet inset by `--space` on all sides (bottom adds the
  safe-area inset), closed at `translateY(32px)`, open at `transform: none`, with
  `box-shadow: var(--shadow-3), 0 0 0 100vmax var(--scrim)` so the scrim fades with it.
- **Tour card** (`styles/onboarding.css`): a bottom sheet (`left/right/bottom: 0`, max-height 85vh,
  radius `var(--radius-panel) var(--radius-panel) 0 0`, grab handle, `ob-sheet-up`). When the
  spotlit target sits in the lower half of the viewport (the composer on the "ask" steps),
  JS adds `.ob-card--top` and the sheet docks at `top: max(8px, env(safe-area-inset-top))`
  with radius `0 0 var(--radius-panel) var(--radius-panel)` and `ob-sheet-down`.
- **Header** (`styles/shell.css`): padding `0 calc(var(--space) * 2)`, app icon 34px,
  status details become a fixed, viewport-anchored panel under the header.
- No horizontal scroll at any width.
