# Design System Specification (`design.md`)

> Extracted directly from live DOM, computed CSS, and rendered visual evidence of `https://www.samsara.com` via `antislop-pixel` (Output B). Every token, contrast ratio, font scale row, radius, and container width below traces directly to measured evidence in `.antislop-pixel/dump.json`, `.antislop-pixel/spec_data.json`, and `.antislop-pixel/before.png`. Unmeasured values are omitted rather than guessed.

---

## 1. Source & Capture Metadata

- **Mode:** Live Link Capture (`capture.py` + `spec.py`)
- **Reference URL:** `https://www.samsara.com`
- **Captured DOM:** `2,812` elements, `55` stylesheets
- **CSS Viewport:** `1520 x 848` CSS px @ DSF `1.25` (full document height `1520 x 9926` CSS px; device render `1900 x 12408` px)
- **Primary Grid Container:** `1360px` max-width centered within `1520px` (`80px` horizontal outer margins)
- **Declared Visual Character:** High-contrast industrial editorial alternating between deep warm charcoal (`#1C1917`) and crisp white (`#FFFFFF`), anchored by sharp `4px` geometry, `1px` architectural hairlines (`#E0DDD5`), bracketed monospace section eyebrows (`[ IN ACTION ]`), and a single high-visibility safety-amber accent (`#FEAE0F`).

---

## 2. Color Palette & Verified Contrast Pairs

### 2.1 Measured Surface, Ink, Accent & Border Tokens

| Token Role | Hex | Measured Occurrences | Visual Role on Reference |
|---|---|---:|---|
| **Surface Dark Primary** | `#1C1917` | 5 fills, 56 ink, 9 borders | Primary dark band ground (Interactive Map Showcase, Case Studies, Closing CTA) & primary dark ink on light |
| **Surface Dark Secondary** | `#221F1B` | 2 fills | Sub-hero textured dark banner & inset dark panels |
| **Surface Dark Footer** | `#403D37` | 4 fills, 1 ink | Footer background & secondary body ink on light surfaces |
| **Surface Light Primary** | `#FFFFFF` | 8 fills, 121 ink | Floating navbar, light editorial bands, & primary ink on dark surfaces |
| **Surface Light Warm** | `#F5F4F1` | 4 fills | Subtle warm-stone inset cards & light content panels |
| **Signal Amber (Primary Accent)** | `#FEAE0F` | 13 fills, 13 borders | Top announcement strip, primary CTA buttons (`#1C1917` ink), editorial phrase underline, & active map route vector |
| **Hairline Border Light** | `#E0DDD5` | 922 borders, 5 fills | Architectural `1px` section dividers, card frames, & stat column top rules |
| **Border Mid / Muted** | `#CCC9C1` | 4 borders | Secondary light borders & subtle control outlines |
| **Border Dark Subtle** | `#716F67` | 7 borders | Dark-mode accordion & footer column dividers |
| **Muted Neutral Ink** | `#9C9890` | 1 ink, 6 borders | Secondary metadata & footer sub-labels on dark surfaces |

### 2.2 Verified WCAG Contrast Ratios

| Foreground | Background | Ratio | WCAG Level | Usage |
|---|---|---:|---|---|
| `#FFFFFF` | `#1C1917` | **17.49:1** | AAA | Headlines & body on dark charcoal bands |
| `#1C1917` | `#FFFFFF` | **17.49:1** | AAA | Headlines & body on white bands & floating navbar |
| `#1C1917` | `#F5F4F1` | **15.90:1** | AAA | Primary text on warm stone panels |
| `#FFFFFF` | `#403D37` | **10.82:1** | AAA | Footer links & text on warm dark slate |
| `#403D37` | `#FFFFFF` | **10.82:1** | AAA | Secondary copy on white |
| `#403D37` | `#F5F4F1` | **9.84:1** | AAA | Secondary copy on warm stone |
| `#1C1917` | `#FEAE0F` | **9.39:1** | AAA | Primary amber CTA button text & top announcement bar |
| `#9C9890` | `#1C1917` | **6.09:1** | AA | Subtle captions / metadata on dark charcoal |

---

## 3. Typography (Measured)

### 3.1 Loaded Font Families & Open-Source / Web Equivalents

| Reference Font | Weights Observed | Observed Usage | Practical Web Pairing for LogiLA |
|---|---|---|---|
| **`Samsara Sans`** | `700` | Wide geometric uppercase display (`h1`, closing `h2`) | `Syne` / `Space Grotesk` / `Plus Jakarta Sans` (700-800 uppercase) |
| **`FK Grotesk`** | `400`, `500`, `700`, `900` | Editorial `h2` (`52px`), body (`16px`), nav (`14px`), buttons (`14-16px`) | `Plus Jakarta Sans` (400 / 500 / 700 / 800) |
| **`FK Grotesk Mono`** | `500`, `700` | Bracketed eyebrows (`[ IN ACTION ]`), accordion markers (`[-]` / `[+]`), telemetry readouts | `IBM Plex Mono` (500 / 700) |
| **`Samsara Script`** | `400` | Occasional handwritten editorial callout annotation | Optional or omit (keep clean operational voice) |

### 3.2 Measured Type Scale

| Role / Element | Font Family | Size | Weight | Line Height | Letter Spacing | Notes |
|---|---|---:|---:|---:|---:|---|
| **Hero Display (`<h1>`)** | `Samsara Sans` | `72px` | `700` | `72px` (1.00) | `normal` | Uppercase wide display, centered over dark full-bleed hero |
| **Closing Display (`<h2>`)** | `Samsara Sans` | `64px` | `700` | `64px` (1.00) | `2.56px` | Full-width dark closing CTA band |
| **Section Headline (`<h2>`)** | `FK Grotesk` | `52px` | `700` | `52px` (1.00) | `normal` | Tight 1.0 leading; key phrase emphasized with `#FEAE0F` underline |
| **Lead / Metric Subhead** | `FK Grotesk` | `24px` | `500`–`700` | `28.8px`–`31.92px` | `normal` | Section intro copy & accordion titles |
| **Body / Lead Copy (`<p>`)** | `FK Grotesk` | `16px` | `500` | `24px` (1.50) | `normal` | Editorial descriptions & hero subheadline |
| **Primary CTA (`<a>`/`<button>`)** | `FK Grotesk` | `16px` | `700` | `16px` (1.00) | `normal` | `#1C1917` text on `#FEAE0F` (`48px`–`50px` tall) |
| **Navbar Link / Compact CTA** | `FK Grotesk` | `14px` | `500`–`700` | `16px`–`20px` | `-0.14px` | Tight crisp navigation & `40px` header CTA |
| **Section Eyebrow (`<p>`)** | `FK Grotesk Mono` | `12px` | `700` | `18px` | `2px` | Uppercase in square brackets: `[ IN ACTION ]`, `[ OUR RECORD ]` |
| **Footer Links** | `FK Grotesk` | `14px` | `400` | `25.2px` | `-0.14px` | `#FFFFFF` links under bold category rules |

---

## 4. Layout, Spacing, Radii & Elevation

- **Outer Canvas & Container:** `1520px` full-bleed bands with inner `1360px` content container (`80px` horizontal gutter on desktop).
- **Border Radii (Sharp Architectural Discipline):**
  - `4px` (`43x` observed) — primary buttons, navbar container, inputs, accordion panels, and map callout box.
  - `2px` (`6x` observed) — micro badges / inline tags.
  - Zero pill-shaped buttons or soft `16px+` rounded cards.
- **Measured Flex / Grid Gaps:** `4px` (10x), `8px` (31x), `12px` (8x), `16px` (14x), `24px` (4x), `32px` (6x), `40px` (7x).
- **Elevation / Shadows:** Flat architectural system (`box-shadow: none` on cards and containers). Visual separation comes from dramatic light/dark ground flips (`#FFFFFF` <-> `#1C1917`) and `1px` crisp hairlines (`#E0DDD5` on light, `#403D37` / `#716F67` on dark).
- **Motion & Transitions:** No heavy scroll-jacking or looping animation tokens measured in static capture (`transition: none` / subtle crisp hover state changes on links & accordions).

---

## 5. Measured Component & Section Rhythm

1. **Top Announcement Strip (optional):** Full-width `40px` height, `#FEAE0F` fill, `#1C1917` underlined link.
2. **Floating Top Navbar:** `1360 x 56px` `#FFFFFF` bar with `4px` radius sitting at `y=56px` over the dark hero; left wordmark + 4–5 tight nav links (`14px`, `-0.14px`) + right `40px` crisp outlined button (`1px solid #1C1917`, `4px` radius).
3. **Full-Bleed Dark Aerial Hero:** Dark photographic/map road backdrop with scrim, centered `72px` wide display H1, `16px` centered value proposition, and inline sharp `4px` input/action bar paired with `#FEAE0F` primary CTA (`50px` tall).
4. **Charcoal Sub-Hero Strip (`#221F1B` / `#403D37`):** 3-column horizontal callout bar (left title, middle summary, right `1px` white-bordered button) bridging hero to white editorial band.
5. **White Impact / Proof Band (`#FFFFFF`):** Left-aligned `52px` H2 with `#FEAE0F` underline accent on key phrase + **3 architectural metric columns** topped by `1px` hairlines (`#E0DDD5` / `#1C1917`), monospace micro-label above giant bold numerals — zero card boxes.
6. **Dark Interactive Platform Split (`#1C1917`):** `[ IN ACTION ]` mono eyebrow + `52px` white H2 + single `1px solid #403D37` split frame:
   - **Left (~40%):** Stacked accordion items separated by `1px` hairlines with monospace `[-]` / `[+]` toggle markers; expanded item reveals 2–3 line description + `#FEAE0F` CTA (`48px` tall, `4px` radius).
   - **Right (~60%):** Dark live route map with high-contrast `#FEAE0F` route path arrow + crisp dark floating telemetry callout (`1px solid #716F67`, vehicle ID, live speed/ETA status badge, location).
7. **White Asymmetric Evidence Band (`#FFFFFF`):** `[ OUR RECORD ]` eyebrow + `52px` H2 + 2-column split (left: 3 hairline-separated operational highlights with crisp `1.5px` stroke icons; right: single sharp-cornered product/field visual).
8. **Dark Full-Width Closing CTA (`#1C1917`):** Centered `64px` uppercase wide display headline + concise 1-line prompt + single `#FEAE0F` CTA button (`48px` tall).
9. **Warm Charcoal Footer (`#403D37`):** Left wordmark, structured link columns with thin `#716F67` category rules, bottom metadata row.

---

## 6. Clean Adaptation Guide for LogiLA Homepage (`/`)

When building **LogiLA's Homepage** in FigCraft & `frontend/` from this measured spec (preserving 100% real project data per `antislop` `R-17` / `R-38`):
- **Keep the exact Samsara architectural DNA:** `#1C1917` dark charcoal <-> `#FFFFFF` crisp white alternation, `#FEAE0F` safety-amber primary CTAs (`#1C1917` bold ink), `4px` sharp corners, `1px` `#E0DDD5` / `#403D37` hairlines, `[ ... ]` monospace section eyebrows, and `[-]` / `[+]` interactive map showcase.
- **Keep 100% real LogiLA / PT Kerja Bagus Mandiri metrics only:**
  - `12 Hub` (koridor distribusi Jabodetabek–Jawa Barat dari Cakung HQ)
  - `7.28 mnt` (error rata-rata prediksi ETA — 82.7% lebih presisi dari estimasi statis)
  - `2.76 ms` (waktu respons kalkulasi ETA p95 real-time)
- **Zero fluff / zero fake claims:** No invented customer logos, no fabricated testimonials, no dead navbar links. Every CTA routes directly into the real working app (**`/app` Armada Live**, **`/app#simulasi` Simulasi ETA**, dan **`/docs` API Docs**).
