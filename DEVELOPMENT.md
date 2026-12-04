# Developer & Production Guide (`myai`)

This guide covers building the card decks from source, regenerating The Game Crafter (TGC) and Print & Play assets, working with the Gemini artwork pipeline, and authoring new volumes.

---

## Project Structure

```text
mind-your-ai/
├── assets/                                         # Shared series assets (in Git)
│   ├── fonts/                                      # Old Standard TT & IM Fell English SC (SIL OFL)
│   └── templates/                                  # Official TGC templates (tarot-card.png, tarot-tuck-box-40.png)
├── decks/
│   └── vol1-cognitive-agency/
│       ├── preview.jpg                             # Hero preview image displayed in README.md
│       ├── data/
│       │   ├── myai-cognitive-agency-v19.csv       # Concept cards, numbering, citations & print metadata (38 cards)
│       │   ├── special-cards.yaml                  # 2 double-sided special cards (Overview/Colophon + How to Use)
│       │   ├── tuck-box.yaml                       # 40-card Tarot tuck box copy (front, back, flaps, easter egg)
│       │   ├── tgc-shop.yaml                       # The Game Crafter storefront listing metadata & copy
│       │   └── artwork-prompts.csv                 # Long-format artwork prompt ledger (<card, version, ...>)
│       ├── artwork/                                # Curated final PNGs only (38 concept cards + emblem.png)
│       ├── render/                                 # Reproducible output of `mise run render-cards` (gitignored)
│       │   ├── tgc/                                # Single folder containing every file uploaded to TGC
│       │   │   ├── card-back.png                   # Shared Deep Oxblood deck back (900×1500 @ 300 dpi)
│       │   │   ├── tuck-box-40.png                 # 40-card Tarot Tuck Box print file (2325×2025 @ 300 dpi)
│       │   │   ├── cards/                          # All 40 cards (01–38 concept fronts + 39–40 special fronts/backs)
│       │   │   └── shop/                           # TGC marketplace graphics (backdrop, logo, shop ad, action shot)
│       │   ├── print-and-play/                     # Home-printable US Letter & A4 300 dpi PDFs (duplex & fronts-only)
│       │   └── previews/                           # Contact proof sheets, box QA overlay, showcase, logo preview, panels
│       └── local/                                  # Local-only working files (gitignored)
│           ├── raw-generations/                    # Raw generated Gemini PNGs & .batch_state.json
│           ├── papers/                             # Reference PDFs
│           └── archive/                            # Legacy CSV revisions & historical design explorations
├── src/
│   └── myai/
│       ├── __init__.py
│       ├── build_prompts.py                        # Prompt builder, deck path resolver & demographic/status sync
│       ├── generate_card_artwork.py                # Multi-deck `myai` CLI for batch & synchronous generation
│       └── render_cards.py                         # 300 dpi Tarot print, Tuck Box, Shop graphics & PnP PDF renderer
├── mise.toml                                       # Mise task runner configuration
├── pyproject.toml
├── LICENSE                                         # Dual-license summary (Apache-2.0 for code, CC BY-NC-SA 4.0 for decks)
├── LICENSE-CODE                                    # Apache License 2.0
└── LICENSE-CONTENT                                 # CC BY-NC-SA 4.0
```

---

## Prerequisites

- Python `>= 3.13`
- [`uv`](https://docs.astral.sh/uv/) (dependency & virtual environment management)
- [`mise`](https://mise.jdx.dev/) *(optional task runner — every task also works directly via `uv run myai ...`)*
- A `GEMINI_API_KEY` in `.env` *(only needed if generating new artwork via the Gemini API — **not** needed to render cards, tuck box, shop images, or Print & Play PDFs from existing artwork)*

---

## Rendering Print & Release Assets (No API Key Required)

Clone the repository and run:

```bash
uv sync
mise run render-cards -- --clean
# Or without mise:
# uv run myai render-cards --clean
```

This generates everything under `decks/vol1-cognitive-agency/render/`:

1. **`render/tgc/` — The Game Crafter Upload Bundle**
   - `card-back.png` — Deck default back (`900×1500 px`, 300 dpi, RGB).
   - `cards/` — All 40 cards (`01`–`38` concept fronts + `39-overview-front.png`, `39-colophon-back.png`, `40-how-to-use-solo-front.png`, `40-how-to-use-teams-back.png`). Upload `01`–`38` with the shared back; enable **Has Custom Back** for Cards 39 and 40.
   - `tuck-box-40.png` — Official 40-card Tarot Tuck Box print file (`2325×2025 px`, 300 dpi, RGB).
   - `shop/` — Storefront graphics (`shop-backdrop.jpg` 1600×600, `shop-logo.png` 350×150 transparent, `shop-ad.png` 216×150, `action-shot-spread.jpg` 1600×1200).
2. **`render/print-and-play/` — Home-Printable 300 dpi PDFs**
   - `mind-your-ai-vol1-cognitive-agency-pnp-letter-duplex.pdf` (20 pages, US Letter, Flip on Long Edge)
   - `mind-your-ai-vol1-cognitive-agency-pnp-letter-fronts-only.pdf` (11 pages, US Letter, single-sided including Colophon & Teams as standalone cards)
   - `mind-your-ai-vol1-cognitive-agency-pnp-a4-duplex.pdf` (20 pages, A4, Flip on Long Edge)
   - `mind-your-ai-vol1-cognitive-agency-pnp-a4-fronts-only.pdf` (11 pages, A4, single-sided including Colophon & Teams as standalone cards)
3. **`render/previews/` — QA & Visual Checks**
   - Contact proof sheets (`proof-sheet-1..3.png`), tuck box template overlay (`tuck-box-qa-overlay.png`), `tuck-box-showcase.png`, `shop-backdrop-with-logo-preview.png`, and individual `box-panels/`.

### Useful `render-cards` Flags

```bash
uv run myai render-cards --guides          # Overlay red trim & blue safe-zone guides for QA
uv run myai render-cards --only-cards 01 02
uv run myai render-cards --no-pnp          # Skip Print & Play PDF export
uv run myai render-cards --no-box          # Skip Tuck Box render
uv run myai render-cards --no-shop         # Skip TGC shop graphics
uv run myai render-cards --no-proofs       # Skip contact proof sheets
```

---

## Cutting a GitHub Release (Print & Play)

1. Run a clean render:
   ```bash
   uv run myai render-cards --clean
   ```
2. Verify `0` layout/asset warnings and inspect `render/previews/`.
3. Tag the release (e.g. `vol1-v1.0`) and attach the 4 PDFs from `decks/vol1-cognitive-agency/render/print-and-play/` directly to the GitHub Release.

---

## Artwork Generation Pipeline (Optional — Requires `GEMINI_API_KEY`)

1. Put `GEMINI_API_KEY=...` in `.env` and run `mise trust` once.
2. **Inspect available decks**:
   ```bash
   mise run decks
   ```
3. **Sync `artwork-prompts.csv`** after adding or editing rows (auto-fills `version`, `protagonist`, demographic columns, `generated` status from `local/raw-generations/`, and full `prompt`):
   ```bash
   mise run build-prompts
   ```
   Or append a new scene variant from the CLI:
   ```bash
   mise run add-prompt -- --card deskilling --scene "The woman stares at a dusty loom while the robot weaves a rug."
   ```
4. **Preview missing artwork** (dry-run):
   ```bash
   mise run submit:dry-run
   ```
5. **Test a single image** (`2K`, `3:2`):
   ```bash
   mise run test:batch && mise run monitor   # Batch API
   mise run test:sync                        # Synchronous (~10s)
   ```
6. **Submit remaining artwork via Batch API (`2K`)**:
   ```bash
   mise run submit        # Default: gemini-3.1-flash-image-preview
   mise run submit:pro    # Gemini 3 Pro Image (gemini-3-pro-image-preview)
   ```
7. **Check status or monitor live** (downloads PNGs to `decks/<deck>/local/raw-generations/`):
   ```bash
   mise run status
   mise run monitor
   ```
8. **Copy curated candidate or selected artwork into `decks/<deck>/artwork/`** (`--clean` preserves `emblem.png`):
   ```bash
   mise run copy-candidates -- --selected-only --clean
   ```

Pass additional CLI flags after `--`, for example:
```bash
mise run submit:pro -- --deck vol1-cognitive-agency --only-cards appropriate-reliance cognitive-surrender --variants 1
```

---

## Print Spec & Series Design System

- **Card size & count:** **Tarot** on The Game Crafter — `2.75″ × 4.75″` finished (`900 × 1500 px` at 300 dpi including `1/8″` bleed; 10 cards per sheet). **40 cards total** (38 concept cards + 2 double-sided special cards = exact 4 sheets, fits the **40-card Tarot Tuck Box**).
- **Typography:** `Old Standard TT` (Regular & Italic) for terms, subtitles, definitions, and citations; `IM Fell English SC` for category nameplates, card numbers (`01`–`38`), and series display text.
- **Style rules:** Oxford commas, curly typographic apostrophes (`’`), and spaced em-dashes (` — `) throughout our copy. Concept cards live in `data/myai-*.csv`, double-sided guide cards in `data/special-cards.yaml`, tuck box copy in `data/tuck-box.yaml`, and TGC listing copy in `data/tgc-shop.yaml`. Printed cards omit volume numbers so each deck stands cleanly on its own.

### Series Volume Palette (Card Backs & Special Cards)

All decks share the same subtle graph-paper grid, warm cream ink (`#efe5ce`), double-rule border grammar, and vintage emblem layout, differentiated by signature bookcloth color:

| Volume | Theme | Back / Cover Color | Hex | Status |
|---|---|---|---|---|
| **Vol. 1** | Cognitive Agency | Deep Oxblood | `#5e1e17` | Active |
| *Future* | *TBD* | Prussian Navy | `#1d3247` | Reserved |
| *Future* | *TBD* | Forest Green | `#1f4030` | Reserved |
| *Future* | *TBD* | Deep Slate / Teal | `#14424a` | Reserved |
| *Future* | *TBD* | Deep Plum | `#4a2848` | Reserved |
| *Future* | *TBD* | Night Espresso (collector edition) | `#1d1712` | Reserved |

### Adding Future Decks

Create a new directory under `decks/` (for example, `decks/vol2-<theme>/{data,artwork}`) and target it with `--deck vol2-<theme>` or `MYAI_DECK=vol2-<theme>`:

```bash
mise run decks
MYAI_DECK=vol2-<theme> mise run render-cards
```
