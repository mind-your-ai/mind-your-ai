"""Print-ready 300 DPI Tarot card renderer for Mind Your AI decks.

Renders The Game Crafter Tarot cards (2.75" x 4.75" finished; 3.00" x 5.00" with
1/8" bleed = 900 x 1500 px @ 300 dpi) into `decks/<deck>/render/`:
  - `tgc/`: Single folder containing every asset uploaded to The Game Crafter
    (`cards/`, `card-back.png`, `tuck-box-40.png`, `shop/`)
  - `print-and-play/`: Home-printable US Letter 300 dpi PDFs (duplex & fronts-only)
  - `previews/`: Visual QA contact proof sheets, tuck box overlay, showcase, & panels
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from myai.citations import (
    BibEntry,
    load_bibtex,
    normalize_doi,
    resolve_card_citation,
    resolve_full_citation,
    validate_deck_citations,
)

console = Console()

# TGC Tarot specs @ 300 DPI (with 1/8" bleed)
TAROT_W = 900
TAROT_H = 1500
TRIM_PX = 38  # 0.125" bleed
SAFE_PX = 75  # 0.250" safe margin
DPI = (300, 300)

# Concept card front palette (cream graph paper + ink + brass)
PAPER = (237, 228, 207)  # #ede4cf
PAPER_GRID_MINOR = (225, 215, 193)
PAPER_GRID_MAJOR = (212, 201, 177)
INK = (26, 21, 16)  # #1a1510
MUTED = (94, 84, 68)  # #5e5444
BRASS = (140, 108, 49)  # #8c6c31
BRASS_LIGHT = (176, 144, 82)
WHITE = (255, 255, 255)

# Default Deep Oxblood + Cream theme (overridden per deck by `special-cards.yaml`)
OXBLOOD = (94, 30, 23)  # #5e1e17
OXBLOOD_GRID_MINOR = (114, 42, 34)
OXBLOOD_GRID_MAJOR = (128, 52, 42)
CREAM = (239, 229, 206)  # #efe5ce
CREAM_SOFT = (212, 196, 168)  # #d4c4a8
GOLD = (222, 186, 118)  # #deba76


def _clamp_rgb(r: int, g: int, b: int) -> tuple[int, int, int]:
    return (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))


@dataclass(frozen=True)
class DeckTheme:
    """Per-volume bookcloth theme for backs, special cards, tuck box, and shop art."""

    bg: tuple[int, int, int] = OXBLOOD
    grid_minor: tuple[int, int, int] = OXBLOOD_GRID_MINOR
    grid_major: tuple[int, int, int] = OXBLOOD_GRID_MAJOR
    ink: tuple[int, int, int] = CREAM
    ink_muted: tuple[int, int, int] = CREAM_SOFT
    accent: tuple[int, int, int] = GOLD

    @classmethod
    def from_deck_meta(cls, deck_meta: dict[str, str]) -> DeckTheme:
        bg_hex = deck_meta.get("background_hex", "").strip()
        bg = _hex_to_rgb(bg_hex) if bg_hex else OXBLOOD
        if bg == OXBLOOD:
            grid_minor, grid_major = OXBLOOD_GRID_MINOR, OXBLOOD_GRID_MAJOR
        else:
            # Derive subtle graph-paper grid lines harmoniously from any volume's bookcloth color
            grid_minor = _clamp_rgb(bg[0] + 18, bg[1] + 14, bg[2] + 14)
            grid_major = _clamp_rgb(bg[0] + 32, bg[1] + 24, bg[2] + 24)
        ink = _hex_to_rgb(deck_meta["ink_hex"]) if deck_meta.get("ink_hex") else CREAM
        ink_muted = _hex_to_rgb(deck_meta["ink_muted_hex"]) if deck_meta.get("ink_muted_hex") else CREAM_SOFT
        accent = _hex_to_rgb(deck_meta["accent_hex"]) if deck_meta.get("accent_hex") else GOLD
        return cls(
            bg=bg, grid_minor=grid_minor, grid_major=grid_major, ink=ink, ink_muted=ink_muted, accent=accent
        )


DEFAULT_THEME = DeckTheme()

# Exact TGC Tarot Tuck Box (40 cards) template dimensions @ 300 DPI (`tarot tuck box 40.png`):
# Full sheet with bleed: 2325 x 2025 px
# Front/Back: 834 x 1432 px; Spines: 180 x 1432 px; Top/Bottom flaps: 834 x 180 px; Tuck tongue: 834 x 150 px
BOX_CANVAS_W = 2325
BOX_CANVAS_H = 2025
BOX_FW = 834
BOX_FH = 1432
BOX_SW = 180
BOX_TH = 180
BOX_TONGUE_H = 150
# Exact panel origin coordinates on TGC's 2325 x 2025 template:
TGC_X_SPINE_L = 74
TGC_X_FRONT = 253
TGC_X_SPINE_R = 1087
TGC_X_BACK = 1267
TGC_Y_TONGUE = 43
TGC_Y_TOP = 193
TGC_Y_MAIN = 373
TGC_Y_BOTTOM = 1805


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    hx = hx.strip().lstrip("#")
    return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))


def _make_grid_bg(
    w: int,
    h: int,
    bg: tuple[int, int, int],
    minor: tuple[int, int, int],
    major: tuple[int, int, int],
    step: int = 25,
) -> Image.Image:
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    cx, cy = w // 2, h // 2
    for i in range(-w // step - 2, w // step + 3):
        x = cx + i * step
        if 0 <= x < w:
            draw.line([(x, 0), (x, h)], fill=major if i % 4 == 0 else minor, width=1)
    for j in range(-h // step - 2, h // step + 3):
        y = cy + j * step
        if 0 <= y < h:
            draw.line([(0, y), (w, y)], fill=major if j % 4 == 0 else minor, width=1)
    return img


def _draw_guides(img: Image.Image) -> None:
    """Optionally draw TGC trim (red) and safe-zone (blue) guide rectangles."""
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        [TRIM_PX, TRIM_PX, TAROT_W - TRIM_PX, TAROT_H - TRIM_PX],
        radius=36,
        outline=(220, 40, 40),
        width=2,
    )
    draw.rounded_rectangle(
        [SAFE_PX, SAFE_PX, TAROT_W - SAFE_PX, TAROT_H - SAFE_PX],
        radius=18,
        outline=(40, 140, 220),
        width=2,
    )


def _wrap_plain(text: str, font: ImageFont.FreeTypeFont, max_w: float) -> list[str]:
    if not text.strip():
        return []
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip()
        if font.getlength(test) <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _parse_italic_markdown(text: str) -> list[tuple[str, bool]]:
    runs: list[tuple[str, bool]] = []
    pos = 0
    for m in re.finditer(r"\*([^*]+)\*", text):
        if m.start() > pos:
            runs.append((text[pos : m.start()], False))
        runs.append((m.group(1), True))
        pos = m.end()
    if pos < len(text):
        runs.append((text[pos:], False))
    return runs


def _wrap_rich_runs(
    runs: list[tuple[str, bool]],
    font_reg: ImageFont.FreeTypeFont,
    font_it: ImageFont.FreeTypeFont,
    max_w: float,
) -> list[list[list[tuple[str, bool]]]]:
    clusters: list[list[tuple[str, bool]]] = []
    cur_cluster: list[tuple[str, bool]] = []
    for text, is_it in runs:
        for p in re.split(r"(\s+)", text):
            if not p:
                continue
            if p.isspace():
                if cur_cluster:
                    clusters.append(cur_cluster)
                    cur_cluster = []
            else:
                cur_cluster.append((p, is_it))
    if cur_cluster:
        clusters.append(cur_cluster)

    def cluster_w(cl: list[tuple[str, bool]]) -> float:
        return sum((font_it if it else font_reg).getlength(txt) for txt, it in cl)

    lines: list[list[list[tuple[str, bool]]]] = []
    cur: list[list[tuple[str, bool]]] = []
    cur_w = 0.0
    space_w = font_reg.getlength(" ")
    for cl in clusters:
        cw = cluster_w(cl)
        add_w = (space_w + cw) if cur else cw
        if cur and cur_w + add_w > max_w:
            lines.append(cur)
            cur = [cl]
            cur_w = cw
        else:
            cur.append(cl)
            cur_w += add_w
    if cur:
        lines.append(cur)
    return lines


def _draw_rich_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[list[list[tuple[str, bool]]]],
    x: float,
    y: float,
    line_h: float,
    font_reg: ImageFont.FreeTypeFont,
    font_it: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    center_x: float | None = None,
) -> float:
    space_w = font_reg.getlength(" ")
    for line in lines:
        if center_x is not None:
            line_w = sum(
                (font_it if is_it else font_reg).getlength(txt) for cl in line for txt, is_it in cl
            ) + space_w * max(0, len(line) - 1)
            cx = center_x - line_w / 2
        else:
            cx = x
        for idx, cl in enumerate(line):
            for txt, is_it in cl:
                f = font_it if is_it else font_reg
                draw.text((cx, y), txt, font=f, fill=fill)
                cx += f.getlength(txt)
            if idx < len(line) - 1:
                cx += space_w
        y += line_h
    return y


def _draw_spaced_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: float,
    y: float,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    tracking: float = 3.0,
) -> None:
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        x += font.getlength(ch) + tracking


def _draw_spaced_centered(
    draw: ImageDraw.ImageDraw,
    text: str,
    cx: float,
    y: float,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    tracking: float = 5.0,
) -> None:
    widths = [font.getlength(ch) for ch in text]
    total = sum(widths) + tracking * max(0, len(text) - 1)
    x = cx - total / 2
    for ch, w in zip(text, widths, strict=True):
        draw.text((x, y), ch, font=font, fill=fill)
        x += w + tracking


def _draw_diamond(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float = 6, fill=CREAM) -> None:
    draw.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=fill)


def _draw_star(
    draw: ImageDraw.ImageDraw, px: float, py: float, r: float = 9, ri: float = 2.8, fill=CREAM
) -> None:
    pts = [
        (px, py - r),
        (px + ri, py - ri),
        (px + r, py),
        (px + ri, py + ri),
        (px, py + r),
        (px - ri, py + ri),
        (px - r, py),
        (px - ri, py - ri),
    ]
    draw.polygon(pts, fill=fill)


def find_latest_cards_csv(data_dir: Path) -> Path:
    """Locate the highest-version `myai-*.csv` card definition file in `data_dir`."""
    candidates = list(data_dir.glob("myai-*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No myai-*.csv card definitions found in {data_dir}")

    def version_key(p: Path) -> tuple[int, str]:
        m = re.search(r"-v(\d+)$", p.stem)
        return (int(m.group(1)) if m else -1, p.name)

    return max(candidates, key=version_key)


def find_fonts_dir(deck_root: Path) -> Path:
    """Locate bundled TTF fonts in repo-level `assets/fonts/` or deck-local `assets/fonts/`."""
    repo_root = deck_root.resolve().parent.parent
    candidates = [
        deck_root / "assets" / "fonts",
        repo_root / "assets" / "fonts",
        Path("assets") / "fonts",
    ]
    for rel in candidates:
        if (rel / "OldStandardTT-Regular.ttf").exists():
            return rel
    raise FileNotFoundError(
        f"Bundled OldStandardTT/IMFellEnglishSC fonts not found (checked assets/fonts/ and {deck_root})"
    )


def find_emblem_path(deck_root: Path) -> Path | None:
    """Locate deck back/box emblem (`decks/<deck>/artwork/emblem.png`)."""
    p = deck_root / "artwork" / "emblem.png"
    return p if p.exists() else None


def find_box_template_path(deck_root: Path) -> Path | None:
    """Locate official TGC 40-card Tarot Tuck Box template for QA overlay."""
    repo_root = deck_root.resolve().parent.parent
    candidates = [
        repo_root / "assets" / "templates" / "tarot-tuck-box-40.png",
        Path("assets") / "templates" / "tarot-tuck-box-40.png",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def parse_special_cards_yaml(path: Path) -> tuple[dict, dict]:
    """Dependency-free parser for `special-cards.yaml` returning `(deck_meta, cards_by_id)`."""
    deck_meta: dict[str, str] = {}
    cards: dict[str, dict] = {}
    in_deck = False
    cur_card: dict | None = None
    cur_side: dict | None = None
    in_sections = False
    cur_sec: dict | None = None
    reading_folded_body = False

    def unquote(s: str) -> str:
        s = s.strip()
        # Strip trailing inline comment outside quotes
        if s and s[0] in ('"', "'"):
            q = s[0]
            end = s.find(q, 1)
            if end != -1:
                return s[1:end]
        if "  #" in s:
            s = s.split("  #", 1)[0].strip()
        return s

    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()

        if reading_folded_body and cur_sec is not None:
            if indent >= 12:
                cur_sec["body"] = (cur_sec["body"] + " " + line).strip()
                continue
            reading_folded_body = False

        if indent == 0 and line == "deck:":
            in_deck = True
            cur_card = None
        elif indent == 0 and line == "cards:":
            in_deck = False
        elif in_deck and indent in (2, 4) and ":" in line:
            k, v = line.split(":", 1)
            if v.strip():
                deck_meta[k.strip()] = unquote(v)
        elif not in_deck and indent == 2 and line.startswith("- id:"):
            cid = unquote(line.split(":", 1)[1])
            cur_card = {"id": cid}
            cards[cid] = cur_card
            cur_side = None
            in_sections = False
        elif cur_card is not None and indent == 4 and line in ("front:", "back:"):
            side_name = line[:-1]
            cur_side = {"sections": []}
            cur_card[side_name] = cur_side
            in_sections = False
        elif cur_side is not None and indent == 6:
            if line == "sections:":
                in_sections = True
            else:
                in_sections = False
                k, v = line.split(":", 1)
                cur_side[k.strip()] = unquote(v)
        elif in_sections and cur_side is not None and indent == 8 and line.startswith("- heading:"):
            cur_sec = {"heading": unquote(line.split(":", 1)[1]), "body": ""}
            cur_side["sections"].append(cur_sec)
        elif in_sections and cur_sec is not None and indent == 10 and line.startswith("body:"):
            rest = line.split(":", 1)[1].strip()
            if rest == ">":
                reading_folded_body = True
            else:
                cur_sec["body"] = unquote(rest)
    return deck_meta, cards


def parse_tuck_box_yaml(path: Path) -> dict[str, dict]:
    """Dependency-free parser for `tuck-box.yaml` returning section dicts (`front`, `back`, `tuck_tongue`, `bottom`)."""
    sections: dict[str, dict] = {}
    cur_sec: dict | None = None
    cur_list: list[str] | None = None
    cur_scalar_key: str | None = None
    folded_mode: str | None = None  # "scalar" or "list"
    folded_indent: int = 0

    def unquote(s: str) -> str:
        s = s.strip()
        if len(s) >= 2 and s[0] in ('"', "'") and s[-1] == s[0]:
            return s[1:-1]
        if "  #" in s:
            s = s.split("  #", 1)[0].strip()
        return s

    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()

        if folded_mode is not None:
            if indent >= folded_indent:
                if folded_mode == "list" and cur_list is not None:
                    cur_list[-1] = (cur_list[-1] + " " + line).strip()
                elif folded_mode == "scalar" and cur_sec is not None and cur_scalar_key is not None:
                    cur_sec[cur_scalar_key] = (cur_sec[cur_scalar_key] + " " + line).strip()
                continue
            folded_mode = None

        if indent == 0 and line.endswith(":"):
            sec_name = line[:-1].strip()
            cur_sec = {}
            sections[sec_name] = cur_sec
            cur_list = None
            cur_scalar_key = None
        elif cur_sec is not None and indent == 2 and ":" in line and not line.startswith("-"):
            k, v = line.split(":", 1)
            key = k.strip()
            val = v.strip()
            cur_list = None
            cur_scalar_key = None
            if val == "":
                cur_list = []
                cur_sec[key] = cur_list
            elif val == ">":
                cur_sec[key] = ""
                cur_scalar_key = key
                folded_mode = "scalar"
                folded_indent = 4
            else:
                cur_sec[key] = unquote(val)
        elif cur_list is not None and indent == 4 and line.startswith("-"):
            rest = line[1:].strip()
            if rest == ">":
                cur_list.append("")
                folded_mode = "list"
                folded_indent = 6
            else:
                cur_list.append(unquote(rest))
                folded_mode = "list"
                folded_indent = 6
    return sections


@dataclass
class CardCheckIssue:
    card_label: str
    message: str


def _resolve_art_path(artwork_dir: Path, row: dict[str, str]) -> Path | None:
    art_file = (row.get("art_file") or "").strip()
    if art_file:
        p = artwork_dir / art_file
        if p.exists():
            return p
    slug = (row.get("name") or "").strip()
    if slug:
        matches = sorted(artwork_dir.glob(f"{slug}-v*.png"))
        if len(matches) == 1:
            return matches[0]
        p = artwork_dir / f"{slug}.png"
        if p.exists():
            return p
    return None


def render_concept_card(
    row: dict[str, str],
    artwork_dir: Path,
    fonts_dir: Path,
    guides: bool = False,
    citation_text: str | None = None,
) -> tuple[Image.Image, list[CardCheckIssue]]:
    """Render a single 900x1500 Tarot concept card front and return `(image, issues)`."""
    issues: list[CardCheckIssue] = []
    label = f"#{row['card_number']} {row['term']}"

    img = _make_grid_bg(TAROT_W, TAROT_H, PAPER, PAPER_GRID_MINOR, PAPER_GRID_MAJOR)
    draw = ImageDraw.Draw(img)

    f_np = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 32)
    f_num = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 32)
    f_term = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 80)
    f_sub = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 38)
    f_def = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Regular.ttf"), 46)
    f_cit = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Regular.ttf"), 29)
    f_cit_it = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 29)

    x0 = 84
    max_w = TAROT_W - 2 * x0  # 732 px

    # Category nameplate pill (top-left)
    cat_col = _hex_to_rgb(row["category_color"])
    np_text = f"• {row['category']} •"
    np_w = f_np.getlength(np_text) + 46
    draw.rounded_rectangle([x0, 88, x0 + np_w, 142], radius=8, fill=PAPER, outline=cat_col, width=3)
    draw.text((x0 + 23, 97), np_text, font=f_np, fill=cat_col)

    # Card number (top-right, 01..38)
    num_text = str(row["card_number"]).strip()
    nw = f_num.getlength(num_text)
    draw.text((TAROT_W - x0 - nw, 97), num_text, font=f_num, fill=MUTED)

    # Term (flows DOWN from a fixed offset below the category pill)
    t_lines = _wrap_plain(row["term"], f_term, max_w)
    if len(t_lines) > 2:
        issues.append(CardCheckIssue(label, f"Term wrapped to {len(t_lines)} lines (max 2)"))
    term_top = 170
    term_line_h = 82
    for i, ln in enumerate(t_lines):
        draw.text((x0, term_top + i * term_line_h), ln, font=f_term, fill=INK)
    header_bottom = term_top + len(t_lines) * term_line_h

    # Subtitle (flows directly beneath term when present)
    subtitle = (row.get("subtitle") or "").strip()
    if subtitle:
        s_lines = _wrap_plain(subtitle, f_sub, max_w)
        if len(s_lines) > 1:
            issues.append(CardCheckIssue(label, f"Subtitle wrapped to {len(s_lines)} lines (max 1)"))
        draw.text((x0, header_bottom + 4), subtitle, font=f_sub, fill=MUTED)
        header_bottom += 50

    # Double brass frame + 3:2 white artwork panel (flows cleanly beneath title/subtitle)
    frame_h = 520
    fx0 = x0
    fx1 = TAROT_W - x0
    fy0 = header_bottom + 28
    fy1 = fy0 + frame_h
    draw.rounded_rectangle([fx0, fy0, fx1, fy1], radius=8, fill=WHITE, outline=BRASS, width=5)
    draw.rounded_rectangle([fx0 + 7, fy0 + 7, fx1 - 7, fy1 - 7], radius=4, outline=BRASS_LIGHT, width=2)

    art_path = _resolve_art_path(artwork_dir, row)
    if art_path is not None:
        art = Image.open(art_path).convert("RGB")
        inner_w, inner_h = (fx1 - fx0) - 34, (fy1 - fy0) - 34
        art.thumbnail((inner_w, inner_h), Image.Resampling.LANCZOS)
        ax = (fx0 + fx1 - art.width) // 2
        ay = (fy0 + fy1 - art.height) // 2
        img.paste(art, (ax, ay))
    else:
        issues.append(
            CardCheckIssue(label, f"Missing artwork file '{row.get('art_file', '')}' in {artwork_dir}")
        )

    # Four corner brass screws on top
    for sx, sy in [(fx0 + 18, fy0 + 18), (fx1 - 18, fy0 + 18), (fx0 + 18, fy1 - 18), (fx1 - 18, fy1 - 18)]:
        draw.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], fill=BRASS, outline=INK, width=1)

    # Definition (flows cleanly beneath artwork frame)
    d_lines = _wrap_plain(row["definition"], f_def, max_w)
    if len(d_lines) > 4:
        issues.append(CardCheckIssue(label, f"Definition wrapped to {len(d_lines)} lines (max 4)"))
    def_top = fy1 + 32
    def_line_h = 58
    for i, ln in enumerate(d_lines):
        draw.text((x0, def_top + i * def_line_h), ln, font=f_def, fill=INK)
    def_bottom = def_top + len(d_lines) * def_line_h

    # Citation (bottom-anchored at fixed margin y=1404, flowing UPWARD; hairline sits 22 px above)
    # If an unusually long paper title pushes the citation past 5 lines at 29 pt, gently step down to 26 pt
    # so venue names stay full and definition spacing stays generous.
    cit_str = citation_text if citation_text is not None else row["citation"]
    cit_runs = _parse_italic_markdown(cit_str)
    cit_line_h = 37
    c_lines = _wrap_rich_runs(cit_runs, f_cit, f_cit_it, max_w)
    if len(c_lines) > 5:
        f_cit = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Regular.ttf"), 26)
        f_cit_it = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 26)
        cit_line_h = 34
        c_lines = _wrap_rich_runs(cit_runs, f_cit, f_cit_it, max_w)
    if len(c_lines) > 5:
        issues.append(CardCheckIssue(label, f"Citation wrapped to {len(c_lines)} lines (max 5)"))
    cit_bottom = 1404  # Matches 96-98 px bottom margin of special cards (safely inside 1425 safe zone)
    cit_top = cit_bottom - len(c_lines) * cit_line_h
    hairline_y = cit_top - 22

    if def_bottom + 24 > hairline_y:
        issues.append(
            CardCheckIssue(label, f"Definition (y={def_bottom}) crowds citation hairline (y={hairline_y})")
        )

    draw.line([(x0, hairline_y), (TAROT_W - x0, hairline_y)], fill=INK, width=1)
    _draw_rich_lines(draw, c_lines, x0, cit_top, cit_line_h, f_cit, f_cit_it, INK)

    if guides:
        _draw_guides(img)
    return img, issues


def _format_revision(text: str, revision: str) -> str:
    """Substitute `{revision}` tokens cleanly, collapsing separator bullets if revision is empty."""
    if "{revision}" not in text:
        return text
    if revision:
        return text.replace("{revision}", revision)
    cleaned = re.sub(r"\s*•\s*\{revision\}\s*•\s*", "  •  ", text)
    cleaned = re.sub(r"\s*•\s*\{revision\}", "", cleaned)
    cleaned = re.sub(r"\{revision\}\s*•\s*", "", cleaned)
    return cleaned.replace("{revision}", "").strip()


def render_special_side(
    side_data: dict,
    fonts_dir: Path,
    body_size: int = 34,
    line_h: int = 46,
    sec_gap: int = 36,
    title_size: int = 84,
    footer_size: int = 24,
    guides: bool = False,
    theme: DeckTheme = DEFAULT_THEME,
    revision: str = "",
) -> tuple[Image.Image, list[CardCheckIssue]]:
    """Render one face of a special themed Tarot card."""
    issues: list[CardCheckIssue] = []
    label = f"Special:{side_data.get('layout', side_data.get('title', 'card'))}"

    img = _make_grid_bg(TAROT_W, TAROT_H, theme.bg, theme.grid_minor, theme.grid_major)
    draw = ImageDraw.Draw(img)

    f_pill = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 28)
    f_title = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), title_size)
    f_sub = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 34)
    f_head = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 28)
    f_body = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Regular.ttf"), body_size)
    f_body_it = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), body_size)
    f_foot = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Regular.ttf"), footer_size)
    f_foot_it = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), footer_size)

    x0 = 92
    max_w = TAROT_W - 2 * x0

    # Header
    pill_text = f"• {side_data['kicker'].upper()} •"
    pw = sum(f_pill.getlength(c) + 2 for c in pill_text) + 34
    draw.rounded_rectangle([x0, 98, x0 + pw, 150], radius=8, outline=theme.accent, width=2, fill=theme.bg)
    _draw_spaced_text(draw, pill_text, x0 + 18, 106, f_pill, theme.accent, tracking=2)

    draw.text((x0, 186), side_data["title"], font=f_title, fill=theme.ink)
    draw.text((x0, 186 + title_size + 14), side_data["subtitle"], font=f_sub, fill=theme.accent)
    rule_y = 186 + title_size + 78
    draw.line([(x0, rule_y), (x0 + 145, rule_y)], fill=theme.accent, width=3)

    y = float(rule_y + 44)
    for sec in side_data.get("sections", []):
        _draw_spaced_text(draw, sec["heading"].upper(), x0, y, f_head, theme.accent, tracking=2)
        y += 42
        lines = _wrap_rich_runs(_parse_italic_markdown(sec["body"]), f_body, f_body_it, max_w)
        y = _draw_rich_lines(draw, lines, x0, y, line_h, f_body, f_body_it, theme.ink)
        y += sec_gap

    # Symmetric bottom footer (matches 98 px top margin)
    footer_rule_y = 1358
    if y - sec_gap > footer_rule_y - 24:
        issues.append(
            CardCheckIssue(
                label, f"Body content reached y={y - sec_gap:.0f} (footer rule at {footer_rule_y})"
            )
        )

    draw.line([(x0, footer_rule_y), (TAROT_W - x0, footer_rule_y)], fill=theme.grid_major, width=2)
    footer_text = _format_revision(side_data.get("footer", ""), revision)
    flines = _wrap_rich_runs(_parse_italic_markdown(footer_text), f_foot, f_foot_it, max_w)
    if len(flines) > 1:
        issues.append(CardCheckIssue(label, f"Footer wrapped to {len(flines)} lines"))
    _draw_rich_lines(draw, flines, x0, 1378, 34, f_foot, f_foot_it, theme.ink_muted)

    if guides:
        _draw_guides(img)
    return img, issues


def render_shared_back(
    emblem_path: Path,
    fonts_dir: Path,
    title: str,
    subtitle: str = "",
    series: str = "Mind Your AI",
    guides: bool = False,
    theme: DeckTheme = DEFAULT_THEME,
) -> Image.Image:
    """Render the shared 900x1500 themed Tarot card back."""
    img = _make_grid_bg(TAROT_W, TAROT_H, theme.bg, theme.grid_minor, theme.grid_major).convert("RGBA")
    draw = ImageDraw.Draw(img)

    # Outer double frame + corner stars
    pad, gap = 86, 14
    x0, y0, x1, y1 = pad, pad, TAROT_W - pad, TAROT_H - pad
    draw.rounded_rectangle([x0, y0, x1, y1], radius=16, outline=theme.ink, width=3)
    draw.rounded_rectangle(
        [x0 + gap, y0 + gap, x1 - gap, y1 - gap], radius=10, outline=theme.ink_muted, width=1
    )
    offs = gap + 24
    for px, py in [
        (x0 + offs, y0 + offs),
        (x1 - offs, y0 + offs),
        (x0 + offs, y1 - offs),
        (x1 - offs, y1 - offs),
    ]:
        _draw_star(draw, px, py, r=9, ri=2.8, fill=theme.ink)

    f_sc_lg = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 58)
    f_it_lg = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 54)
    f_it_sub = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 34)

    cx = TAROT_W // 2

    # Header (series visual y=190..233; circle top=408 -> exact midpoint=320)
    _draw_spaced_centered(draw, series.upper(), cx, 178, f_sc_lg, theme.ink, tracking=7)
    draw.line([(cx - 190, 320), (cx - 20, 320)], fill=theme.ink_muted, width=1)
    _draw_diamond(draw, cx, 320, r=6, fill=theme.ink)
    draw.line([(cx + 20, 320), (cx + 190, 320)], fill=theme.ink_muted, width=1)

    # Center medallion with deck emblem
    cy, r = 716, 308
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=theme.bg, outline=theme.ink, width=3)
    draw.ellipse([cx - r + 12, cy - r + 12, cx + r - 12, cy + r - 12], outline=theme.ink_muted, width=1)

    art = _extract_ink(emblem_path, target_size=535, color=theme.ink)
    layer = Image.new("RGBA", (TAROT_W, TAROT_H), (0, 0, 0, 0))
    layer.alpha_composite(art, (cx - art.width // 2, cy - art.height // 2))
    mask = Image.new("L", (TAROT_W, TAROT_H), 0)
    rm = r - 20
    ImageDraw.Draw(mask).ellipse([cx - rm, cy - rm, cx + rm, cy + rm], fill=255)
    clipped = Image.new("RGBA", (TAROT_W, TAROT_H), (0, 0, 0, 0))
    clipped.paste(layer, (0, 0), mask)
    img = Image.alpha_composite(img, clipped)
    draw = ImageDraw.Draw(img)

    # Footer: deck title + optional subtitle (circle bot=1024; title top=1185 -> exact midpoint=1104)
    draw.line([(cx - 190, 1104), (cx - 20, 1104)], fill=theme.ink_muted, width=1)
    _draw_diamond(draw, cx, 1104, r=6, fill=theme.ink)
    draw.line([(cx + 20, 1104), (cx + 190, 1104)], fill=theme.ink_muted, width=1)

    draw.text((cx - f_it_lg.getlength(title) / 2, 1184), title, font=f_it_lg, fill=theme.ink)
    if subtitle:
        draw.text(
            (cx - f_it_sub.getlength(subtitle) / 2, 1258), subtitle, font=f_it_sub, fill=theme.ink_muted
        )

    out = img.convert("RGB")
    if guides:
        _draw_guides(out)
    return out


def _extract_ink(src: Path, target_size: int, color: tuple[int, int, int] = CREAM) -> Image.Image:
    """Convert monochrome black-on-white emblem into transparent alpha image tinted with `color`."""
    em = Image.open(src).convert("L")
    inv = ImageOps.invert(em)
    bbox = inv.point(lambda p: 255 if p > 22 else 0).getbbox()
    if bbox:
        em = em.crop(bbox)
    em.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)
    lo, hi = 45, 232
    alpha = em.point(lambda p: 0 if p >= hi else (255 if p <= lo else int(255 * (hi - p) / (hi - lo))))
    rgba = Image.new("RGBA", em.size, (*color, 0))
    rgba.putalpha(alpha)
    return rgba


def _draw_double_box_frame(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    pad: int = 48,
    inner_gap: int = 12,
    stars: bool = True,
    theme: DeckTheme = DEFAULT_THEME,
) -> None:
    x0, y0, x1, y1 = pad, pad, w - pad, h - pad
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, outline=theme.ink, width=3)
    draw.rounded_rectangle(
        [x0 + inner_gap, y0 + inner_gap, x1 - inner_gap, y1 - inner_gap],
        radius=8,
        outline=theme.ink_muted,
        width=1,
    )
    if stars:
        offs = inner_gap + 22
        for px, py in [
            (x0 + offs, y0 + offs),
            (x1 - offs, y0 + offs),
            (x0 + offs, y1 - offs),
            (x1 - offs, y1 - offs),
        ]:
            _draw_star(draw, px, py, r=8, ri=2.5, fill=theme.accent)


def render_tuck_box(
    tgc_print_path: Path,
    previews_dir: Path,
    emblem_path: Path,
    fonts_dir: Path,
    sample_card_path: Path | None = None,
    template_path: Path | None = None,
    series: str = "Mind Your AI",
    title: str = "",
    subtitle: str = "",
    concept_count: int = 38,
    box_copy: dict[str, dict] | None = None,
    theme: DeckTheme = DEFAULT_THEME,
    revision: str = "",
) -> list[Path]:
    """Render TGC 40-card Tarot Tuck Box print file (2325x2025 @ 300 dpi) plus QA overlay, panels, and showcase."""
    tgc_print_path.parent.mkdir(parents=True, exist_ok=True)
    panels_dir = previews_dir / "box-panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    copy = box_copy or {}
    front_copy = copy.get("front", {})
    back_copy = copy.get("back", {})
    tongue_copy = copy.get("tuck_tongue", {})
    bottom_copy = copy.get("bottom", {})

    # 1. Front Cover (834 x 1432 px; TGC blue safe zone is 40 px inset on all sides)
    # Use transparent background so panels composite seamlessly over the continuous canvas grid
    front_rgba = Image.new("RGBA", (BOX_FW, BOX_FH), (0, 0, 0, 0))
    draw = ImageDraw.Draw(front_rgba)
    _draw_double_box_frame(draw, BOX_FW, BOX_FH, pad=50, inner_gap=12, stars=True, theme=theme)

    f_sc_lg = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 60)
    f_sc_xs = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 23)
    f_it_lg = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 70)
    f_it_sub = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 35)
    cx = BOX_FW // 2

    _draw_spaced_centered(draw, series.upper(), cx, 140, f_sc_lg, theme.ink, tracking=6)
    draw.line([(cx - 190, 256), (cx - 20, 256)], fill=theme.accent, width=2)
    _draw_diamond(draw, cx, 256, r=6, fill=theme.accent)
    draw.line([(cx + 20, 256), (cx + 190, 256)], fill=theme.accent, width=2)

    cy, r = 608, 288
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=theme.bg, outline=theme.accent, width=3)
    draw.ellipse([cx - r + 12, cy - r + 12, cx + r - 12, cy + r - 12], outline=theme.ink_muted, width=1)

    art = _extract_ink(emblem_path, target_size=492, color=theme.ink)
    layer = Image.new("RGBA", (BOX_FW, BOX_FH), (0, 0, 0, 0))
    layer.alpha_composite(art, (cx - art.width // 2, cy - art.height // 2))
    mask = Image.new("L", (BOX_FW, BOX_FH), 0)
    ImageDraw.Draw(mask).ellipse([cx - (r - 18), cy - (r - 18), cx + (r - 18), cy + (r - 18)], fill=255)
    clipped = Image.new("RGBA", (BOX_FW, BOX_FH), (0, 0, 0, 0))
    clipped.paste(layer, (0, 0), mask)
    front_rgba = Image.alpha_composite(front_rgba, clipped)
    draw = ImageDraw.Draw(front_rgba)

    draw.line([(cx - 190, 950), (cx - 20, 950)], fill=theme.accent, width=2)
    _draw_diamond(draw, cx, 950, r=6, fill=theme.accent)
    draw.line([(cx + 20, 950), (cx + 190, 950)], fill=theme.accent, width=2)

    if title:
        draw.text((cx - f_it_lg.getlength(title) / 2, 1002), title, font=f_it_lg, fill=theme.ink)
    if subtitle:
        draw.text((cx - f_it_sub.getlength(subtitle) / 2, 1092), subtitle, font=f_it_sub, fill=theme.accent)
    draw.line([(cx - 148, 1196), (cx + 148, 1196)], fill=theme.grid_major, width=2)
    tagline_1 = front_copy.get("tagline_line_1", f"{concept_count} RESEARCH-BACKED CONCEPTS").upper()
    tagline_2 = front_copy.get("tagline_line_2", "FOR THINKING WITH AI").upper()
    _draw_spaced_centered(draw, tagline_1, cx, 1222, f_sc_xs, theme.ink_muted, tracking=3)
    _draw_spaced_centered(draw, tagline_2, cx, 1256, f_sc_xs, theme.ink_muted, tracking=3)
    front = Image.alpha_composite(
        _make_grid_bg(BOX_FW, BOX_FH, theme.bg, theme.grid_minor, theme.grid_major).convert("RGBA"),
        front_rgba,
    ).convert("RGB")
    front.save(panels_dir / "front.png", dpi=DPI)

    # 2. Back Cover (834 x 1432 px; thumb notch at top center x=417, depth=69px, blue safe depth=136px)
    back_rgba = Image.new("RGBA", (BOX_FW, BOX_FH), (0, 0, 0, 0))
    draw = ImageDraw.Draw(back_rgba)
    pad, gap = 50, 12
    _draw_double_box_frame(draw, BOX_FW, BOX_FH, pad=pad, inner_gap=gap, stars=True, theme=theme)
    # Tailored opening cleanly outside the blue thumb-notch safe zone (±166 px)
    notch_clear = 166
    draw.rectangle([cx - notch_clear, pad - 4, cx + notch_clear, pad + gap + 6], fill=(0, 0, 0, 0))
    for sx in (cx - notch_clear, cx + notch_clear):
        _draw_diamond(draw, sx, pad + gap // 2, r=5, fill=theme.accent)

    f_sc_hd = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 24)
    f_it_lead = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 34)
    f_reg = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Regular.ttf"), 29)
    f_it = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 29)
    f_sm_reg = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Regular.ttf"), 24)
    f_sm_it = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 24)
    f_foot = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Regular.ttf"), 22)
    f_foot_it = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 22)

    x0 = 92
    max_w = BOX_FW - 2 * x0
    lead = back_copy.get("lead", subtitle or title)
    if lead:
        draw.text((cx - f_it_lead.getlength(lead) / 2, 178), lead, font=f_it_lead, fill=theme.accent)
    draw.line([(cx - 116, 234), (cx + 116, 234)], fill=theme.accent, width=2)

    y = 262.0
    paragraphs = back_copy.get("paragraphs") or [
        f"*{series}: {title}* gathers {concept_count} research-backed concepts on thinking and working with AI.",
    ]
    for idx, para in enumerate(paragraphs):
        if idx > 0:
            y += 16
        y = _draw_rich_lines(
            draw,
            _wrap_rich_runs(_parse_italic_markdown(para), f_reg, f_it, max_w),
            x0,
            y,
            39,
            f_reg,
            f_it,
            theme.ink,
        )

    band_y = int(y) + 32
    draw.line([(x0, band_y), (BOX_FW - x0, band_y)], fill=theme.grid_major, width=2)
    band_y += 26

    if sample_card_path and sample_card_path.exists():
        card_im = Image.open(sample_card_path).convert("RGB")
        card_im = card_im.crop((TRIM_PX, TRIM_PX, card_im.width - TRIM_PX, card_im.height - TRIM_PX))
        card_im.thumbnail((212, 366), Image.Resampling.LANCZOS)
        cw, ch = card_im.size
        card_x, card_y = x0 + 4, band_y + 4
        draw.rounded_rectangle(
            [card_x + 6, card_y + 6, card_x + cw + 6, card_y + ch + 6], radius=10, fill=(20, 12, 10, 200)
        )
        cmask = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(cmask).rounded_rectangle([0, 0, cw, ch], radius=10, fill=255)
        back_rgba.paste(card_im, (card_x, card_y), cmask)
        draw = ImageDraw.Draw(back_rgba)
        draw.rounded_rectangle(
            [card_x, card_y, card_x + cw, card_y + ch], radius=10, outline=theme.accent, width=2
        )

    rx = x0 + 244
    rw = (BOX_FW - x0) - rx
    ry = float(band_y + 4)
    inside_heading = back_copy.get("inside_heading", "INSIDE THE BOX").upper()
    _draw_spaced_text(draw, inside_heading, rx, ry, f_sc_hd, theme.accent, tracking=2)
    ry += 42
    bullets = back_copy.get("bullets") or [
        f"*{concept_count} Concept Cards* with pen-and-ink art & peer-reviewed citations.",
        "*Tarot Size* (2.75″ × 4.75″) for bold art & easy tabletop sharing.",
    ]
    for b in bullets:
        _draw_diamond(draw, rx + 6, ry + 14, r=4, fill=theme.accent)
        ry = _draw_rich_lines(
            draw,
            _wrap_rich_runs(_parse_italic_markdown(b), f_sm_reg, f_sm_it, rw - 20),
            rx + 20,
            ry,
            32,
            f_sm_reg,
            f_sm_it,
            theme.ink,
        )
        ry += 14

    foot_rule_y = 1266
    if ry - 14 > foot_rule_y - 16:
        console.print(
            f"  [yellow]WARN[/yellow] Tuck Box Back: bullets reached y={ry - 14:.0f} (footer rule at {foot_rule_y})"
        )
    draw.line([(x0, foot_rule_y), (BOX_FW - x0, foot_rule_y)], fill=theme.grid_major, width=2)
    f1 = _format_revision(back_copy.get("footer_url", ""), revision)
    if f1:
        _draw_rich_lines(
            draw,
            _wrap_rich_runs(_parse_italic_markdown(f1), f_foot, f_foot_it, max_w),
            x0,
            foot_rule_y + 20,
            30,
            f_foot,
            f_foot_it,
            theme.accent,
            center_x=cx,
        )
    f2 = _format_revision(back_copy.get("footer_copyright", ""), revision)
    if f2:
        _draw_rich_lines(
            draw,
            _wrap_rich_runs(_parse_italic_markdown(f2), f_foot, f_foot_it, max_w),
            x0,
            foot_rule_y + 54,
            30,
            f_foot,
            f_foot_it,
            theme.ink_muted,
            center_x=cx,
        )
    back = Image.alpha_composite(
        _make_grid_bg(BOX_FW, BOX_FH, theme.bg, theme.grid_minor, theme.grid_major).convert("RGBA"),
        back_rgba,
    ).convert("RGB")
    back.save(panels_dir / "back.png", dpi=DPI)

    # 3. Left & Right Spines (180 x 1432 px; rules kept cleanly inside the 36 px safe zone)
    def _build_spine_rgba() -> Image.Image:
        w, h = BOX_FH, BOX_SW
        sp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sp)
        sd.line([(54, 36), (w - 54, 36)], fill=theme.ink, width=2)
        sd.line([(54, 43), (w - 54, 43)], fill=theme.ink_muted, width=1)
        sd.line([(54, h - 36), (w - 54, h - 36)], fill=theme.ink, width=2)
        sd.line([(54, h - 43), (w - 54, h - 43)], fill=theme.ink_muted, width=1)
        scy = h // 2
        _draw_star(sd, 90, scy, r=9, ri=2.8, fill=theme.accent)
        _draw_star(sd, w - 90, scy, r=9, ri=2.8, fill=theme.accent)
        f_sc = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 30)
        f_it_sp = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 36)
        f_sub_sp = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 26)
        parts: list[tuple[str, ImageFont.FreeTypeFont, tuple[int, int, int], int]] = [
            (series.upper(), f_sc, theme.accent, 3),
        ]
        if title:
            parts.extend([("  •  ", f_sub_sp, theme.ink_muted, 0), (title, f_it_sp, theme.ink, 0)])
        if subtitle:
            parts.extend([("  •  ", f_sub_sp, theme.ink_muted, 0), (subtitle, f_sub_sp, theme.ink_muted, 0)])
        total = sum(sum(f.getlength(c) for c in t) + tr * max(0, len(t) - 1) for t, f, _, tr in parts)
        px = (w - total) / 2
        for txt, fnt, col, trk in parts:
            bb = fnt.getbbox("Ag")
            py = scy - (bb[3] - bb[1]) / 2 - bb[1]
            for ch in txt:
                sd.text((px, py), ch, font=fnt, fill=col)
                px += fnt.getlength(ch) + trk
        return sp.rotate(-90, expand=True)

    spine_rgba = _build_spine_rgba()
    spine_l = Image.alpha_composite(
        _make_grid_bg(BOX_SW, BOX_FH, theme.bg, theme.grid_minor, theme.grid_major).convert("RGBA"),
        spine_rgba,
    ).convert("RGB")
    spine_l.save(panels_dir / "spine-left.png", dpi=DPI)
    spine_l.save(panels_dir / "spine-right.png", dpi=DPI)

    # 4. Top Lid Flap (834 x 180 px; border inset 34 px -> strictly inside blue safe zone)
    top_rgba = Image.new("RGBA", (BOX_FW, BOX_TH), (0, 0, 0, 0))
    td = ImageDraw.Draw(top_rgba)
    td.rounded_rectangle([42, 34, BOX_FW - 42, BOX_TH - 34], radius=10, outline=theme.ink, width=2)
    td.rounded_rectangle([50, 42, BOX_FW - 50, BOX_TH - 42], radius=6, outline=theme.ink_muted, width=1)
    f_sc_t = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 30)
    f_it_t = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 34)
    f_dot_t = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Regular.ttf"), 28)
    t_parts: list[tuple[str, ImageFont.FreeTypeFont, tuple[int, int, int], int]] = [
        (series.upper(), f_sc_t, theme.accent, 3),
    ]
    if title:
        t_parts.extend([("  •  ", f_dot_t, theme.ink_muted, 0), (title, f_it_t, theme.ink, 0)])
    t_total = sum(sum(f.getlength(c) for c in t) + tr * max(0, len(t) - 1) for t, f, _, tr in t_parts)
    tx = (BOX_FW - t_total) / 2
    tcy = BOX_TH // 2
    for txt, fnt, col, trk in t_parts:
        bb = fnt.getbbox("Ag")
        ty = tcy - (bb[3] - bb[1]) / 2 - bb[1]
        for ch in txt:
            td.text((tx, ty), ch, font=fnt, fill=col)
            tx += fnt.getlength(ch) + trk
    top = Image.alpha_composite(
        _make_grid_bg(BOX_FW, BOX_TH, theme.bg, theme.grid_minor, theme.grid_major).convert("RGBA"),
        top_rgba,
    ).convert("RGB")
    top.save(panels_dir / "top.png", dpi=DPI)

    # 5. Inner Tuck Tongue Easter Egg (834 x 150 px; rotated 180 deg on print sheet so it reads
    #    right-side-up when pulled up from the back thumb notch)
    tongue_rgba = Image.new("RGBA", (BOX_FW, BOX_TONGUE_H), (0, 0, 0, 0))
    tgd = ImageDraw.Draw(tongue_rgba)
    f_tg = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 30)
    msg = tongue_copy.get("message", "")
    if msg:
        tgd.text(
            ((BOX_FW - f_tg.getlength(msg)) / 2, (BOX_TONGUE_H - 34) / 2), msg, font=f_tg, fill=theme.accent
        )
    tongue_upright = Image.alpha_composite(
        _make_grid_bg(BOX_FW, BOX_TONGUE_H, theme.bg, theme.grid_minor, theme.grid_major).convert("RGBA"),
        tongue_rgba,
    ).convert("RGB")
    tongue_upright.save(panels_dir / "tuck-tongue-easter-egg.png", dpi=DPI)
    tongue_for_print = tongue_rgba.rotate(180)

    # 6. Bottom Flap (834 x 180 px; strictly inside blue safe zone)
    bottom_rgba = Image.new("RGBA", (BOX_FW, BOX_TH), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bottom_rgba)
    bd.rounded_rectangle([42, 34, BOX_FW - 42, BOX_TH - 34], radius=10, outline=theme.ink, width=2)
    bd.rounded_rectangle([50, 42, BOX_FW - 50, BOX_TH - 42], radius=6, outline=theme.ink_muted, width=1)
    f_sc_b = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 21)
    f_it_b = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 25)
    default_bottom = (
        f"{concept_count + 2} TAROT CARDS  •  {revision}  •  CC BY-NC-SA 4.0"
        if revision
        else f"{concept_count + 2} TAROT CARDS  •  CC BY-NC-SA 4.0"
    )
    bottom_specs = _format_revision(bottom_copy.get("specs", default_bottom), revision).upper()
    _draw_spaced_centered(bd, bottom_specs, BOX_FW // 2, 56, f_sc_b, theme.ink_muted, tracking=3)
    url = bottom_copy.get("url", "")
    if url:
        bd.text(((BOX_FW - f_it_b.getlength(url)) / 2, 92), url, font=f_it_b, fill=theme.accent)
    bottom = Image.alpha_composite(
        _make_grid_bg(BOX_FW, BOX_TH, theme.bg, theme.grid_minor, theme.grid_major).convert("RGBA"),
        bottom_rgba,
    ).convert("RGB")
    bottom.save(panels_dir / "bottom.png", dpi=DPI)

    # 7. Official Print-Ready TGC 2325 x 2025 px Upload File (ONE seamless themed grid edge-to-edge, NO guides)
    sheet_rgba = _make_grid_bg(
        BOX_CANVAS_W, BOX_CANVAS_H, theme.bg, theme.grid_minor, theme.grid_major
    ).convert("RGBA")
    sheet_rgba.alpha_composite(spine_rgba, (TGC_X_SPINE_L, TGC_Y_MAIN))
    sheet_rgba.alpha_composite(front_rgba, (TGC_X_FRONT, TGC_Y_MAIN))
    sheet_rgba.alpha_composite(spine_rgba, (TGC_X_SPINE_R, TGC_Y_MAIN))
    sheet_rgba.alpha_composite(back_rgba, (TGC_X_BACK, TGC_Y_MAIN))
    sheet_rgba.alpha_composite(top_rgba, (TGC_X_FRONT, TGC_Y_TOP))
    sheet_rgba.alpha_composite(tongue_for_print, (TGC_X_FRONT, TGC_Y_TONGUE))
    sheet_rgba.alpha_composite(bottom_rgba, (TGC_X_FRONT, TGC_Y_BOTTOM))
    sheet = sheet_rgba.convert("RGB")

    sheet.save(tgc_print_path, dpi=DPI)

    # 8. QA Overlay Proof (compositing official TGC template lines on top so we can verify every fold/cut/notch)
    outputs = [
        tgc_print_path,
        panels_dir / "front.png",
        panels_dir / "back.png",
        panels_dir / "spine-left.png",
        panels_dir / "spine-right.png",
        panels_dir / "top.png",
        panels_dir / "bottom.png",
        panels_dir / "tuck-tongue-easter-egg.png",
    ]
    if template_path and template_path.exists():
        tpl = Image.open(template_path).convert("RGB")
        if tpl.size == sheet.size:
            # Extract colored guide lines & outer bleed mask from TGC template (make pure white transparent)
            tpl_rgba = tpl.convert("RGBA")
            px = tpl_rgba.getdata()
            new_px = []
            for r0, g0, b0, _ in px:
                if r0 > 240 and g0 > 240 and b0 > 240:
                    new_px.append((0, 0, 0, 0))
                elif 120 <= r0 <= 165 and 120 <= g0 <= 165 and 120 <= b0 <= 165 and abs(r0 - g0) < 8:
                    # Semi-transparent gray outside bleed zone so bleed is still visible
                    new_px.append((25, 22, 20, 150))
                elif 220 <= r0 <= 238 and 220 <= g0 <= 238 and 220 <= b0 <= 238:
                    # Subtle glue-area / TGC note box shading
                    new_px.append((255, 255, 255, 45))
                else:
                    new_px.append((r0, g0, b0, 220))
            tpl_rgba.putdata(new_px)
            qa = Image.alpha_composite(sheet.convert("RGBA"), tpl_rgba).convert("RGB")
            qa_path = previews_dir / "tuck-box-qa-overlay.png"
            qa.save(qa_path, dpi=DPI)
            outputs.append(qa_path)

    # 9. Showcase sheet
    spad, lbl_h = 48, 54
    sw = front.width + spine_l.width + back.width + spad * 4
    sh = spad + front.height + lbl_h + spad + (top.height + 64) + lbl_h + spad
    showcase = Image.new("RGB", (sw, sh), (30, 26, 23))
    shd = ImageDraw.Draw(showcase)
    f_lbl = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Regular.ttf"), 32)

    sx = spad
    for im, label in [
        (front, "Front Cover (2.78″ × 4.77″)"),
        (spine_l, "Spine (0.60″)"),
        (back, "Back Cover (2.78″ × 4.77″)"),
    ]:
        showcase.paste(im, (sx, spad))
        if label.startswith("Back"):
            ncx, ncy, nr = sx + im.width // 2, spad, 74
            shd.arc([ncx - nr, ncy - nr, ncx + nr, ncy + nr], start=0, end=180, fill=(220, 120, 110), width=3)
        shd.text(
            (sx + (im.width - f_lbl.getlength(label)) / 2, spad + im.height + 12),
            label,
            font=f_lbl,
            fill=CREAM,
        )
        sx += im.width + spad

    y2 = spad + front.height + lbl_h + spad
    slot_w = (sw - spad * 4) // 3
    for i, (im, label) in enumerate(
        [(top, "Top Lid Flap"), (tongue_upright, "Inner Tuck Tongue (Easter Egg)"), (bottom, "Bottom Flap")]
    ):
        thumb = im.copy()
        thumb.thumbnail((slot_w, 180), Image.Resampling.LANCZOS)
        showcase.paste(
            thumb, (spad + i * (slot_w + spad) + (slot_w - thumb.width) // 2, y2 + (180 - thumb.height) // 2)
        )
        shd.text(
            (spad + i * (slot_w + spad) + (slot_w - f_lbl.getlength(label)) / 2, y2 + 196),
            label,
            font=f_lbl,
            fill=CREAM,
        )

    showcase_path = previews_dir / "tuck-box-showcase.png"
    showcase.save(showcase_path)
    outputs.append(showcase_path)
    return outputs


def _render_proof_sheets(
    card_paths: list[tuple[str, Path]], out_dir: Path, fonts_dir: Path, cols: int = 5, rows_per_sheet: int = 4
) -> list[Path]:
    """Generate paginated contact proof sheets (20 cards per sheet) for fast visual QA."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = cols * rows_per_sheet
    tw, th = 360, 600  # 40% scale of 900x1500
    pad, lbl_h = 24, 34
    f_lbl = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Regular.ttf"), 20)

    sheet_paths: list[Path] = []
    n_sheets = math.ceil(len(card_paths) / per_sheet)
    for s_idx in range(n_sheets):
        chunk = card_paths[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        n_rows = math.ceil(len(chunk) / cols)
        sw = pad + cols * (tw + pad)
        sh = pad + n_rows * (th + lbl_h + pad)
        sheet = Image.new("RGB", (sw, sh), (34, 30, 27))
        draw = ImageDraw.Draw(sheet)

        for i, (label, path) in enumerate(chunk):
            r, c = divmod(i, cols)
            x = pad + c * (tw + pad)
            y = pad + r * (th + lbl_h + pad)
            im = Image.open(path).convert("RGB")
            im.thumbnail((tw, th), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y))
            lw = f_lbl.getlength(label)
            draw.text((x + (tw - lw) / 2, y + th + 6), label, font=f_lbl, fill=CREAM)

        p = out_dir / f"proof-sheet-{s_idx + 1}.png"
        sheet.save(p)
        sheet_paths.append(p)
    return sheet_paths


def _render_print_and_play_pdfs(
    card_pairs: list[tuple[Path, Path | None]],
    out_dir: Path,
    fonts_dir: Path,
    slug: str,
    series: str = "Mind Your AI",
    title: str = "Cognitive Agency",
    revision: str = "",
    shared_back_path: Path | None = None,
) -> list[Path]:
    """Generate 300 DPI home-printable Print & Play PDFs in US Letter and A4 (duplex + fronts-only).

    Layout: 2×2 grid of true-size Tarot cards (2.75" × 4.75" trimmed) per sheet with 24 px
    (~2 mm) bleed on all 4 sides, crop marks outside the bleed on front sheets, and
    horizontally mirrored back sheets for exact Flip-on-Long-Edge duplex alignment.

    For `fronts-only`, any double-sided special card whose back differs from the shared deck
    back (e.g., Colophon and Teams & Workshops) is included as its own single-sided card so
    no content is lost.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    paper_specs = [
        ("letter", "US Letter", 2550, 3300),  # 8.5" x 11.0" @ 300 DPI
        ("a4", "A4", 2480, 3508),  # 210mm x 297mm @ 300 DPI
    ]

    pnp_bleed = 24  # ~2 mm bleed on all 4 sides around trim box
    crop_outer = TRIM_PX - pnp_bleed  # 14 px trimmed off outer 900x1500 bleed
    tile_w = TAROT_W - 2 * crop_outer  # 872 px (824 trimmed + 48 bleed)
    tile_h = TAROT_H - 2 * crop_outer  # 1472 px (1424 trimmed + 48 bleed)

    cols, rows = 2, 2
    gutter_x, gutter_y = 96, 64
    grid_w = cols * tile_w + (cols - 1) * gutter_x  # 1840 px
    grid_h = rows * tile_h + (rows - 1) * gutter_y  # 3008 px

    tick_gap = 6
    tick_len = 22
    crop_col = (95, 95, 95)
    foot_col = (120, 114, 106)
    f_foot = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Regular.ttf"), 22)

    img_cache: dict[Path, Image.Image] = {}

    def _load_tile(path: Path) -> Image.Image:
        if path not in img_cache:
            im = Image.open(path).convert("RGB")
            img_cache[path] = im.crop((crop_outer, crop_outer, im.width - crop_outer, im.height - crop_outer))
        return img_cache[path]

    def _draw_crop_marks(draw: ImageDraw.ImageDraw, bx: int, by: int) -> None:
        tx0, ty0 = bx + pnp_bleed, by + pnp_bleed
        tx1, ty1 = bx + tile_w - pnp_bleed, by + tile_h - pnp_bleed
        for tx in (tx0, tx1):
            draw.line([(tx, by - tick_gap - tick_len), (tx, by - tick_gap)], fill=crop_col, width=2)
            draw.line(
                [(tx, by + tile_h + tick_gap), (tx, by + tile_h + tick_gap + tick_len)],
                fill=crop_col,
                width=2,
            )
        for ty in (ty0, ty1):
            draw.line([(bx - tick_gap - tick_len, ty), (bx - tick_gap, ty)], fill=crop_col, width=2)
            draw.line(
                [(bx + tile_w + tick_gap, ty), (bx + tile_w + tick_gap + tick_len, ty)],
                fill=crop_col,
                width=2,
            )

    # Single-sided fronts-only list: include custom special backs right after their fronts
    single_sided_faces: list[Path] = []
    for fpath, bpath in card_pairs:
        single_sided_faces.append(fpath)
        if bpath is not None and bpath != shared_back_path:
            single_sided_faces.append(bpath)

    per_sheet = cols * rows
    n_duplex_sheets = math.ceil(len(card_pairs) / per_sheet)
    n_single_sheets = math.ceil(len(single_sided_faces) / per_sheet)
    has_backs = any(b is not None for _, b in card_pairs)
    outputs: list[Path] = []

    deck_header = f"{series}: {title} ({revision})" if revision else f"{series}: {title}"

    for size_slug, size_label, page_w, page_h in paper_specs:
        margin_x = (page_w - grid_w) // 2
        margin_y = (page_h - grid_h) // 2
        footer_y = margin_y + grid_h + 44

        # 1. Single-sided fronts-only pages (includes custom special backs as separate cards)
        front_only_pages: list[Image.Image] = []
        for s_idx in range(n_single_sheets):
            chunk = single_sided_faces[s_idx * per_sheet : (s_idx + 1) * per_sheet]
            page = Image.new("RGB", (page_w, page_h), WHITE)
            pdraw = ImageDraw.Draw(page)
            for i, fpath in enumerate(chunk):
                r, c = divmod(i, cols)
                bx = margin_x + c * (tile_w + gutter_x)
                by = margin_y + r * (tile_h + gutter_y)
                page.paste(_load_tile(fpath), (bx, by))
                _draw_crop_marks(pdraw, bx, by)
            slbl = (
                f"{deck_header}  •  {size_label}  •  Sheet {s_idx + 1} of {n_single_sheets} "
                "(Single-Sided)  •  Print at 100% / Actual Size"
            )
            pdraw.text(((page_w - f_foot.getlength(slbl)) / 2, footer_y), slbl, font=f_foot, fill=foot_col)
            front_only_pages.append(page)

        if front_only_pages:
            fronts_pdf = out_dir / f"mind-your-ai-{slug}-pnp-{size_slug}-fronts-only.pdf"
            front_only_pages[0].save(
                fronts_pdf,
                "PDF",
                resolution=300.0,
                save_all=True,
                append_images=front_only_pages[1:],
            )
            outputs.append(fronts_pdf)

        # 2. Duplex pages (alternating Front / Mirrored Back sheets)
        if has_backs:
            duplex_pages: list[Image.Image] = []
            for s_idx in range(n_duplex_sheets):
                chunk = card_pairs[s_idx * per_sheet : (s_idx + 1) * per_sheet]

                front_page = Image.new("RGB", (page_w, page_h), WHITE)
                fdraw = ImageDraw.Draw(front_page)
                for i, (fpath, _) in enumerate(chunk):
                    r, c = divmod(i, cols)
                    bx = margin_x + c * (tile_w + gutter_x)
                    by = margin_y + r * (tile_h + gutter_y)
                    front_page.paste(_load_tile(fpath), (bx, by))
                    _draw_crop_marks(fdraw, bx, by)
                flbl = (
                    f"{deck_header}  •  {size_label}  •  Sheet {s_idx + 1} of {n_duplex_sheets} (Front)  •  "
                    "Print at 100% / Actual Size  •  Duplex: Flip on Long Edge"
                )
                fdraw.text(
                    ((page_w - f_foot.getlength(flbl)) / 2, footer_y), flbl, font=f_foot, fill=foot_col
                )
                duplex_pages.append(front_page)

                back_page = Image.new("RGB", (page_w, page_h), WHITE)
                bdraw = ImageDraw.Draw(back_page)
                for i, (_, bpath) in enumerate(chunk):
                    if bpath is None:
                        continue
                    r, c = divmod(i, cols)
                    mirrored_c = (cols - 1) - c
                    bx = margin_x + mirrored_c * (tile_w + gutter_x)
                    by = margin_y + r * (tile_h + gutter_y)
                    back_page.paste(_load_tile(bpath), (bx, by))
                blbl = (
                    f"{deck_header}  •  {size_label}  •  Sheet {s_idx + 1} of {n_duplex_sheets} "
                    "(Back — Mirrored for Long-Edge Duplex)"
                )
                bdraw.text(
                    ((page_w - f_foot.getlength(blbl)) / 2, footer_y), blbl, font=f_foot, fill=foot_col
                )
                duplex_pages.append(back_page)

            if duplex_pages:
                duplex_pdf = out_dir / f"mind-your-ai-{slug}-pnp-{size_slug}-duplex.pdf"
                duplex_pages[0].save(
                    duplex_pdf,
                    "PDF",
                    resolution=300.0,
                    save_all=True,
                    append_images=duplex_pages[1:],
                )
                outputs.append(duplex_pdf)

    return outputs


def _prep_trimmed_card(path: Path, target_h: int, corner_r: int = 18) -> Image.Image:
    """Load a 900x1500 Tarot card PNG, trim bleed, resize to `target_h`, and round corners."""
    im = Image.open(path).convert("RGB")
    im = im.crop((TRIM_PX, TRIM_PX, im.width - TRIM_PX, im.height - TRIM_PX))
    target_w = round(im.width * (target_h / im.height))
    im = im.resize((target_w, target_h), Image.Resampling.LANCZOS).convert("RGBA")
    mask = Image.new("L", (target_w, target_h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, target_w - 1, target_h - 1], radius=corner_r, fill=255)
    out = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    out.paste(im, (0, 0), mask)
    # Subtle edge highlight so overlapping dark/light cards separate cleanly
    ImageDraw.Draw(out).rounded_rectangle(
        [0, 0, target_w - 1, target_h - 1],
        radius=corner_r,
        outline=(212, 196, 168, 95),
        width=2,
    )
    return out


def _paste_card_with_shadow(
    canvas: Image.Image,
    card_rgba: Image.Image,
    cx: int,
    cy: int,
    angle: float = 0.0,
    shadow_offset: tuple[int, int] = (10, 14),
    shadow_blur: int = 16,
    shadow_alpha: int = 155,
) -> None:
    """Composite a rotated RGBA card onto `canvas` centered at `(cx, cy)` with a soft drop shadow."""
    pad = shadow_blur * 2 + max(abs(shadow_offset[0]), abs(shadow_offset[1])) + 8
    rot = card_rgba.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    rw, rh = rot.size

    # Soft shadow layer
    sh_canvas = Image.new("RGBA", (rw + pad * 2, rh + pad * 2), (0, 0, 0, 0))
    alpha = rot.getchannel("A")
    sh_fill = Image.new("RGBA", (rw, rh), (14, 5, 4, shadow_alpha))
    sh_canvas.paste(sh_fill, (pad + shadow_offset[0], pad + shadow_offset[1]), alpha)
    sh_canvas = sh_canvas.filter(ImageFilter.GaussianBlur(radius=shadow_blur))

    paste_x = cx - (rw // 2) - pad
    paste_y = cy - (rh // 2) - pad
    canvas.alpha_composite(sh_canvas, (paste_x, paste_y))
    canvas.alpha_composite(rot, (cx - rw // 2, cy - rh // 2))


def _apply_vignette(img_rgb: Image.Image, strength: float = 0.38) -> Image.Image:
    """Apply a gentle radial vignette darkening edges of an Oxblood backdrop."""
    w, h = img_rgb.size
    # Build small vignette mask and upscale smoothly for speed
    vw, vh = max(1, w // 8), max(1, h // 8)
    mask = Image.new("L", (vw, vh), 0)
    px = mask.load()
    cx, cy = vw * 0.45, vh * 0.48
    max_d = math.hypot(vw * 0.65, vh * 0.65)
    for y in range(vh):
        for x in range(vw):
            d = min(1.0, math.hypot(x - cx, y - cy) / max_d)
            px[x, y] = int(255 * strength * (d**1.85))
    mask = mask.resize((w, h), Image.Resampling.BICUBIC)
    dark = Image.new("RGBA", (w, h), (22, 7, 5, 255))
    dark.putalpha(mask)
    return Image.alpha_composite(img_rgb.convert("RGBA"), dark).convert("RGB")


def _pick_diverse_cards(rows: list[dict[str, str]], cards_dir: Path, limit: int) -> list[Path]:
    """Select up to `limit` cards spread evenly across distinct categories for shop visuals."""
    by_cat: dict[str, list[Path]] = {}
    for row in rows:
        p = cards_dir / f"{row['card_number']}-{row['name']}.png"
        if p.exists():
            by_cat.setdefault(row.get("category", ""), []).append(p)
    picked: list[Path] = []
    # Round-robin across categories so every category gets represented
    depth = 0
    while len(picked) < limit:
        added_any = False
        for paths in by_cat.values():
            if depth < len(paths) and len(picked) < limit:
                picked.append(paths[depth])
                added_any = True
        if not added_any:
            break
        depth += 1
    return picked


def render_tgc_shop_images(
    shop_dir: Path,
    previews_dir: Path,
    featured_cards: list[Path],
    back_path: Path | None,
    emblem_path: Path,
    fonts_dir: Path,
    box_front_path: Path | None = None,
    series: str = "Mind Your AI",
    title: str = "",
    subtitle: str = "",
    total_cards: int = 40,
    theme: DeckTheme = DEFAULT_THEME,
) -> list[Path]:
    """Render The Game Crafter shop graphics into `render/tgc/shop/`:

    - `shop-backdrop.jpg` (1600 x 600 px, JPEG; no baked title/logo per TGC guidelines)
    - `shop-logo.png` (350 x 150 px, transparent PNG overlaid by TGC on lower-right of backdrop)
    - `shop-ad.png` (216 x 150 px, PNG search/browse thumbnail)
    - `action-shot-spread.jpg` (1600 x 1200 px, 4:3 digital tabletop spread)
    """
    shop_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    # ------------------------------------------------------------------
    # 1. Shop Backdrop (1600 x 600 px, JPEG — no title/logo text baked in)
    # ------------------------------------------------------------------
    bw, bh = 1600, 600
    bg = _apply_vignette(
        _make_grid_bg(bw, bh, theme.bg, theme.grid_minor, theme.grid_major, step=24),
        strength=0.45,
    ).convert("RGBA")

    # Subtle emblem watermark in upper-right area (keeps lower-right calm for TGC logo overlay)
    wm = _extract_ink(emblem_path, target_size=460, color=theme.ink)
    wm_a = wm.getchannel("A").point(lambda a: int(a * 0.10))
    wm.putalpha(wm_a)
    bg.alpha_composite(wm, (bw - wm.width - 70, -45))

    # Delicate editorial top/bottom double border rules
    bdraw = ImageDraw.Draw(bg)
    bdraw.rectangle([20, 20, bw - 21, bh - 21], outline=(*theme.ink_muted, 110), width=2)
    bdraw.rectangle([28, 28, bw - 29, bh - 29], outline=(*theme.accent, 65), width=1)

    # Fanned spread of 5 iconic cards across the left-to-center hero zone (leaving x > 1130 clear for logo)
    fan_paths: list[Path] = []
    if back_path and back_path.exists():
        fan_paths.append(back_path)
    fan_paths.extend(featured_cards[:4])
    fan_layout = [
        (215, 322, 13.0, 405),
        (405, 300, 6.5, 420),
        (600, 290, 0.0, 434),
        (795, 302, -6.5, 420),
        (985, 326, -13.0, 405),
    ]
    for p, (cx, cy, ang, ch) in zip(fan_paths, fan_layout, strict=False):
        card_im = _prep_trimmed_card(p, target_h=ch, corner_r=14)
        _paste_card_with_shadow(bg, card_im, cx=cx, cy=cy, angle=ang, shadow_offset=(10, 14), shadow_blur=18)

    backdrop_path = shop_dir / "shop-backdrop.jpg"
    bg.convert("RGB").save(backdrop_path, "JPEG", quality=92, optimize=True)
    outputs.append(backdrop_path)

    # ------------------------------------------------------------------
    # 2. Game Logo (350 x 150 px, transparent PNG — supersampled at 4x)
    # ------------------------------------------------------------------
    lw, lh = 350 * 4, 150 * 4  # 1400 x 600
    logo_hi = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))

    text_layer = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
    td = ImageDraw.Draw(text_layer)
    f_l_series = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 146)
    f_l_title = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 172)
    f_l_sub = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 80)
    lcx = lw // 2

    # Optically center the divider between the flat ALL-CAPS baseline of `series`
    # and the lower visual x-height of mixed-case italic `title`.
    _draw_spaced_centered(td, series.upper(), lcx, 36, f_l_series, (*theme.ink, 255), tracking=18)
    div_y = 244
    td.line([(lcx - 420, div_y), (lcx - 38, div_y)], fill=(*theme.accent, 235), width=5)
    _draw_diamond(td, lcx, div_y, r=14, fill=(*theme.accent, 255))
    td.line([(lcx + 38, div_y), (lcx + 420, div_y)], fill=(*theme.accent, 235), width=5)
    if title:
        td.text((lcx - f_l_title.getlength(title) / 2, 282), title, font=f_l_title, fill=(252, 246, 232, 255))
    if subtitle:
        td.text(
            (lcx - f_l_sub.getlength(subtitle) / 2, 474), subtitle, font=f_l_sub, fill=(*theme.accent, 255)
        )

    # Tight drop shadow behind letters so the transparent logo pops over the backdrop without a fuzzy box
    sh_txt = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
    sh_txt.paste(Image.new("RGBA", (lw, lh), (18, 5, 4, 230)), (8, 12), text_layer.getchannel("A"))
    sh_txt = sh_txt.filter(ImageFilter.GaussianBlur(radius=12))
    logo_hi = Image.alpha_composite(logo_hi, sh_txt)
    logo_hi = Image.alpha_composite(logo_hi, text_layer)

    logo_img = logo_hi.resize((350, 150), Image.Resampling.LANCZOS)
    logo_path = shop_dir / "shop-logo.png"
    logo_img.save(logo_path, "PNG")
    outputs.append(logo_path)

    # Preview composite showing how TGC overlays the 350x150 logo onto the lower-right of the backdrop
    preview_comp = bg.copy()
    preview_comp.alpha_composite(logo_img, (bw - 350 - 36, bh - 150 - 32))
    preview_comp.convert("RGB").save(previews_dir / "shop-backdrop-with-logo-preview.png")

    # ------------------------------------------------------------------
    # 3. Shop Ad (216 x 150 px, PNG — supersampled at 4x for razor-sharp thumbnail)
    # ------------------------------------------------------------------
    aw, ah = 216 * 4, 150 * 4  # 864 x 600
    ad_hi = _apply_vignette(
        _make_grid_bg(aw, ah, theme.bg, theme.grid_minor, theme.grid_major, step=32),
        strength=0.35,
    ).convert("RGBA")
    ad_draw = ImageDraw.Draw(ad_hi)
    ad_draw.rounded_rectangle([24, 24, aw - 25, ah - 25], radius=24, outline=(*theme.ink, 235), width=6)
    ad_draw.rounded_rectangle([38, 38, aw - 39, ah - 39], radius=16, outline=(*theme.accent, 165), width=3)

    # Left medallion with iconic emblem
    mcx, mcy, mr = 224, 300, 150
    ad_draw.ellipse([mcx - mr, mcy - mr, mcx + mr, mcy + mr], fill=theme.bg, outline=theme.accent, width=6)
    ad_draw.ellipse(
        [mcx - mr + 14, mcy - mr + 14, mcx + mr - 14, mcy + mr - 14], outline=theme.ink_muted, width=2
    )
    ad_em = _extract_ink(emblem_path, target_size=252, color=theme.ink)
    em_layer = Image.new("RGBA", (aw, ah), (0, 0, 0, 0))
    em_layer.alpha_composite(ad_em, (mcx - ad_em.width // 2, mcy - ad_em.height // 2))
    em_mask = Image.new("L", (aw, ah), 0)
    ImageDraw.Draw(em_mask).ellipse(
        [mcx - (mr - 18), mcy - (mr - 18), mcx + (mr - 18), mcy + (mr - 18)], fill=255
    )
    em_clip = Image.new("RGBA", (aw, ah), (0, 0, 0, 0))
    em_clip.paste(em_layer, (0, 0), em_mask)
    ad_hi = Image.alpha_composite(ad_hi, em_clip)
    ad_draw = ImageDraw.Draw(ad_hi)

    # Right bold stacked typography tuned for tiny 216x150 readability with generous inner margin
    rcx = 602
    f_a_ser = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 46)
    f_a_ttl = ImageFont.truetype(str(fonts_dir / "OldStandardTT-Italic.ttf"), 92)
    f_a_tag = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 34)

    _draw_spaced_centered(ad_draw, series.upper(), rcx, 114, f_a_ser, theme.accent, tracking=3)
    ad_draw.line([(rcx - 140, 190), (rcx - 18, 190)], fill=theme.accent, width=3)
    _draw_diamond(ad_draw, rcx, 190, r=8, fill=theme.accent)
    ad_draw.line([(rcx + 18, 190), (rcx + 140, 190)], fill=theme.accent, width=3)

    title_words = title.split()
    if len(title_words) == 2:
        t1, t2 = title_words
        ad_draw.text((rcx - f_a_ttl.getlength(t1) / 2, 220), t1, font=f_a_ttl, fill=theme.ink)
        ad_draw.text((rcx - f_a_ttl.getlength(t2) / 2, 322), t2, font=f_a_ttl, fill=theme.ink)
    elif title:
        ad_draw.text((rcx - f_a_ttl.getlength(title) / 2, 272), title, font=f_a_ttl, fill=theme.ink)

    _draw_spaced_centered(
        ad_draw, f"{total_cards} TAROT CARDS", rcx, 456, f_a_tag, theme.ink_muted, tracking=3
    )

    ad_img = ad_hi.convert("RGB").resize((216, 150), Image.Resampling.LANCZOS)
    ad_path = shop_dir / "shop-ad.png"
    ad_img.save(ad_path, "PNG")
    outputs.append(ad_path)

    # ------------------------------------------------------------------
    # 4. Action Shot Spread (1600 x 1200 px, 4:3 JPEG — ready until physical photos arrive)
    # ------------------------------------------------------------------
    sw, sh = 1600, 1200
    shot = _apply_vignette(
        _make_grid_bg(sw, sh, (44, 34, 29), (52, 41, 35), (62, 49, 42), step=28),
        strength=0.45,
    ).convert("RGBA")

    # Left: Tuck Box front cover standing tall with subtle 3D spine depth & drop shadow
    if box_front_path and box_front_path.exists():
        bf = Image.open(box_front_path).convert("RGB")
        box_h = 810
        box_w = round(bf.width * (box_h / bf.height))
        bf = bf.resize((box_w, box_h), Image.Resampling.LANCZOS).convert("RGBA")
        spine_w = 24
        box_3d = Image.new("RGBA", (box_w + spine_w, box_h), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(box_3d)
        spine_dark = _clamp_rgb(theme.bg[0] - 26, theme.bg[1] - 9, theme.bg[2] - 7)
        sdraw.polygon([(0, 16), (spine_w, 0), (spine_w, box_h), (0, box_h - 16)], fill=(*spine_dark, 255))
        sdraw.line([(spine_w, 0), (spine_w, box_h)], fill=(*theme.accent, 120), width=2)
        box_3d.paste(bf, (spine_w, 0))
        _paste_card_with_shadow(
            shot, box_3d, cx=315, cy=590, angle=3.0, shadow_offset=(18, 22), shadow_blur=26, shadow_alpha=185
        )

    # Right: Two handsome staggered rows of 6 category-diverse cards
    row_positions = [
        (780, 345, 4.5, 455),
        (1065, 325, 0.5, 455),
        (1345, 348, -4.5, 455),
        (775, 845, 3.5, 455),
        (1065, 865, -0.5, 455),
        (1350, 840, -4.0, 455),
    ]
    for p, (cx, cy, ang, ch) in zip(featured_cards[:6], row_positions, strict=False):
        cim = _prep_trimmed_card(p, target_h=ch, corner_r=15)
        _paste_card_with_shadow(shot, cim, cx=cx, cy=cy, angle=ang, shadow_offset=(10, 14), shadow_blur=18)

    # Subtle bottom caption bar (avoid double-prime glyph missing from IM Fell English SC)
    f_cap = ImageFont.truetype(str(fonts_dir / "IMFellEnglishSC-Regular.ttf"), 24)
    cap_parts = [series.upper()]
    if title:
        cap_parts.append(title.upper())
    cap_parts.append(f"{total_cards} TAROT CARDS")
    _draw_spaced_centered(
        ImageDraw.Draw(shot),
        "  •  ".join(cap_parts),
        sw // 2,
        sh - 64,
        f_cap,
        theme.ink_muted,
        tracking=4,
    )

    action_path = shop_dir / "action-shot-spread.jpg"
    shot.convert("RGB").save(action_path, "JPEG", quality=92, optimize=True)
    outputs.append(action_path)

    return outputs


def render_deck(
    deck_root: Path,
    cards_csv: Path | None = None,
    dest_dir: Path | None = None,
    only_cards: list[str] | None = None,
    clean: bool = False,
    guides: bool = False,
    make_proofs: bool = True,
    make_box: bool = True,
    make_pnp: bool = True,
    make_shop: bool = True,
) -> int:
    """Render TGC upload assets, Print & Play PDFs, and QA previews into `decks/<deck>/render/`."""
    data_dir = deck_root / "data"
    artwork_dir = deck_root / "artwork"
    out_root = dest_dir or (deck_root / "render")

    csv_path = cards_csv or find_latest_cards_csv(data_dir)
    fonts_dir = find_fonts_dir(deck_root)
    special_yaml = data_dir / "special-cards.yaml"
    emblem_path = find_emblem_path(deck_root)

    tgc_dir = out_root / "tgc"
    cards_dir = tgc_dir / "cards"
    shop_dir = tgc_dir / "shop"
    pnp_dir = out_root / "print-and-play"
    previews_dir = out_root / "previews"

    if clean and out_root.exists():
        for sub in (tgc_dir, cards_dir, shop_dir, pnp_dir, previews_dir, previews_dir / "box-panels"):
            if sub.exists():
                for ext in ("*.png", "*.jpg", "*.pdf"):
                    for f in sub.glob(ext):
                        f.unlink()

    for sub in (tgc_dir, cards_dir):
        sub.mkdir(parents=True, exist_ok=True)

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if only_cards:
        wanted = set(only_cards)
        rows = [r for r in rows if r["name"] in wanted or r["card_number"] in wanted]

    deck_meta: dict[str, str] = {}
    special_cards: dict[str, dict] = {}
    if special_yaml.exists():
        deck_meta, special_cards = parse_special_cards_yaml(special_yaml)
    theme = DeckTheme.from_deck_meta(deck_meta)
    series = deck_meta.get("series", "Mind Your AI")
    title = deck_meta.get("title", deck_root.name.replace("-", " ").title())
    subtitle = deck_meta.get("subtitle", "")

    all_issues: list[CardCheckIssue] = []
    proof_items: list[tuple[str, Path]] = []
    rendered_fronts: list[Path] = []

    bib_path = data_dir / "references.bib"
    bib_entries: dict[str, BibEntry] | None = None
    if bib_path.exists():
        bib_entries = load_bibtex(bib_path)
        if not only_cards:
            for c_issue in validate_deck_citations(rows, bib_entries):
                all_issues.append(CardCheckIssue(c_issue.label, c_issue.message))

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"Rendering Tarot concept cards ({csv_path.name})", total=len(rows))
        for row in rows:
            cit_text = resolve_card_citation(row, bib_entries)
            im, issues = render_concept_card(
                row,
                artwork_dir=artwork_dir,
                fonts_dir=fonts_dir,
                guides=guides,
                citation_text=cit_text,
            )
            all_issues.extend(issues)
            out_path = cards_dir / f"{row['card_number']}-{row['name']}.png"
            im.save(out_path, dpi=DPI)
            rendered_fronts.append(out_path)
            proof_items.append((f"#{row['card_number']} {row['term']}", out_path))
            progress.advance(task)

    revision = deck_meta.get("revision", "")
    special_count = 0
    special_rendered: dict[str, Path] = {}
    if special_cards and not only_cards:
        presets = {
            "overview": dict(body_size=38, line_h=52, sec_gap=44, title_size=88),
            "colophon": dict(body_size=33, line_h=45, sec_gap=34, title_size=88),
            "how-to-use-solo": dict(body_size=34, line_h=46, sec_gap=40, title_size=76),
            "how-to-use-teams": dict(body_size=33, line_h=44, sec_gap=34, title_size=76),
        }
        next_num = len(rows) + 1
        for cid, card_def in special_cards.items():
            for side_key in ("front", "back"):
                if side_key not in card_def:
                    continue
                sdata = card_def[side_key]
                layout = sdata.get("layout", f"{cid}-{side_key}")
                fname = f"{next_num:02d}-{layout}-{side_key}.png"
                plabel = f"Card {next_num:02d} · {sdata.get('title', layout)}"
                kw = presets.get(layout, {})
                im, issues = render_special_side(
                    sdata, fonts_dir=fonts_dir, guides=guides, theme=theme, revision=revision, **kw
                )
                all_issues.extend(issues)
                out_path = cards_dir / fname
                im.save(out_path, dpi=DPI)
                special_rendered[f"{cid}:{side_key}"] = out_path
                proof_items.append((plabel, out_path))
                special_count += 1
            next_num += 1

    back_path: Path | None = None
    if emblem_path is not None and not only_cards:
        back_im = render_shared_back(
            emblem_path=emblem_path,
            fonts_dir=fonts_dir,
            title=title,
            subtitle=subtitle,
            series=series,
            guides=guides,
            theme=theme,
        )
        back_path = tgc_dir / "card-back.png"
        back_im.save(back_path, dpi=DPI)
        proof_items.append(("Shared Card Back", back_path))

    box_paths: list[Path] = []
    if make_box and emblem_path is not None and not only_cards:
        first_front = rendered_fronts[0] if rendered_fronts else None
        tpl_path = find_box_template_path(deck_root)
        tuck_box_yaml = data_dir / "tuck-box.yaml"
        box_copy = parse_tuck_box_yaml(tuck_box_yaml) if tuck_box_yaml.exists() else None
        box_paths = render_tuck_box(
            tgc_print_path=tgc_dir / "tuck-box-40.png",
            previews_dir=previews_dir,
            emblem_path=emblem_path,
            fonts_dir=fonts_dir,
            sample_card_path=first_front,
            template_path=tpl_path,
            series=series,
            title=title,
            subtitle=subtitle,
            concept_count=len(rows),
            box_copy=box_copy,
            theme=theme,
            revision=revision,
        )

    pnp_paths: list[Path] = []
    if make_pnp and rendered_fronts and not only_cards:
        card_pairs: list[tuple[Path, Path | None]] = [(fp, back_path) for fp in rendered_fronts]
        for cid in special_cards:
            if f"{cid}:front" in special_rendered:
                card_pairs.append((special_rendered[f"{cid}:front"], special_rendered.get(f"{cid}:back")))
        pnp_paths = _render_print_and_play_pdfs(
            card_pairs=card_pairs,
            out_dir=pnp_dir,
            fonts_dir=fonts_dir,
            slug=deck_meta.get("slug", deck_root.name),
            series=series,
            title=title,
            revision=revision,
            shared_back_path=back_path,
        )

    shop_paths: list[Path] = []
    if make_shop and emblem_path is not None and rendered_fronts and not only_cards:
        box_front_panel = previews_dir / "box-panels" / "front.png"
        featured = _pick_diverse_cards(rows, cards_dir, limit=6)
        shop_paths = render_tgc_shop_images(
            shop_dir=shop_dir,
            previews_dir=previews_dir,
            featured_cards=featured,
            back_path=back_path,
            emblem_path=emblem_path,
            fonts_dir=fonts_dir,
            box_front_path=box_front_panel if box_front_panel.exists() else None,
            series=series,
            title=title,
            subtitle=subtitle,
            total_cards=len(rows) + len(special_cards),
            theme=theme,
        )

    proof_paths: list[Path] = []
    if make_proofs and proof_items:
        proof_paths = _render_proof_sheets(proof_items, previews_dir, fonts_dir=fonts_dir)

    summary = Table(title=f"Tarot Deck Render Summary ({out_root}/)")
    summary.add_column("Output", style="bold")
    summary.add_column("Location / Count", justify="right")
    summary.add_row("Source CSV", csv_path.name)
    summary.add_row(
        "Citation source",
        f"references.bib ({len(bib_entries)} entries, ACM)"
        if bib_entries is not None
        else "CSV fallback (no references.bib)",
    )
    summary.add_row("TGC concept cards (900×1500 @ 300 dpi)", f"tgc/cards/ ({len(rows)})")
    summary.add_row("TGC special cards (2 double-sided)", f"tgc/cards/ ({special_count} faces)")
    summary.add_row("TGC shared card back", "tgc/card-back.png" if back_path else "skipped")
    summary.add_row("TGC 40-card Tarot Tuck Box", "tgc/tuck-box-40.png" if box_paths else "skipped")
    summary.add_row(
        "TGC shop graphics (backdrop, logo, ad, spread)",
        f"tgc/shop/ ({len(shop_paths)} files)" if shop_paths else "skipped",
    )
    summary.add_row(
        "Print & Play PDFs (US Letter & A4 @ 300 dpi)",
        f"print-and-play/ ({len(pnp_paths)} PDFs)" if pnp_paths else "skipped",
    )
    summary.add_row("QA proofs & box previews", f"previews/ ({len(proof_paths)} sheets)")
    if all_issues:
        summary.add_row("[yellow]Layout / asset warnings[/yellow]", str(len(all_issues)))
    else:
        summary.add_row("[green]Layout / asset warnings[/green]", "0")
    console.print(summary)

    for issue in all_issues:
        console.print(f"  [yellow]WARN[/yellow] {issue.card_label}: {issue.message}")

    return len(rows)


def export_site_deck(
    deck_root: Path,
    site_dir: Path,
    cards_csv: Path | None = None,
    refresh_assets: bool = False,
) -> Path:
    """Export deck JSON, `references.bib`, and optional WebP artwork into `mind-your-ai.github.io`."""
    data_dir = deck_root / "data"
    artwork_dir = deck_root / "artwork"
    csv_path = cards_csv or find_latest_cards_csv(data_dir)
    special_yaml = data_dir / "special-cards.yaml"
    bib_path = data_dir / "references.bib"

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    deck_meta: dict[str, str] = {}
    special_cards: dict[str, dict] = {}
    if special_yaml.exists():
        deck_meta, special_cards = parse_special_cards_yaml(special_yaml)

    slug = deck_meta.get("slug", deck_root.name)
    revision = deck_meta.get("revision", "")
    # Short asset namespace: `vol1-cognitive-agency` -> `vol1` (falls back to full slug)
    art_namespace = slug.split("-", 1)[0] if re.match(r"^vol\d+-", slug) else slug

    bib_entries: dict[str, BibEntry] | None = load_bibtex(bib_path) if bib_path.exists() else None
    if bib_entries is not None:
        for issue in validate_deck_citations(rows, bib_entries):
            console.print(f"  [yellow]WARN[/yellow] {issue.label}: {issue.message}")

    out_data_dir = site_dir / "data"
    out_art_dir = site_dir / "assets" / "cards" / art_namespace
    out_data_dir.mkdir(parents=True, exist_ok=True)
    out_art_dir.mkdir(parents=True, exist_ok=True)

    bib_rel = ""
    if bib_path.exists():
        bib_rel = f"data/{slug}.bib"
        shutil.copy2(bib_path, site_dir / bib_rel)

    cards_out: list[dict] = []
    categories_seen: dict[str, dict] = {}

    for row in rows:
        card_slug = row["name"].strip()
        webp_rel = f"assets/cards/{art_namespace}/{card_slug}.webp"
        webp_path = site_dir / webp_rel
        art_w, art_h = 750, 500
        if refresh_assets or not webp_path.exists():
            art_src = _resolve_art_path(artwork_dir, row)
            if art_src is not None:
                im = Image.open(art_src).convert("RGB")
                im.thumbnail((750, 500), Image.Resampling.LANCZOS)
                im.save(webp_path, "WEBP", quality=85, method=6)
                art_w, art_h = im.width, im.height
        elif webp_path.exists():
            with Image.open(webp_path) as existing:
                art_w, art_h = existing.size

        cat = row["category"].strip()
        cat_color = row["category_color"].strip()
        if cat not in categories_seen:
            categories_seen[cat] = {"name": cat, "color": cat_color, "count": 0}
        categories_seen[cat]["count"] += 1

        cit_key = (row.get("citation_key") or "").strip()
        bib_entry = bib_entries.get(cit_key) if (bib_entries and cit_key) else None
        doi = normalize_doi(row.get("doi") or "") or (bib_entry.doi if bib_entry else "")
        doi_url = f"https://doi.org/{doi}" if doi else ""
        free_url = (row.get("free_pdf_or_page") or "").strip()

        full_cit, raw_bib = resolve_full_citation(row, bib_entries)
        card_cit = resolve_card_citation(row, bib_entries)

        cards_out.append(
            {
                "number": row["card_number"].strip(),
                "slug": card_slug,
                "term": row["term"].strip(),
                "subtitle": row["subtitle"].strip(),
                "category": cat,
                "category_color": cat_color,
                "definition": row["definition"].strip(),
                "citation_key": cit_key,
                "citation": full_cit,
                "citation_card": card_cit,
                "bibtex": raw_bib,
                "citation_status": row["citation_status"].strip(),
                "doi": doi,
                "doi_url": doi_url,
                "free_url": free_url,
                "art": webp_rel,
                "art_width": art_w,
                "art_height": art_h,
            }
        )

    # Resolve `{revision}` inside exported special card footers
    exported_specials: dict[str, dict] = {}
    for cid, cdef in special_cards.items():
        copied = dict(cdef)
        for side_key in ("front", "back"):
            if side_key in copied:
                side_copy = dict(copied[side_key])
                if "footer" in side_copy:
                    side_copy["footer"] = _format_revision(side_copy["footer"], revision)
                copied[side_key] = side_copy
        exported_specials[cid] = copied

    payload = {
        "deck": {
            "slug": slug,
            "series": deck_meta.get("series", "Mind Your AI"),
            "title": deck_meta.get("title", deck_root.name.replace("-", " ").title()),
            "subtitle": deck_meta.get("subtitle", ""),
            "revision": revision,
            "citation_style": "ACM" if bib_entries is not None else "CSV",
            "bib_file": bib_rel,
            "concept_count": len(cards_out),
            "total_count": len(cards_out) + len(exported_specials),
            "shop_url": "https://www.thegamecrafter.com/games/mind-your-ai-cognitive-agency",
            "repo_url": "https://github.com/mind-your-ai/mind-your-ai",
            "releases_url": "https://github.com/mind-your-ai/mind-your-ai/releases",
        },
        "categories": list(categories_seen.values()),
        "cards": cards_out,
        "special_cards": exported_specials,
    }

    json_path = out_data_dir / f"{slug}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    console.print(
        f"[green]Exported[/green] {json_path} ({len(cards_out)} cards, "
        f"{'ACM from references.bib' if bib_entries is not None else 'CSV fallback'})"
    )
    if bib_rel:
        console.print(f"[green]Copied[/green]   {site_dir / bib_rel}")
    return json_path
