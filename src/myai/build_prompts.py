"""
Deck-agnostic prompt builder and protagonist catalog for Mind Your AI (`myai`).

Manages per-deck `decks/<deck>/data/artwork-prompts.csv` ledgers (`<card, version, ...>`)
with demographic metadata (`protagonist_gender`, `protagonist_ethnicity`, `protagonist_age`,
`protagonist_assistive_device`), hand-editable selection columns (`candidate`, `selected`,
`notes`), and auto-synced `generated` status based on
`decks/<deck>/local/raw-generations/{card}-v{version}.png`.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DECKS_DIR = Path("decks")
ASSETS_DIR = Path("assets")


@dataclass(frozen=True)
class DeckPaths:
    """Standard directory and data file layout for a Mind Your AI deck."""

    name: str
    root: Path
    data_dir: Path
    prompts_csv: Path
    artwork_dir: Path
    render_dir: Path
    local_dir: Path
    output_dir: Path


def discover_decks(decks_dir: Path = DECKS_DIR) -> list[Path]:
    """Return sorted deck directories under `decks_dir`."""
    if not decks_dir.exists():
        return []
    return sorted(p for p in decks_dir.iterdir() if p.is_dir() and not p.name.startswith("."))


def resolve_deck_paths(deck: str, decks_dir: Path = DECKS_DIR) -> DeckPaths:
    """Resolve standard subdirectories and data paths for a deck slug (or explicit deck path)."""
    if not deck or not deck.strip():
        raise ValueError("A deck slug or path is required (pass --deck <slug> or set MYAI_DECK).")
    candidate = Path(deck)
    root = candidate if (candidate.is_absolute() or len(candidate.parts) > 1) else decks_dir / deck
    data_dir = root / "data"
    local_dir = root / "local"
    return DeckPaths(
        name=root.name,
        root=root,
        data_dir=data_dir,
        prompts_csv=data_dir / "artwork-prompts.csv",
        artwork_dir=root / "artwork",
        render_dir=root / "render",
        local_dir=local_dir,
        output_dir=local_dir / "raw-generations",
    )


STYLE_PROMPT = (
    "STYLE: A hand-drawn black pen-and-ink cartoon, like an illustration from a vintage magazine "
    "or an old science textbook. Strictly monochrome black-and-white line art: use ONLY pure black "
    "ink on a pure white background, with zero color anywhere in the image (no red, no yellow, no "
    "blue, no spot color, no color accents, no gray tones, no washes, no gradients, and no paper "
    "texture). Outlines are confident but slightly wobbly, as if drawn by hand with a dip pen, and "
    "vary in thickness. All shading is done with black pen strokes: fine crosshatching, parallel "
    "hatching and small dots (stippling), densest on dark clothing and in shadows. Solid black areas "
    "are rare and used only for the robot's visor and joints. Each figure and piece of furniture "
    "rests grounded on a loose, scribbled patch of hatched shadow. Whenever a character is seated, "
    "always draw a solid, visible chair, bench, or stool supporting them. There is no floor line, no "
    "horizon and no background scenery. A few short straight lines radiate from the most important "
    "object, or from a character's head, to show emphasis. The mood is warm, gentle and slightly "
    "humorous, never dark or menacing."
)

ROBOT_PROMPT = (
    "The robot is a friendly, glossy white humanoid, slightly taller than a standing adult. It has "
    "a round helmet-shaped head with a black visor for a face, and on the visor two curved happy "
    "eyes and a curved smile. A thin antenna with a small ball on its tip rises from the top of its "
    "head, and a round disc covers each ear. Its arms and legs are smooth white segments joined by "
    "black ball joints at the shoulders, elbows, hips and knees. It has jointed fingers and large "
    "rounded white feet with dark soles."
)

COMPOSITION_PROMPT = (
    "COMPOSITION: Draw a single unified scene in one continuous frame—never a multi-panel comic "
    "strip, split screen, before-and-after sequence, or inset panels. Show the characters "
    "full-length, from the side or at a three-quarter angle. The characters and their props fill "
    "most of the frame, with a clear white margin on every side. Maintain realistic anatomy and "
    "grounded physical support: every human and robot has exactly two arms and two hands, and every "
    "seated character or tabletop object rests solidly on visible furniture. Render every object "
    "solely in black ink line-work and hatching on pure white, with no color fills or colored "
    "accents. Do not include any text, letters, numbers, labels, speech bubbles, signatures, "
    "borders or frames."
)

# 13 active diverse human protagonists shared across volumes
PROTAGONISTS: dict[str, dict[str, str]] = {
    "black_woman": {
        "gender": "woman",
        "ethnicity": "Black",
        "age_group": "30s",
        "assistive_device": "none",
        "description": (
            "The protagonist is a Black woman in her thirties with voluminous natural afro-textured "
            "hair styled in two puffs, warm expressive eyes, a confident smile, a dark turtleneck "
            "sweater shaded with dense crosshatching, pleated trousers, and flat loafers."
        ),
    },
    "white_woman_prosthetic_leg": {
        "gender": "woman",
        "ethnicity": "White",
        "age_group": "30s",
        "assistive_device": "prosthetic_leg",
        "description": (
            "The protagonist is a white woman in her thirties with freckles, wavy hair tied in a "
            "messy bun, cuffed shorts revealing a sleek mechanical prosthetic lower leg, a button-up "
            "camp shirt, and sneakers."
        ),
    },
    "middle_eastern_woman_hijab": {
        "gender": "woman",
        "ethnicity": "Middle Eastern",
        "age_group": "30s",
        "assistive_device": "none",
        "description": (
            "The protagonist is a Middle Eastern woman in her thirties wearing a neatly draped hijab "
            "shaded with delicate line work, large curious eyes, a tailored blazer over a long blouse, "
            "wide-leg trousers, and ankle boots."
        ),
    },
    "black_nonbinary_person": {
        "gender": "nonbinary",
        "ethnicity": "Black",
        "age_group": "20s",
        "assistive_device": "glasses",
        "description": (
            "The protagonist is a young Black person in their twenties with a crisp short fade "
            "haircut, round wire glasses, an oversized corduroy overshirt shaded with crosshatching, "
            "cuffed trousers, and chunky boots."
        ),
    },
    "latina_woman": {
        "gender": "woman",
        "ethnicity": "Latina",
        "age_group": "30s",
        "assistive_device": "none",
        "description": (
            "The protagonist is a Latina woman in her thirties with shoulder-length dark curly hair, "
            "expressive eyebrows, a utility jumpsuit with rolled-up sleeves shaded with fine "
            "crosshatching, and sturdy boots."
        ),
    },
    "south_asian_woman": {
        "gender": "woman",
        "ethnicity": "South Asian",
        "age_group": "40s",
        "assistive_device": "glasses",
        "description": (
            "The protagonist is a South Asian woman in her forties with round eyeglasses, a long dark "
            "braid over one shoulder, a small bindi on her forehead, a patterned tunic top over loose "
            "trousers, and sandals."
        ),
    },
    "south_asian_man_crutches": {
        "gender": "man",
        "ethnicity": "South Asian",
        "age_group": "20s",
        "assistive_device": "forearm_crutches",
        "description": (
            "The protagonist is a South Asian man in his late twenties with wavy dark hair and a warm "
            "smile who uses ergonomic forearm crutches, wearing a casual crewneck sweater shaded with "
            "stippling, dark jeans, and sneakers."
        ),
    },
    "older_black_man_cane": {
        "gender": "man",
        "ethnicity": "Black",
        "age_group": "60s",
        "assistive_device": "walking_cane",
        "description": (
            "The protagonist is an older Black man in his sixties with short graying curly hair, a "
            "neatly trimmed gray beard, rectangular glasses, a buttoned cardigan over a collared "
            "shirt, dark slacks, and a wooden walking cane."
        ),
    },
    "older_white_woman_hearing_aid": {
        "gender": "woman",
        "ethnicity": "White",
        "age_group": "60s",
        "assistive_device": "hearing_aid",
        "description": (
            "The protagonist is an older white woman in her late sixties with a cropped silver pixie "
            "haircut, a visible behind-the-ear hearing aid, round spectacles, a cozy shawl-collar "
            "sweater, and dark trousers."
        ),
    },
    "east_asian_man": {
        "gender": "man",
        "ethnicity": "East Asian",
        "age_group": "50s",
        "assistive_device": "glasses",
        "description": (
            "The protagonist is an East Asian man in his fifties with neat graying hair, thin "
            "wire-rimmed glasses, a vest over a rolled-sleeve button-down shirt, pleated dark "
            "trousers, and dress shoes."
        ),
    },
    "black_man_prosthetic_arm": {
        "gender": "man",
        "ethnicity": "Black",
        "age_group": "30s",
        "assistive_device": "prosthetic_arm",
        "description": (
            "The protagonist is a Black man in his thirties with shoulder-length locs tied half-up, "
            "a short-sleeved Henley shirt revealing a mechanical prosthetic left forearm and hand, "
            "dark chinos shaded with crosshatching, and canvas shoes."
        ),
    },
    "east_asian_woman_wheelchair": {
        "gender": "woman",
        "ethnicity": "East Asian",
        "age_group": "20s",
        "assistive_device": "wheelchair",
        "description": (
            "The protagonist is an East Asian woman in her late twenties who uses a sleek manual "
            "wheelchair, with a sharp chin-length bob haircut, a striped knit sweater shaded with "
            "parallel hatching, dark trousers, and sneakers."
        ),
    },
    "white_man": {
        "gender": "man",
        "ethnicity": "White",
        "age_group": "30s",
        "assistive_device": "none",
        "description": (
            "The protagonist is a white man in his thirties of average build with short, messy, dark "
            "hair that sticks up in tufts, large round eyes, raised eyebrows, a light long-sleeved "
            "shirt with three buttons at the collar, dark jeans shaded with crosshatching, and dark shoes."
        ),
    },
}

# Read-only lookup for retired protagonists referenced by historical rows in existing ledgers
RETIRED_PROTAGONISTS: dict[str, dict[str, str]] = {
    "indigenous_man": {
        "gender": "man",
        "ethnicity": "Indigenous (retired)",
        "age_group": "40s",
        "assistive_device": "none",
        "description": (
            "The protagonist is an Indigenous man in his forties with long dark hair worn in two "
            "braids, warm crinkly eyes, a denim work shirt shaded with crosshatching, dark jeans, "
            "and leather boots."
        ),
    },
}

ALL_PROTAGONISTS: dict[str, dict[str, str]] = {**PROTAGONISTS, **RETIRED_PROTAGONISTS}
PROTAGONIST_ORDER = list(PROTAGONISTS.keys())

LOWER_WEIGHT_PROTAGONISTS = {
    "white_woman_prosthetic_leg",
    "black_man_prosthetic_arm",
    "south_asian_man_crutches",
}

ARTWORK_PROMPTS_COLUMNS = [
    "card",
    "version",
    "art_file",
    "generated",
    "candidate",
    "selected",
    "protagonist",
    "protagonist_gender",
    "protagonist_ethnicity",
    "protagonist_age",
    "protagonist_assistive_device",
    "scene",
    "notes",
    "prompt",
]


def get_protagonist_meta(protagonist_key: str) -> dict[str, str]:
    """Return demographic metadata for a protagonist key (including retired keys)."""
    if protagonist_key not in ALL_PROTAGONISTS:
        raise KeyError(f"Unknown protagonist '{protagonist_key}'. Allowed: {PROTAGONIST_ORDER}")
    return ALL_PROTAGONISTS[protagonist_key]


def build_characters_block(protagonist_key: str, scene_text: str) -> str:
    """Assemble the CHARACTERS block for a given protagonist and scene."""
    meta = get_protagonist_meta(protagonist_key)
    prot_desc = meta["description"]
    if "The robot does not appear in this image." in scene_text:
        return f"CHARACTERS: {prot_desc} The robot does not appear in this image."
    return f"CHARACTERS: Draw these two characters consistently. {prot_desc} {ROBOT_PROMPT}"


def build_full_prompt(protagonist_key: str, scene_text: str) -> str:
    """Assemble the complete `STYLE + CHARACTERS + COMPOSITION + SCENE` prompt."""
    clean_scene = scene_text.strip()
    chars_block = build_characters_block(protagonist_key, clean_scene)
    return f"{STYLE_PROMPT} {chars_block} {COMPOSITION_PROMPT} SCENE: {clean_scene}"


def infer_scene_gender(scene_text: str) -> str | None:
    """Infer expected protagonist gender from scene pronouns/nouns if omitted."""
    s = f" {scene_text} "
    if any(tok in s for tok in (" The woman ", " the woman ", " The woman's ", " her ")):
        return "woman"
    if any(tok in s for tok in (" The man ", " the man ", " The man's ", " his ")):
        return "man"
    if any(tok in s for tok in (" The person ", " the person ", " The person's ")):
        return "nonbinary"
    return None


def pick_balanced_protagonist(
    scene_text: str,
    used_on_card: set[str],
    global_counts: Counter[str],
) -> str:
    """
    Pick the least-used active protagonist matching the scene's gender and not yet on the card,
    preferring protagonists outside `LOWER_WEIGHT_PROTAGONISTS` (prosthetics or crutches).
    """
    target_gender = infer_scene_gender(scene_text)
    candidates = [
        k for k, meta in PROTAGONISTS.items() if target_gender is None or meta["gender"] == target_gender
    ]
    if not candidates:
        candidates = list(PROTAGONISTS.keys())

    preferred = [k for k in candidates if k not in LOWER_WEIGHT_PROTAGONISTS]
    base_pool = preferred if preferred else candidates

    unused_on_card = [k for k in base_pool if k not in used_on_card]
    pool = unused_on_card if unused_on_card else base_pool
    return min(pool, key=lambda k: (global_counts[k], PROTAGONIST_ORDER.index(k)))


def check_image_exists(out_dir: Path, art_file: str) -> bool:
    """Return True if `out_dir / art_file` exists and is non-empty."""
    path = out_dir / art_file
    return path.exists() and path.stat().st_size > 0


def make_prompt_row(
    card: str,
    version: int,
    protagonist: str,
    scene: str,
    out_dir: Path,
    prompt_override: str | None = None,
    candidate: str = "",
    selected: str = "",
    notes: str = "",
) -> dict[str, str]:
    """Construct a single normalized row for `artwork-prompts.csv`."""
    art_file = f"{card}-v{version}.png"
    meta = get_protagonist_meta(protagonist)
    is_gen = check_image_exists(out_dir, art_file)
    prompt = prompt_override.strip() if prompt_override else build_full_prompt(protagonist, scene)
    return {
        "card": card,
        "version": str(version),
        "art_file": art_file,
        "generated": "true" if is_gen else "false",
        "candidate": candidate,
        "selected": selected,
        "protagonist": protagonist,
        "protagonist_gender": meta["gender"],
        "protagonist_ethnicity": meta["ethnicity"],
        "protagonist_age": meta["age_group"],
        "protagonist_assistive_device": meta["assistive_device"],
        "scene": scene.strip(),
        "notes": notes,
        "prompt": prompt,
    }


def _write_prompts_csv(prompts_csv: Path, rows: list[dict[str, str]]) -> None:
    prompts_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = prompts_csv.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ARTWORK_PROMPTS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(prompts_csv)


def sync_and_rebuild_artwork_prompts(
    prompts_csv: Path,
    out_dir: Path,
    rebuild_all_prompts: bool = False,
) -> tuple[int, int]:
    """
    Read `artwork-prompts.csv` (initializing an empty ledger if it does not yet exist), preserve
    hand-edited `candidate`, `selected`, and `notes` values, auto-assign `version`, `protagonist`,
    `art_file`, demographic columns, and `prompt` for newly added rows, and refresh `generated`
    (`true`/`false`) against `out_dir`.

    Returns `(total_rows, generated_count)`.
    """
    if not prompts_csv.exists():
        _write_prompts_csv(prompts_csv, [])
        return 0, 0

    with prompts_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    max_version_by_card: dict[str, int] = {}
    prots_by_card: dict[str, set[str]] = {}
    global_prot_counts: Counter[str] = Counter()

    for r in rows:
        card = str(r.get("card") or "").strip()
        v_str = str(r.get("version") or "").strip()
        prot = str(r.get("protagonist") or "").strip()
        if card and v_str.isdigit():
            max_version_by_card[card] = max(max_version_by_card.get(card, 0), int(v_str))
        if card and prot:
            prots_by_card.setdefault(card, set()).add(prot)
            if prot in PROTAGONISTS:
                global_prot_counts[prot] += 1

    updated_rows: list[dict[str, str]] = []
    generated_count = 0

    for r in rows:
        card = str(r.get("card") or "").strip()
        if not card:
            continue
        scene = str(r.get("scene") or "").strip()

        v_str = str(r.get("version") or "").strip()
        if v_str.isdigit():
            version = int(v_str)
        else:
            version = max_version_by_card.get(card, 0) + 1
            max_version_by_card[card] = version

        prot = str(r.get("protagonist") or "").strip()
        if not prot:
            used_on_card = prots_by_card.setdefault(card, set())
            prot = pick_balanced_protagonist(scene, used_on_card, global_prot_counts)
            used_on_card.add(prot)
            global_prot_counts[prot] += 1

        art_file = str(r.get("art_file") or "").strip() or f"{card}-v{version}.png"
        meta = get_protagonist_meta(prot)
        is_gen = check_image_exists(out_dir, art_file)
        if is_gen:
            generated_count += 1

        existing_prompt = str(r.get("prompt") or "").strip()
        if not existing_prompt or (rebuild_all_prompts and prot in PROTAGONISTS):
            prompt = build_full_prompt(prot, scene)
        else:
            prompt = existing_prompt

        updated_rows.append(
            {
                "card": card,
                "version": str(version),
                "art_file": art_file,
                "generated": "true" if is_gen else "false",
                "candidate": str(r.get("candidate") or "").strip(),
                "selected": str(r.get("selected") or "").strip(),
                "protagonist": prot,
                "protagonist_gender": meta["gender"],
                "protagonist_ethnicity": meta["ethnicity"],
                "protagonist_age": meta["age_group"],
                "protagonist_assistive_device": meta["assistive_device"],
                "scene": scene,
                "notes": str(r.get("notes") or "").strip(),
                "prompt": prompt,
            }
        )

    _write_prompts_csv(prompts_csv, updated_rows)
    return len(updated_rows), generated_count


def add_prompt_to_csv(
    card: str,
    scene: str,
    prompts_csv: Path,
    out_dir: Path,
    protagonist: str | None = None,
    notes: str = "",
) -> dict[str, str]:
    """Append a new prompt variant row for `card` and auto-assign the next version & protagonist."""
    sync_and_rebuild_artwork_prompts(prompts_csv=prompts_csv, out_dir=out_dir)

    with prompts_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    max_v = 0
    used_on_card: set[str] = set()
    global_counts: Counter[str] = Counter()
    for r in rows:
        c = str(r.get("card") or "").strip()
        v_str = str(r.get("version") or "").strip()
        p = str(r.get("protagonist") or "").strip()
        if p in PROTAGONISTS:
            global_counts[p] += 1
        if c == card:
            if v_str.isdigit():
                max_v = max(max_v, int(v_str))
            if p:
                used_on_card.add(p)

    next_v = max_v + 1
    chosen_prot = (
        protagonist.strip()
        if protagonist and protagonist.strip()
        else pick_balanced_protagonist(scene, used_on_card, global_counts)
    )
    new_row = make_prompt_row(
        card=card,
        version=next_v,
        protagonist=chosen_prot,
        scene=scene,
        out_dir=out_dir,
        notes=notes,
    )

    insert_idx = len(rows)
    for idx, r in enumerate(rows):
        if str(r.get("card") or "").strip() == card:
            insert_idx = idx + 1
    rows.insert(insert_idx, new_row)

    _write_prompts_csv(prompts_csv, rows)
    return new_row
