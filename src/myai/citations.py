"""BibTeX parser and ACM Reference Format citation formatter for Mind Your AI decks.

Zero-dependency parser for standard BibTeX files (`references.bib`) exported from
Google Scholar, ACM Digital Library, Crossref, or Zotero, paired with two ACM
Reference Format renderers:

- `format_acm_card(entry)`: Compact ACM style for 2.75" x 4.75" Tarot card footers
  (3-4 lines, `*italic*` venue/book titles, `et al.` for 4+ authors, omits
  publisher-location and DOI boilerplate).
- `format_acm_full(entry)`: Full canonical ACM Reference Format for the companion
  website bibliography (all authors, full venue/publisher/location, pages/article
  number, and clickable DOI URL).

Italicized segments use `*...*` markdown markers, consumed directly by both the
Pillow card renderer (`_parse_italic_markdown`) and the website frontend.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

MONTH_MAP: dict[str, str] = {
    "1": "January",
    "01": "January",
    "jan": "January",
    "january": "January",
    "2": "February",
    "02": "February",
    "feb": "February",
    "february": "February",
    "3": "March",
    "03": "March",
    "mar": "March",
    "march": "March",
    "4": "April",
    "04": "April",
    "apr": "April",
    "april": "April",
    "5": "May",
    "05": "May",
    "may": "May",
    "6": "June",
    "06": "June",
    "jun": "June",
    "june": "June",
    "7": "July",
    "07": "July",
    "jul": "July",
    "july": "July",
    "8": "August",
    "08": "August",
    "aug": "August",
    "august": "August",
    "9": "September",
    "09": "September",
    "sep": "September",
    "sept": "September",
    "september": "September",
    "10": "October",
    "oct": "October",
    "october": "October",
    "11": "November",
    "nov": "November",
    "november": "November",
    "12": "December",
    "dec": "December",
    "december": "December",
}

_COMBINING_ACCENTS: dict[str, str] = {
    "`": "\u0300",  # grave
    "'": "\u0301",  # acute
    "^": "\u0302",  # circumflex
    "~": "\u0303",  # tilde
    "=": "\u0304",  # macron
    "u": "\u0306",  # breve
    ".": "\u0307",  # dot above
    '"': "\u0308",  # diaeresis / umlaut
    "r": "\u030a",  # ring above
    "H": "\u030b",  # double acute
    "v": "\u030c",  # caron / hacek
    "c": "\u0327",  # cedilla
    "k": "\u0328",  # ogonek
    "d": "\u0323",  # dot below
}

_LATEX_SPECIAL_LETTERS: dict[str, str] = {
    r"\aa": "å",
    r"\AA": "Å",
    r"\ae": "æ",
    r"\AE": "Æ",
    r"\oe": "œ",
    r"\OE": "Œ",
    r"\o": "ø",
    r"\O": "Ø",
    r"\l": "ł",
    r"\L": "Ł",
    r"\ss": "ß",
    r"\i": "ı",
    r"\j": "ȷ",
}

_LATEX_MACRO_PUNCT: list[tuple[str, str]] = [
    (r"\textemdash", "—"),
    (r"\textendash", "–"),
    (r"\textquotedblleft", "“"),
    (r"\textquotedblright", "”"),
    (r"\textquoteleft", "‘"),
    (r"\textquoteright", "’"),
]

_LATEX_PUNCT_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\&", "&"),
    (r"\%", "%"),
    (r"\_", "_"),
    (r"\$", "$"),
    (r"\#", "#"),
    ("---", "—"),
    ("--", "–"),
    ("``", "“"),
    ("''", "”"),
]


@dataclass
class BibEntry:
    """One parsed BibTeX entry."""

    key: str
    entry_type: str
    fields: dict[str, str] = field(default_factory=dict)
    raw_bibtex: str = ""

    def get(self, name: str, default: str = "") -> str:
        return self.fields.get(name.lower(), default).strip()

    @property
    def doi(self) -> str:
        return normalize_doi(self.get("doi"))


@dataclass
class CitationIssue:
    """Validation issue found when checking CSV rows against `references.bib`."""

    label: str
    message: str


def normalize_doi(raw: str) -> str:
    """Strip `https://doi.org/` or `doi:` prefixes from a DOI string."""
    s = raw.strip()
    if not s:
        return ""
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^doi:\s*", "", s, flags=re.IGNORECASE)
    return s.strip()


def _apply_accent(cmd: str, ch: str) -> str:
    base = "i" if ch == r"\i" else ("j" if ch == r"\j" else ch)
    comb = _COMBINING_ACCENTS.get(cmd)
    if not comb:
        return base
    return unicodedata.normalize("NFC", base + comb)


def decode_latex(text: str) -> str:
    """Convert common LaTeX escapes and diacritics into clean Unicode and strip BibTeX braces."""
    if not text:
        return ""

    s = re.sub(r"\s+", " ", text).strip()

    # 1. Braced diacritics: {\c{c}}, {\'e}, {\"{u}}, {\v{s}}, {\'{i}}, etc.
    def _repl_cmd_braced(m: re.Match[str]) -> str:
        return _apply_accent(m.group(1), m.group(2))

    # \c{c}, \v{s}, \'{e}, \"{u}, \H{o}, \r{a}
    s = re.sub(r"\\([`'^~=.u\"rHvckd])\{(\\i|\\j|[A-Za-z])\}", _repl_cmd_braced, s)
    # \'e, \"u, \`a, \~n, \^o (punctuation accent commands without braces)
    s = re.sub(r"\\([`'^~=\"\.])([A-Za-z])", _repl_cmd_braced, s)
    # \c c, \v s (letter accent commands followed by space + letter)
    s = re.sub(r"\\([uHvckdr])\s+([A-Za-z])", _repl_cmd_braced, s)

    # 2. Special letters (\o, \ss, \ae, \l, etc.) when not followed by another letter
    for cmd, repl in _LATEX_SPECIAL_LETTERS.items():
        s = re.sub(re.escape(cmd) + r"(?![A-Za-z])(?:\{\})?", repl, s)

    # 3. Unwrap lightweight formatting commands like \emph{...}, \textit{...}, \textbf{...}
    s = re.sub(r"\\(?:emph|textit|textbf|textrm|textsf|texttt)\{([^{}]*)\}", r"\1", s)

    # 4. Punctuation & dashes (TeX control-word macros eat trailing spaces / `{}`)
    for cmd, dst in _LATEX_MACRO_PUNCT:
        s = re.sub(re.escape(cmd) + r"(?:\{\}|\s+)?", dst, s)
    for src, dst in _LATEX_PUNCT_REPLACEMENTS:
        s = s.replace(src, dst)

    # Non-breaking space ~ -> regular space (preserve URLs with ~ if preceded by /)
    s = re.sub(r"(?<!/)~", " ", s)

    # 5. Strip remaining protective BibTeX braces
    s = s.replace("{", "").replace("}", "")

    # Normalize straight apostrophes inside words/contractions to curly typographic apostrophes
    s = re.sub(r"(?<=[A-Za-z0-9])'(?=[A-Za-z0-9])", "’", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _skip_ws_and_comments(text: str, pos: int) -> int:
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch.isspace():
            pos += 1
        elif ch == "%":
            nl = text.find("\n", pos)
            pos = n if nl == -1 else nl + 1
        else:
            break
    return pos


def _read_braced(text: str, pos: int) -> tuple[str, int]:
    """Read `{...}` starting at `pos` (where `text[pos] == '{'`) with arbitrary nesting."""
    assert text[pos] == "{"
    depth = 0
    start = pos + 1
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch == "\\" and pos + 1 < n:
            pos += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos], pos + 1
        pos += 1
    raise ValueError(f"Unclosed '{{' in BibTeX near position {start}")


def _read_quoted(text: str, pos: int) -> tuple[str, int]:
    """Read `"..."` starting at `pos` (where `text[pos] == '"'`), ignoring quotes inside braces."""
    assert text[pos] == '"'
    depth = 0
    start = pos + 1
    pos += 1
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch == "\\" and pos + 1 < n:
            pos += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == '"' and depth == 0:
            return text[start:pos], pos + 1
        pos += 1
    raise ValueError(f"Unclosed '\"' in BibTeX near position {start}")


def _read_value(text: str, pos: int, strings: dict[str, str]) -> tuple[str, int]:
    """Read a BibTeX field value, supporting `{...}`, `"..."`, bare tokens, and `#` concatenation."""
    parts: list[str] = []
    n = len(text)
    while True:
        pos = _skip_ws_and_comments(text, pos)
        if pos >= n:
            break
        ch = text[pos]
        if ch == "{":
            val, pos = _read_braced(text, pos)
            parts.append(val)
        elif ch == '"':
            val, pos = _read_quoted(text, pos)
            parts.append(val)
        else:
            m = re.match(r"[^\s,})#]+", text[pos:])
            if not m:
                break
            token = m.group(0)
            pos += len(token)
            parts.append(strings.get(token.lower(), token))
        pos = _skip_ws_and_comments(text, pos)
        if pos < n and text[pos] == "#":
            pos += 1
            continue
        break
    return "".join(parts), pos


def parse_bibtex(text: str) -> dict[str, BibEntry]:
    """Parse a BibTeX document into a dict mapping citation key -> `BibEntry`."""
    entries: dict[str, BibEntry] = {}
    strings: dict[str, str] = dict(MONTH_MAP)
    n = len(text)
    pos = 0

    while pos < n:
        at = text.find("@", pos)
        if at == -1:
            break
        # Ignore `@` inside a `%` comment line
        line_start = text.rfind("\n", 0, at) + 1
        if "%" in text[line_start:at]:
            nl = text.find("\n", at)
            pos = n if nl == -1 else nl + 1
            continue

        m_type = re.match(r"@([A-Za-z][A-Za-z0-9_-]*)", text[at:])
        if not m_type:
            pos = at + 1
            continue
        entry_type = m_type.group(1).lower()
        cur = _skip_ws_and_comments(text, at + len(m_type.group(0)))
        if cur >= n or text[cur] not in ("{", "("):
            pos = cur + 1
            continue

        open_ch = text[cur]
        close_ch = "}" if open_ch == "{" else ")"
        cur += 1

        if entry_type in ("comment", "preamble"):
            # Skip balanced block
            depth = 1
            while cur < n and depth > 0:
                if text[cur] == "\\" and cur + 1 < n:
                    cur += 2
                    continue
                if text[cur] == open_ch:
                    depth += 1
                elif text[cur] == close_ch:
                    depth -= 1
                cur += 1
            pos = cur
            continue

        if entry_type == "string":
            cur = _skip_ws_and_comments(text, cur)
            m_name = re.match(r"([A-Za-z0-9_:-]+)", text[cur:])
            if m_name:
                sname = m_name.group(1).lower()
                cur = _skip_ws_and_comments(text, cur + len(m_name.group(0)))
                if cur < n and text[cur] == "=":
                    cur += 1
                    sval, cur = _read_value(text, cur, strings)
                    strings[sname] = sval
            end_idx = text.find(close_ch, cur)
            pos = n if end_idx == -1 else end_idx + 1
            continue

        cur = _skip_ws_and_comments(text, cur)
        m_key = re.match(r"([^,\s}]+)", text[cur:])
        if not m_key:
            pos = cur + 1
            continue
        key = m_key.group(1).strip()
        cur = _skip_ws_and_comments(text, cur + len(m_key.group(0)))
        if cur < n and text[cur] == ",":
            cur += 1

        fields: dict[str, str] = {}
        while cur < n:
            cur = _skip_ws_and_comments(text, cur)
            if cur >= n:
                break
            if text[cur] == close_ch:
                cur += 1
                break
            m_field = re.match(r"([A-Za-z][A-Za-z0-9_:-]*)", text[cur:])
            if not m_field:
                cur += 1
                continue
            fname = m_field.group(1).lower()
            cur = _skip_ws_and_comments(text, cur + len(m_field.group(0)))
            if cur < n and text[cur] == "=":
                cur += 1
                fval, cur = _read_value(text, cur, strings)
                fields[fname] = fval.strip()
            cur = _skip_ws_and_comments(text, cur)
            if cur < n and text[cur] == ",":
                cur += 1

        raw_block = text[at:cur].strip()
        entries[key] = BibEntry(key=key, entry_type=entry_type, fields=fields, raw_bibtex=raw_block)
        pos = cur

    return entries


def load_bibtex(path: Path) -> dict[str, BibEntry]:
    """Load and parse a `.bib` file from disk."""
    return parse_bibtex(path.read_text(encoding="utf-8"))


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split `text` on `sep` only at brace depth 0 (case-insensitive for word separators)."""
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(text)
    sep_len = len(sep)
    sep_lower = sep.lower()
    while i < n:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif depth == 0 and text[i : i + sep_len].lower() == sep_lower:
            parts.append(text[start:i].strip())
            i += sep_len
            start = i
            continue
        i += 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def parse_person_names(raw: str) -> tuple[list[str], bool]:
    """Parse a BibTeX `author` or `editor` field into `(names_in_first_last_order, has_others)`."""
    if not raw.strip():
        return [], False

    # Normalize whitespace so `\n and \n` becomes ` and `
    normalized = re.sub(r"\s+", " ", raw.strip())
    raw_names = _split_top_level(normalized, " and ")
    names: list[str] = []
    has_others = False

    for person in raw_names:
        if person.strip().lower() == "others":
            has_others = True
            continue
        # Corporate / braced single entity like `{American Psychological Association}`
        if person.startswith("{") and person.endswith("}"):
            inner_depth = 0
            wraps_all = True
            for idx, ch in enumerate(person):
                if ch == "{":
                    inner_depth += 1
                elif ch == "}":
                    inner_depth -= 1
                    if inner_depth == 0 and idx < len(person) - 1:
                        wraps_all = False
                        break
            if wraps_all:
                names.append(decode_latex(person))
                continue

        comma_parts = _split_top_level(person, ",")
        if len(comma_parts) == 1:
            names.append(decode_latex(comma_parts[0]))
        elif len(comma_parts) == 2:
            last, first = decode_latex(comma_parts[0]), decode_latex(comma_parts[1])
            names.append(f"{first} {last}".strip())
        else:
            # BibTeX 3-part: `von Last, Jr, First`
            last = decode_latex(comma_parts[0])
            jr = decode_latex(comma_parts[1])
            first = decode_latex(comma_parts[2])
            names.append(f"{first} {last}, {jr}".strip())

    return names, has_others


def format_authors_acm(raw: str, max_authors: int | None = None) -> str:
    """Format authors in ACM Reference Format (`First Last, First Last, and First Last.`).

    When `max_authors` is set (e.g., `3` for physical Tarot cards) and the list
    exceeds `max_authors`, uses compact ACM `First Last et al.`.
    """
    names, has_others = parse_person_names(raw)
    if not names:
        return ""
    if has_others or (max_authors is not None and len(names) > max_authors):
        return f"{names[0]} et al."
    if len(names) == 1:
        text = names[0]
    elif len(names) == 2:
        text = f"{names[0]} and {names[1]}"
    else:
        text = ", ".join(names[:-1]) + f", and {names[-1]}"
    return text if text.endswith(".") else f"{text}."


def _format_editors_acm(raw: str) -> str:
    names, _ = parse_person_names(raw)
    if not names:
        return ""
    suffix = "(Ed.)" if len(names) == 1 else "(Eds.)"
    if len(names) == 1:
        joined = names[0]
    elif len(names) == 2:
        joined = f"{names[0]} and {names[1]}"
    else:
        joined = ", ".join(names[:-1]) + f", and {names[-1]}"
    return f"{joined} {suffix}"


def _ensure_sentence_end(text: str) -> str:
    s = text.strip()
    if not s:
        return ""
    if s[-1] in ".?!":
        return s
    if len(s) >= 2 and s[-1] in "”\"'" and s[-2] in ".?!":
        return s
    return f"{s}."


def _normalize_pages(raw: str) -> str:
    s = decode_latex(raw)
    # Normalize single hyphen between digits/alphanumeric page markers to en-dash
    s = re.sub(r"(?<=[0-9A-Za-z])\s*-\s*(?=[0-9A-Za-z])", "–", s)
    return s.strip()


def _format_month_year(month: str, year: str) -> str:
    m_clean = decode_latex(month).strip().rstrip(".").lower()
    m_full = MONTH_MAP.get(m_clean, decode_latex(month).strip())
    if m_full and year:
        return f"{m_full} {year}"
    return year or m_full


def _clean_article_no(raw: str) -> str:
    s = decode_latex(raw).strip()
    s = re.sub(r"^article\s+", "", s, flags=re.IGNORECASE)
    return s


def _format_article_and_pages(entry: BibEntry, *, include_numpages: bool) -> str:
    articleno = _clean_article_no(entry.get("articleno"))
    pages = _normalize_pages(entry.get("pages"))
    numpages = decode_latex(entry.get("numpages"))

    parts: list[str] = []
    if articleno:
        parts.append(f"Article {articleno}")
    if pages and (not articleno or include_numpages):
        # Avoid duplicating if pages itself is literally the article number (e.g. `eadn5290`)
        if pages.lower() != articleno.lower():
            parts.append(pages)
    elif include_numpages and numpages and not pages:
        unit = "page" if numpages == "1" else "pages"
        parts.append(f"{numpages} {unit}")
    return ", ".join(parts)


def _format_doi_url(entry: BibEntry) -> str:
    doi = entry.doi
    if doi:
        return f"https://doi.org/{doi}"
    url = entry.get("url")
    if url:
        return url
    return ""


def _detect_preprint_venue(entry: BibEntry) -> str:
    """Return a clean venue label for arXiv/SSRN/preprint entries when `journal` is missing."""
    eprint = decode_latex(entry.get("eprint"))
    prefix = decode_latex(entry.get("archiveprefix"))
    howpub = decode_latex(entry.get("howpublished"))
    publisher = decode_latex(entry.get("publisher"))
    note = decode_latex(entry.get("note"))
    doi = entry.doi

    if eprint:
        if prefix and not eprint.lower().startswith(prefix.lower()):
            return f"{prefix}:{eprint}"
        return f"arXiv:{eprint}" if re.match(r"^\d{4}\.\d{4,5}", eprint) else eprint
    if howpub:
        return howpub
    if publisher:
        return publisher
    if "ssrn" in doi.lower():
        return "SSRN"
    if "arxiv" in doi.lower():
        m = re.search(r"arXiv\.(\d{4}\.\d+)", doi, flags=re.IGNORECASE)
        return f"arXiv:{m.group(1)}" if m else "arXiv"
    if note:
        return note
    return ""


def _format_acm(entry: BibEntry, *, compact: bool) -> str:
    etype = entry.entry_type.lower()
    authors = format_authors_acm(entry.get("author"), max_authors=3 if compact else None)
    year = decode_latex(entry.get("year"))
    title = decode_latex(entry.get("title"))
    doi_url = "" if compact else _format_doi_url(entry)

    # Prefix: `Authors. Year. Title.` (for books, title is italicized below)
    head_parts: list[str] = []
    if authors:
        head_parts.append(authors)
    if year:
        head_parts.append(f"{year}.")

    if etype == "article":
        if title:
            head_parts.append(_ensure_sentence_end(title))
        journal = decode_latex(entry.get("journal") or entry.get("journaltitle"))
        volume = decode_latex(entry.get("volume"))
        number = decode_latex(entry.get("number") or entry.get("issue"))
        articleno = _clean_article_no(entry.get("articleno"))
        pages = _normalize_pages(entry.get("pages"))
        numpages = decode_latex(entry.get("numpages"))
        my = _format_month_year(entry.get("month"), year)

        venue_bits: list[str] = []
        if journal:
            v_str = f"*{journal}*"
            vol_parts: list[str] = []
            if volume:
                vol_parts.append(volume)
            if number:
                vol_parts.append(number)
            if articleno:
                vol_parts.append(f"Article {articleno}")
            if vol_parts:
                v_str += " " + ", ".join(vol_parts)
            if my and (volume or number or articleno):
                v_str += f" ({my})"
            elif year and not (volume or number or articleno):
                # Preprint encoded as @article (e.g., `arXiv preprint arXiv:...`)
                pass
            venue_bits.append(v_str)

            # Pages or page count after `(Month Year)`
            if articleno:
                if not compact:
                    if numpages:
                        unit = "page" if numpages == "1" else "pages"
                        venue_bits.append(f"{numpages} {unit}")
                    elif pages and pages.lower() != articleno.lower():
                        venue_bits.append(pages)
            elif pages:
                venue_bits.append(pages)

            venue_str = ", ".join(venue_bits)
            if venue_str:
                head_parts.append(_ensure_sentence_end(venue_str))
        else:
            preprint = _detect_preprint_venue(entry)
            if preprint:
                head_parts.append(_ensure_sentence_end(f"*{preprint}*"))

    elif etype in ("inproceedings", "conference"):
        if title:
            head_parts.append(_ensure_sentence_end(title))
        booktitle = decode_latex(entry.get("booktitle"))
        series = decode_latex(entry.get("series"))
        publisher = decode_latex(entry.get("publisher"))
        address = decode_latex(entry.get("address") or entry.get("location"))

        if booktitle:
            if series and series.lower() not in booktitle.lower() and not compact:
                bt = f"In *{booktitle} ({series})*"
            else:
                bt = f"In *{booktitle}*"
            loc_parts: list[str] = []
            if not compact:
                if publisher:
                    loc_parts.append(publisher)
                if address:
                    loc_parts.append(address)
            ap = _format_article_and_pages(entry, include_numpages=not compact)
            if ap:
                loc_parts.append(ap)
            if loc_parts:
                if not compact and (publisher or address):
                    head_parts.append(_ensure_sentence_end(bt))
                    head_parts.append(_ensure_sentence_end(", ".join(loc_parts)))
                else:
                    head_parts.append(_ensure_sentence_end(f"{bt}, {', '.join(loc_parts)}"))
            else:
                head_parts.append(_ensure_sentence_end(bt))

    elif etype in ("incollection", "inbook"):
        if title:
            head_parts.append(_ensure_sentence_end(title))
        booktitle = decode_latex(entry.get("booktitle"))
        editors = _format_editors_acm(entry.get("editor"))
        publisher = decode_latex(entry.get("publisher"))
        address = decode_latex(entry.get("address") or entry.get("location"))
        pages = _normalize_pages(entry.get("pages"))

        in_str = f"In *{booktitle}*" if booktitle else ""
        if editors:
            in_str = f"{in_str}, {editors}" if in_str else editors
        if in_str:
            head_parts.append(_ensure_sentence_end(in_str))

        pub_parts: list[str] = []
        if publisher:
            pub_parts.append(publisher)
        if address and not compact:
            pub_parts.append(address)
        if pages:
            pub_parts.append(pages)
        if pub_parts:
            head_parts.append(_ensure_sentence_end(", ".join(pub_parts)))

    elif etype in ("book", "techreport", "report"):
        if title:
            head_parts.append(_ensure_sentence_end(f"*{title}*"))
        rep_type = decode_latex(entry.get("type"))
        rep_num = decode_latex(entry.get("number"))
        pub = decode_latex(entry.get("publisher") or entry.get("institution"))
        address = decode_latex(entry.get("address") or entry.get("location"))

        meta_parts: list[str] = []
        if rep_type or rep_num:
            meta_parts.append(" ".join(p for p in (rep_type, rep_num) if p))
        if pub:
            meta_parts.append(pub)
        if address and not compact:
            meta_parts.append(address)
        if meta_parts:
            head_parts.append(_ensure_sentence_end(", ".join(meta_parts)))

    else:
        # @misc, @unpublished, @online, preprints (arXiv, SSRN)
        if title:
            head_parts.append(_ensure_sentence_end(title))
        preprint = _detect_preprint_venue(entry)
        if preprint:
            head_parts.append(_ensure_sentence_end(f"*{preprint}*"))

    if doi_url:
        head_parts.append(doi_url)

    return " ".join(p for p in head_parts if p).strip()


def format_acm_card(entry: BibEntry) -> str:
    """Format a BibTeX entry in compact ACM style for Tarot card footers (with `*italics*`)."""
    return _format_acm(entry, compact=True)


def format_acm_full(entry: BibEntry) -> str:
    """Format a BibTeX entry in full canonical ACM Reference Format (with `*italics*`)."""
    return _format_acm(entry, compact=False)


def strip_markdown_italics(text: str) -> str:
    """Remove `*...*` italic markers for plain-text clipboard copies."""
    return text.replace("*", "")


def resolve_card_citation(row: dict[str, str], bib_entries: dict[str, BibEntry] | None) -> str:
    """Return the formatted citation string for a physical card face.

    Priority:
    1. Explicit `citation_override` column in CSV (if present and non-empty)
    2. Compact ACM formatted from `references.bib` via `citation_key`
    3. Fallback to legacy `citation` column in CSV
    """
    override = (row.get("citation_override") or "").strip()
    if override:
        return override
    key = (row.get("citation_key") or "").strip()
    if bib_entries and key and key in bib_entries:
        return format_acm_card(bib_entries[key])
    return (row.get("citation") or "").strip()


def resolve_full_citation(row: dict[str, str], bib_entries: dict[str, BibEntry] | None) -> tuple[str, str]:
    """Return `(full_acm_citation_with_italics, raw_bibtex)` for the website bibliography."""
    key = (row.get("citation_key") or "").strip()
    if bib_entries and key and key in bib_entries:
        entry = bib_entries[key]
        return format_acm_full(entry), entry.raw_bibtex
    return (row.get("citation") or "").strip(), ""


def validate_deck_citations(
    rows: list[dict[str, str]], bib_entries: dict[str, BibEntry]
) -> list[CitationIssue]:
    """Audit CSV rows against `references.bib` and report missing keys, missing fields, or DOI mismatches."""
    issues: list[CitationIssue] = []
    used_keys: set[str] = set()

    for row in rows:
        label = f"#{row.get('card_number', '?')} {row.get('term', row.get('name', '?'))}"
        key = (row.get("citation_key") or "").strip()
        if not key:
            issues.append(CitationIssue(label, "Missing `citation_key` in CSV"))
            continue
        entry = bib_entries.get(key)
        if entry is None:
            issues.append(CitationIssue(label, f"`citation_key` '{key}' not found in references.bib"))
            continue
        used_keys.add(key)

        for req in ("author", "year", "title"):
            if not entry.get(req):
                issues.append(CitationIssue(label, f"BibTeX '{key}' missing required field '{req}'"))
        if entry.entry_type == "article" and not (entry.get("journal") or entry.get("journaltitle")):
            issues.append(CitationIssue(label, f"BibTeX '{key}' (@article) missing 'journal'"))
        if entry.entry_type in ("inproceedings", "incollection") and not entry.get("booktitle"):
            issues.append(CitationIssue(label, f"BibTeX '{key}' (@{entry.entry_type}) missing 'booktitle'"))

        csv_doi = normalize_doi(row.get("doi") or "")
        bib_doi = entry.doi
        if csv_doi and bib_doi and csv_doi.lower() != bib_doi.lower():
            issues.append(
                CitationIssue(label, f"DOI mismatch for '{key}': CSV='{csv_doi}' vs BibTeX='{bib_doi}'")
            )

    unused = sorted(set(bib_entries.keys()) - used_keys)
    for ukey in unused:
        issues.append(
            CitationIssue("references.bib", f"Unused BibTeX entry '{ukey}' (not referenced in CSV)")
        )

    return issues
