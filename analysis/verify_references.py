"""Crossref verification of the draft reference list and BibTeX build (T06).

Why this script exists
----------------------
Section B.6 of ``manuscript/src/PDS_makale_taslagi_v2_20261024.md`` is a hand-assembled
author-date list: some entries carry a DOI, some do not, and a few carry ``[V]`` notes written
by earlier sessions. Nothing in that list can be assumed correct. The integrity rule of this
paper is therefore: *an entry reaches the manuscript only if a Crossref record agrees with
what the draft claims* - title, first author and year, plus the container title for journal
articles.

What the script does
--------------------
1. Parses every ``- `` item of section ``## B.6 References`` (up to ``# BÖLÜM C``) and
   records raw first author, year, title, container and DOI.
2. Resolves each item against Crossref: ``GET works/<doi>`` when a DOI is present, otherwise
   ``GET works?query.bibliographic=...``. Verdicts: ``verified``, ``partial``, ``found_by_search``,
   ``mismatch``, ``unresolved``, ``unverified``.
3. Runs the same test for the additional methodological references that the manuscript needs
   (Part 2 of the specification), which the draft only names in free text.
4. Builds ``manuscript/src/refs.bib`` **from the Crossref JSON only** (never from the draft text)
   and ``manuscript/src/generated/citation_keys.tex``.
5. Writes ``outputs/tables/reference_verification.csv``, ``outputs/ref_results.json`` and
   ``docs/ref_audit.md``.

Every raw Crossref response is cached under ``outputs/crossref_cache/``; a second run with the
cache present performs no network call and reproduces ``refs.bib`` byte for byte.

Environment notes
-----------------
``requests`` only (plus standard library). The system CA bundle configured on this machine points
to a non-existent PostgreSQL path, so the script pins ``certifi``. No e-mail address is sent to
Crossref; the ``User-Agent`` is a plain project string. At most 4 concurrent requests, 20 s
timeout, exponential back-off on HTTP 429/5xx.

Run:  .venv\\Scripts\\python.exe scripts\\verify_references.py [--refresh]
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import certifi
import requests

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "manuscript" / "src" / "PDS_makale_taslagi_v2_20261024.md"
CACHE_DIR = ROOT / "outputs" / "crossref_cache"
TABLE_DIR = ROOT / "outputs" / "tables"
BIB_PATH = ROOT / "manuscript" / "src" / "refs.bib"
KEYS_TEX = ROOT / "manuscript" / "src" / "generated" / "citation_keys.tex"
CSV_PATH = TABLE_DIR / "reference_verification.csv"
JSON_PATH = ROOT / "outputs" / "ref_results.json"
AUDIT_PATH = ROOT / "docs" / "ref_audit.md"

USER_AGENT = "paper03-reference-audit/1.0"
API = "https://api.crossref.org/works"
TIMEOUT = 20
MAX_WORKERS = 4
MAX_ATTEMPTS = 4

ACCEPTED = ("verified", "partial", "found_by_search")

# Tokens skipped when picking the "first significant title word" for a BibTeX key.
STOPWORDS = {
    "a", "an", "the", "of", "on", "in", "and", "or", "for", "to", "with", "from",
    "at", "by", "as", "is", "are", "be", "into", "under", "over", "toward", "towards",
}


# --------------------------------------------------------------------------------------
# Text folding / normalisation
# --------------------------------------------------------------------------------------

# Turkish letters are folded *before* NFKD, because NFKD does not decompose them
# (dotless i, s-cedilla, g-breve are precomposed letters, not base + combining mark).
_TR_FOLD = str.maketrans(
    {
        "ı": "i", "İ": "I", "ş": "s", "Ş": "S", "ğ": "g", "Ğ": "G",
        "ü": "u", "Ü": "U", "ö": "o", "Ö": "O", "ç": "c", "Ç": "C",
        "â": "a", "Â": "A", "î": "i", "Î": "I", "û": "u", "Û": "U",
        "ß": "ss", "ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "ł": "l", "Ł": "L",
    }
)


def fold(text: str) -> str:
    """Strip Turkish and general diacritics; return a plain ASCII string."""
    if text is None:
        return ""
    out = text.translate(_TR_FOLD)
    out = unicodedata.normalize("NFKD", out)
    return "".join(ch for ch in out if not unicodedata.combining(ch))


def norm_text(text: str) -> str:
    """Lower-case, markup-free, punctuation-free token string used for comparisons."""
    if not text:
        return ""
    s = html.unescape(text)                 # Crossref deposits sometimes carry &amp;
    s = re.sub(r"<[^>]+>", " ", s)          # strip XML/HTML markup
    s = fold(s).lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^0-9a-z]+", " ", s)
    return " ".join(s.split())


def title_tokens(text: str) -> set[str]:
    return set(norm_text(text).split())


def jaccard(a: str, b: str) -> float:
    ta, tb = title_tokens(a), title_tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def first_author_family(record: dict[str, Any] | None) -> str:
    """Family name of the first author of a Crossref record ('' when absent)."""
    if not record:
        return ""
    authors = record.get("author") or []
    if not authors:
        return fold(record.get("publisher", "") or "")
    first = authors[0]
    return first.get("family") or first.get("name") or ""


def crossref_year(record: dict[str, Any]) -> int | None:
    for key in ("issued", "published-print", "published-online", "created"):
        parts = (record.get(key) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None


def pick_container(record: dict[str, Any], draft_journal: str = "") -> str:
    """Choose one container from the (sometimes multi-valued) Crossref field.

    Book chapters are deposited with the series first and the book title second, so the entry
    that agrees with the draft is preferred; otherwise the last one is the book title.
    """
    containers = [strip_markup(c) for c in (record.get("container-title") or [])]
    containers = [c for c in containers if c]
    if not containers:
        return ""
    if draft_journal:
        for c in containers:
            if container_matches(draft_journal, c):
                return c
    if len(containers) > 1 and record.get("type") in ("book-chapter", "proceedings-article"):
        return containers[-1]
    return containers[0]


def container_matches(draft_journal: str, cr_container: str) -> bool:
    d, c = norm_text(draft_journal), norm_text(cr_container)
    if not d or not c:
        return True  # not applicable: nothing to contradict
    return f" {d} " in f" {c} " or f" {c} " in f" {d} "


# --------------------------------------------------------------------------------------
# Crossref access with an on-disk cache
# --------------------------------------------------------------------------------------

_print_lock = threading.Lock()


def _log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def _cache_name(kind: str, identifier: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", identifier)
    if len(safe) > 90 or not safe:
        safe = "h" + hashlib.sha1(identifier.encode("utf-8")).hexdigest()[:24]
    return f"{kind}_{safe}.json"


class Crossref:
    """Polite, cached Crossref client (cache hit -> no request at all)."""

    def __init__(self, cache_dir: Path, refresh: bool = False) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.refresh = refresh
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        self.verify = certifi.where()  # the machine's configured bundle path does not exist
        self.requests_made = 0
        self._lock = threading.Lock()

    # -- cache ---------------------------------------------------------------------
    def _read_cache(self, path: Path) -> dict[str, Any] | None:
        if self.refresh or not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def _write_cache(self, path: Path, payload: dict[str, Any]) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    # -- requests ------------------------------------------------------------------
    def _get(self, url: str, params: dict[str, Any] | None, cache_path: Path) -> dict[str, Any]:
        cached = self._read_cache(cache_path)
        if cached is not None:
            return cached

        last_error = ""
        for attempt in range(MAX_ATTEMPTS):
            try:
                with self._lock:
                    self.requests_made += 1
                resp = self.session.get(url, params=params, timeout=TIMEOUT, verify=self.verify)
                if resp.status_code == 200:
                    payload = {"status": 200, "body": resp.json(), "url": resp.url}
                    self._write_cache(cache_path, payload)
                    return payload
                if resp.status_code == 404:
                    payload = {"status": 404, "body": None, "url": resp.url}
                    self._write_cache(cache_path, payload)
                    return payload
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_error = f"HTTP {resp.status_code}"
                    time.sleep(2.0 ** attempt)
                    continue
                payload = {"status": resp.status_code, "body": None, "url": resp.url}
                self._write_cache(cache_path, payload)
                return payload
            except (requests.RequestException, ValueError) as exc:  # includes timeouts
                last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(2.0 ** attempt)
        _log(f"  ! request failed after {MAX_ATTEMPTS} attempts: {last_error}")
        return {"status": 0, "body": None, "url": url, "error": last_error}

    # -- public API ----------------------------------------------------------------
    def work_by_doi(self, doi: str) -> dict[str, Any]:
        doi = doi.strip()
        url = f"{API}/{requests.utils.quote(doi, safe='')}"
        return self._get(url, None, self.cache_dir / _cache_name("doi", doi.lower()))

    def search(self, query: str, rows: int = 5) -> dict[str, Any]:
        params = {"query.bibliographic": query, "rows": rows}
        key = f"{query}|{rows}"
        return self._get(API, params, self.cache_dir / _cache_name("search", key))


# --------------------------------------------------------------------------------------
# Parsing section B.6
# --------------------------------------------------------------------------------------

YEAR_RE = re.compile(r"\((\d{4})([a-z])?\)")
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+")


@dataclass
class DraftItem:
    part: int
    key_hint: str
    raw_line: str
    raw_first_author: str
    raw_year: int | None
    raw_title: str
    raw_journal: str
    raw_doi: str
    # filled in later
    status: str = ""
    title_similarity: float = 0.0
    cr_doi: str = ""
    cr_year: int | None = None
    cr_first_author: str = ""
    cr_container: str = ""
    flags: list[str] = field(default_factory=list)
    record: dict[str, Any] | None = None
    note: str = ""            # human-readable reason for the audit
    hint_doi: str = ""        # Part 2 only


def clean_doi(text: str) -> str:
    """Trim trailing punctuation that the sentence carries, not the DOI."""
    doi = text
    while doi and doi[-1] in ".,;":
        doi = doi[:-1]
    while doi.endswith(")") and doi.count("(") < doi.count(")"):
        doi = doi[:-1]
    return doi


_TYPO = str.maketrans({"\u2010": "-", "\u2011": "-", "\u00ad": "", "\u00a0": " "})


def strip_markup(text: str) -> str:
    """Drop markup and entities, fold typographic hyphens; keep UTF-8 diacritics."""
    s = re.sub(r"<[^>]+>", "", text)
    s = html.unescape(s).translate(_TYPO)
    return " ".join(s.split())


def parse_draft_item(raw: str) -> tuple[str, int | None, str, str, str]:
    """Split one author-date line into (first author, year, title, journal, doi).

    The draft format is: ``Family, I., & Family, I. (2025). Title. *Journal, 12*(3), 100-110.
    https://doi.org/...``. Book chapters insert ``In E. Editor (Eds.), *Book* (pp. 1-2).`` between
    title and container, so the title is cut at ``. In ``.
    """
    m = YEAR_RE.search(raw)
    year: int | None = None
    head, rest = raw, raw
    if m:
        year = int(m.group(1))
        head = raw[: m.start()]
        rest = raw[m.end():]
    rest = re.sub(r"^[\.\s]+", "", rest)

    first_author = head.split(",")[0].strip().strip("&").strip()

    # Title = text before the first italic run; fall back to the italic run itself when the
    # item opens with the container (organisational reports).
    star = rest.find("*")
    if star >= 0:
        title = rest[:star]
    else:
        title = rest
    book_split = re.split(r"\.\s+In\s+", title, maxsplit=1)
    title = book_split[0]
    title = title.strip().rstrip(".").strip()
    if not title and star >= 0:
        close = rest.find("*", star + 1)
        title = rest[star + 1: close].strip() if close > 0 else ""

    journal = ""
    if star >= 0 and star > 0:  # an item that opens with the italic run has no italic container
        close = rest.find("*", star + 1)
        if close > star:
            italic = rest[star + 1: close]
            journal = italic.split(",")[0].strip().rstrip(".")

    doi = ""
    dm = DOI_RE.search(raw)
    if dm:
        doi = clean_doi(dm.group(0))

    return first_author, year, title, journal, doi


def extract_draft_items(md_path: Path) -> list[DraftItem]:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith("## B.6 References"))
    except StopIteration:  # pragma: no cover - the draft always has the section
        raise SystemExit("Section '## B.6 References' not found in the draft.")
    try:
        end = next(i for i, line in enumerate(lines) if line.startswith("# BÖLÜM C"))
    except StopIteration:
        end = len(lines)

    items: list[DraftItem] = []
    for line in lines[start:end]:
        stripped = line.strip()
        if not stripped.startswith("- "):
            continue
        raw = stripped[2:].strip()
        if "Metinde atıf yapılan" in raw:   # free-text paragraph, not a list item
            continue
        first_author, year, title, journal, doi = parse_draft_item(raw)
        items.append(
            DraftItem(
                part=1,
                key_hint="",
                raw_line=raw,
                raw_first_author=first_author,
                raw_year=year,
                raw_title=title,
                raw_journal=journal,
                raw_doi=doi,
            )
        )

    # key_hint from the draft itself: family + year + first significant title word.
    seen: dict[str, int] = {}
    for item in items:
        base = key_stem(item.raw_first_author, item.raw_year, item.raw_title)
        seen[base] = seen.get(base, 0) + 1
        item.key_hint = base
    counts: dict[str, int] = {}
    for item in items:
        if seen[item.key_hint] > 1:
            counts[item.key_hint] = counts.get(item.key_hint, -1) + 1
            item.key_hint = f"{item.key_hint}{chr(ord('a') + counts[item.key_hint])}"
    return items


# --------------------------------------------------------------------------------------
# Part 2 - methodological references the draft only names in prose
# --------------------------------------------------------------------------------------

PART2 = [
    ("benjamini1995", "Benjamini", 1995,
     "Controlling the false discovery rate: a practical and powerful approach to multiple testing",
     "10.1111/j.2517-6161.1995.tb02031.x"),
    ("cohen1960", "Cohen", 1960,
     "A coefficient of agreement for nominal scales",
     "10.1177/001316446002000104"),
    ("cliff1993", "Cliff", 1993,
     "Dominance statistics: ordinal analyses to answer ordinal questions",
     "10.1037/0033-2909.114.3.494"),
    ("rezaei2015", "Rezaei", 2015,
     "Best-worst multi-criteria decision-making method",
     "10.1016/j.omega.2014.11.009"),
    ("diakoulaki1995", "Diakoulaki", 1995,
     "Determining objective weights in multiple criteria problems: the CRITIC method",
     "10.1016/0305-0548(94)00059-H"),
    ("saaty1987", "Saaty", 1987,
     "The analytic hierarchy process - what it is and how it is used",
     "10.1016/0270-0255(87)90473-8"),
    ("kendall1938", "Kendall", 1938,
     "A new measure of rank correlation",
     "10.1093/biomet/30.1-2.81"),
    ("hillier2012", "Hillier", 2012,
     "Normalising least angle choice in Depthmap - and how it opens up new perspectives on the "
     "global and local analysis of city space",
     ""),
    ("crucitti2006", "Crucitti", 2006,
     "Centrality measures in spatial networks of urban streets",
     ""),
    ("cova1997", "Cova", 1997,
     "Modelling community evacuation vulnerability using GIS",
     ""),
    ("freeman1977", "Freeman", 1977,
     "A set of measures of centrality based on betweenness",
     ""),
    ("kunsch1989", "Kunsch", 1989,
     "The jackknife and the bootstrap for general stationary observations",
     ""),
]


def part2_items() -> list[DraftItem]:
    out: list[DraftItem] = []
    for key_hint, author, year, title, hint in PART2:
        out.append(
            DraftItem(
                part=2,
                key_hint=key_hint,
                raw_line="",
                raw_first_author=author,
                raw_year=year,
                raw_title=title,
                raw_journal="",
                raw_doi="",
                hint_doi=hint,
            )
        )
    return out


# --------------------------------------------------------------------------------------
# Verdicts
# --------------------------------------------------------------------------------------

def assess(item: DraftItem, record: dict[str, Any]) -> None:
    """Fill similarity/DOI/year/author/container fields from a Crossref record."""
    title = (record.get("title") or [""])[0]
    item.title_similarity = jaccard(item.raw_title, title)
    item.cr_doi = (record.get("DOI") or "").lower()
    item.cr_year = crossref_year(record)
    item.cr_first_author = first_author_family(record)
    item.cr_container = pick_container(record, item.raw_journal)
    item.record = record
    if not (record.get("author") or []):
        # Some deposits (notably IEEE) carry no author array at all; the first-author
        # test can then not hold, and the record is reported, not silently accepted.
        item.flags.append("crossref_author_missing")
        item.cr_first_author = ""


def author_match(item: DraftItem) -> bool:
    return norm_text(item.raw_first_author) == norm_text(item.cr_first_author) and bool(
        norm_text(item.raw_first_author)
    )


def year_delta(item: DraftItem) -> int | None:
    if item.raw_year is None or item.cr_year is None:
        return None
    return item.cr_year - item.raw_year


def verify_part1(items: list[DraftItem], client: Crossref) -> None:
    doi_items = [i for i in items if i.raw_doi]
    other = [i for i in items if not i.raw_doi]

    def by_doi(item: DraftItem) -> None:
        payload = client.work_by_doi(item.raw_doi)
        if payload["status"] == 404:
            item.status = "unresolved"
            item.flags.append("doi_not_found")
            item.note = f"Crossref returns 404 for DOI {item.raw_doi}"
            return
        if payload["status"] != 200 or not payload.get("body"):
            item.status = "unresolved"
            item.flags.append(f"http_{payload['status']}")
            item.note = (
                f"request failed (HTTP {payload['status']}"
                + (f": {payload.get('error')}" if payload.get("error") else "")
                + ")"
            )
            return
        assess(item, payload["body"]["message"])
        sim = item.title_similarity
        amatch = author_match(item)
        delta = year_delta(item)
        is_chapter = (item.record or {}).get("type") in ("book-chapter", "proceedings-article")
        cok = True if is_chapter else container_matches(item.raw_journal, item.cr_container)

        if sim < 0.80:
            item.status = "mismatch"
            item.flags.append("title_mismatch")
            item.note = f"title similarity {sim:.2f} < 0.80 (Crossref: '{item.record.get('title', [''])[0]}')"
        elif not amatch:
            item.status = "mismatch"
            item.flags.append("author_mismatch")
            if not item.cr_first_author:
                item.note = (
                    "Crossref record carries no author array, so the first-author test cannot "
                    "hold; title, year and container do agree - verify by hand if the entry is "
                    "needed"
                )
            else:
                item.note = (
                    f"first author '{item.raw_first_author}' != Crossref '{item.cr_first_author}'"
                )
        elif delta is None:
            item.status = "mismatch"
            item.flags.append("no_crossref_year")
            item.note = "Crossref record carries no issued year"
        elif delta == 0 and cok:
            item.status = "verified"
            item.note = "title, first author, year and container all agree"
        elif delta == 0 and not cok:
            item.status = "partial"
            item.flags.append("container_mismatch")
            item.note = (
                f"container '{item.cr_container}' does not contain draft journal "
                f"'{item.raw_journal}'"
            )
        elif abs(delta) == 1 and cok:
            item.status = "partial"
            item.flags.append("year_off_by_one")
            item.note = f"Crossref year {item.cr_year} vs draft {item.raw_year} (off by one)"
        elif abs(delta) == 1 and not cok:
            item.status = "partial"
            item.flags.append("year_off_by_one")
            item.flags.append("container_mismatch")
            item.note = (
                f"Crossref year {item.cr_year} vs draft {item.raw_year} (off by one) and "
                f"container '{item.cr_container}' != '{item.raw_journal}'"
            )
        else:
            item.status = "mismatch"
            item.flags.append("year_mismatch")
            item.note = f"Crossref year {item.cr_year} vs draft {item.raw_year}"
        if is_chapter:
            item.flags.append("container_not_applicable")

    def by_search(item: DraftItem) -> None:
        query = f"{item.raw_first_author} {item.raw_year or ''} {item.raw_title}".strip()
        payload = client.search(query)
        if payload["status"] != 200 or not payload.get("body"):
            item.status = "unverified"
            item.flags.append(f"search_http_{payload['status']}")
            item.note = "bibliographic search did not return a usable response"
            return
        candidates = (payload["body"].get("message") or {}).get("items") or []
        if not candidates:
            item.status = "unverified"
            item.flags.append("no_search_hit")
            item.note = "bibliographic search returned no hit"
            return
        best = candidates[0]
        assess(item, best)
        # The accepted hit is only the top hit; similarity is re-measured against it.
        item.title_similarity = jaccard(item.raw_title, (best.get("title") or [""])[0])
        sim = item.title_similarity
        delta = year_delta(item)
        if sim >= 0.90 and author_match(item) and delta is not None and abs(delta) <= 1:
            item.status = "found_by_search"
            item.flags.append("no_doi_in_draft")
            if delta != 0:
                item.flags.append("year_off_by_one")
            item.note = "recovered from a Crossref bibliographic search (top hit)"
        else:
            item.status = "unverified"
            item.flags.append("no_doi_in_draft")
            item.note = (
                f"top hit rejected: similarity {sim:.2f}, Crossref first author "
                f"'{item.cr_first_author}', year {item.cr_year}"
            )

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        list(pool.map(by_doi, doi_items))
        list(pool.map(by_search, other))


def verify_part2(items: list[DraftItem], client: Crossref) -> None:
    def run(item: DraftItem) -> None:
        payload = client.search(f"{item.raw_first_author} {item.raw_year} {item.raw_title}")
        candidates = []
        if payload["status"] == 200 and payload.get("body"):
            candidates = (payload["body"].get("message") or {}).get("items") or []

        def accept(record: dict[str, Any]) -> bool:
            assess(item, record)
            sim = jaccard(item.raw_title, (record.get("title") or [""])[0])
            delta = year_delta(item)
            return sim >= 0.90 and author_match(item) and delta is not None and abs(delta) <= 1

        if candidates and accept(candidates[0]):
            item.status = "found_by_search"
            if item.raw_year is not None and item.cr_year is not None and item.cr_year != item.raw_year:
                item.flags.append("year_off_by_one")
            item.note = "verified through Crossref title search (top hit)"
        elif item.hint_doi and (h := client.work_by_doi(item.hint_doi))["status"] == 200 and accept(
            h["body"]["message"]
        ):
            # The hint DOI is a suggestion, never a fact: it is only used when the record
            # it resolves to passes exactly the same agreement test as a search hit.
            item.status = "found_by_search"
            item.flags.append("via_hint_doi")
            if item.raw_year is not None and item.cr_year is not None and item.cr_year != item.raw_year:
                item.flags.append("year_off_by_one")
            item.note = "hint DOI resolves to a Crossref record that agrees with the intended citation"
        else:
            item.status = "unverified"
            if candidates:
                sim = jaccard(item.raw_title, (candidates[0].get("title") or [""])[0])
                item.flags.append("top_hit_rejected")
                item.note = (
                    f"top hit rejected: similarity {sim:.2f}, Crossref first author "
                    f"'{item.cr_first_author}', year {item.cr_year}"
                )
            else:
                item.flags.append("no_search_hit")
                item.note = "bibliographic search returned no hit"
            if item.hint_doi:
                item.flags.append("hint_doi_not_used")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        list(pool.map(run, items))


# --------------------------------------------------------------------------------------
# BibTeX
# --------------------------------------------------------------------------------------

_SPECIAL = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#"}

_BIB_TYPE = {
    "journal-article": "article",
    "book-chapter": "incollection",
    "proceedings-article": "inproceedings",
    "book": "book",
    "monograph": "book",
    "edited-book": "book",
}


def esc_bib(text: str) -> str:
    """Escape BibTeX specials; leave existing escapes and UTF-8 diacritics alone."""
    out = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            out.append(text[i: i + 2])
            i += 2
            continue
        out.append(_SPECIAL.get(ch, ch))
        i += 1
    return "".join(out)


def brace_caps(text: str) -> str:
    """Protect all-caps tokens (GIS, CRITIC, AHP, MCDM...) the way Crossref spells them.

    Hyphenated compounds are handled part by part, so ``GIS-based`` becomes ``{GIS}-based``.
    Nothing is braced that Crossref does not itself print in capitals.
    """
    out = []
    for token in text.split():
        bare = token.strip(",.;:!?()[]{}\"'")
        if not bare:
            out.append(token)
            continue
        parts = bare.split("-")
        braced = [
            "{" + part + "}"
            if len(part) >= 2 and part.isupper() and part.isalpha()
            else part
            for part in parts
        ]
        new_bare = "-".join(braced)
        if new_bare != bare:
            token = token.replace(bare, new_bare, 1)
        out.append(token)
    return " ".join(out)


def bib_title(record: dict[str, Any]) -> str:
    raw = strip_markup((record.get("title") or [""])[0]).rstrip()
    while raw.endswith("."):   # some deposits terminate the title with a period
        raw = raw[:-1].rstrip()
    return brace_caps(esc_bib(raw))


def bib_authors(record: dict[str, Any]) -> str:
    names = []
    for author in record.get("author") or []:
        family = author.get("family")
        given = author.get("given")
        if family and given:
            names.append(f"{family}, {given}")
        elif family:
            names.append(family)
        elif author.get("name"):
            names.append("{" + author["name"] + "}")
    return " and ".join(names)


def bib_container(record: dict[str, Any], entry_type: str, draft_journal: str = "") -> tuple[str, str]:
    container = pick_container(record, draft_journal)
    if not container:
        return "", ""
    field = "journal" if entry_type == "article" else "booktitle"
    return field, esc_bib(container)


def key_stem(family: str, year: int | None, title: str) -> str:
    fam = re.sub(r"[^a-z]", "", fold(family).lower())
    yr = str(year) if year else ""
    word = ""
    for token in norm_text(title).split():
        if token not in STOPWORDS and not token.isdigit():
            word = token
            break
    return f"{fam}{yr}{word}"


def assign_bib_keys(items: list[DraftItem]) -> dict[int, str]:
    """<family><year><word>, a/b suffixes when the stem repeats (Crossref data only).

    The mapping is keyed by `id(item)`: it is an in-run handle only, never written out.
    """
    stems: list[str] = []
    for item in items:
        record = item.record or {}
        stems.append(key_stem(item.cr_first_author, item.cr_year, (record.get("title") or [""])[0]))
    counts: dict[str, int] = {}
    for stem in stems:
        counts[stem] = counts.get(stem, 0) + 1
    keys: dict[int, str] = {}
    running: dict[str, int] = {}
    for idx, stem in enumerate(stems):
        if counts[stem] == 1:
            keys[id(items[idx])] = stem
        else:
            running[stem] = running.get(stem, -1) + 1
            keys[id(items[idx])] = f"{stem}{chr(ord('a') + running[stem])}"
    return keys


def build_entry(key: str, item: DraftItem) -> str:
    record = item.record or {}
    cr_type = record.get("type", "")
    entry_type = _BIB_TYPE.get(cr_type, "misc")

    fields: list[tuple[str, str]] = []
    authors = bib_authors(record)
    if authors:
        fields.append(("author", esc_bib(authors)))
    title = bib_title(record)
    if title:
        fields.append(("title", title))

    if entry_type in ("article", "incollection", "inproceedings"):
        field_name, container = bib_container(record, entry_type, item.raw_journal)
        if container:
            fields.append((field_name, container))

    volume = strip_markup(str(record.get("volume", "") or ""))
    if volume:
        fields.append(("volume", esc_bib(volume)))
    issue = strip_markup(str(record.get("issue", "") or ""))
    if issue:
        fields.append(("number", esc_bib(issue)))
    pages = strip_markup(str(record.get("page", "") or record.get("article-number", "") or ""))
    if pages:
        fields.append(("pages", esc_bib(pages.replace("–", "-"))))

    year = crossref_year(record)
    if year:
        fields.append(("year", str(year)))

    if entry_type in ("book", "incollection"):
        publisher = strip_markup(str(record.get("publisher", "") or ""))
        if publisher:
            fields.append(("publisher", esc_bib(publisher)))

    doi = (record.get("DOI") or "").lower()
    if doi:
        fields.append(("doi", doi))
    fields.append(("keywords", item.status))

    width = max(len(name) for name, _ in fields)
    body = ",\n".join(f"  {name.ljust(width)} = {{{value}}}" for name, value in fields)
    return f"@{entry_type}{{{key},\n{body}\n}}\n"


def write_bib(items: list[DraftItem], keys: dict[int, str]) -> int:
    header = (
        "% refs.bib - generated by scripts/verify_references.py from Crossref records.\n"
        "% Do not edit by hand: re-run the script instead. Entries limited to statuses\n"
        "% verified / partial / found_by_search; the 'keywords' field carries the status.\n"
        "% Method: scripts/verify_references.py; audit: docs/ref_audit.md.\n"
    )
    chunks = [header]
    for item in items:
        chunks.append(build_entry(keys[id(item)], item))
    BIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    BIB_PATH.write_text("\n".join(chunks), encoding="utf-8", newline="\n")
    return len(items)


def short_title(title: str, limit: int = 62) -> str:
    clean = strip_markup(title)
    if len(clean) <= limit:
        return clean
    cut = clean[:limit].rsplit(" ", 1)[0]
    return cut + "..."


def write_keys_tex(items: list[DraftItem], keys: dict[int, str],
                   n_duplicates: int = 0) -> None:
    counts = ", ".join(f"{s}={sum(1 for i in items if i.status == s)}" for s in ACCEPTED)
    lines = [
        "% citation_keys.tex - generated by scripts/verify_references.py; do not edit by hand.",
        f"% {len(items)} entries written to refs.bib: {counts}",
        f"% {n_duplicates} further accepted row(s) are duplicate Crossref DOIs and are not repeated.",
        "% key | status | first author year | short title",
        "",
    ]
    for item in items:
        title = (item.record or {}).get("title") or [""]
        author = strip_markup(item.cr_first_author) or item.cr_first_author
        lines.append(
            f"% {keys[id(item)]} | {item.status} | {author} {item.cr_year} | {short_title(title[0])}"
        )
    KEYS_TEX.parent.mkdir(parents=True, exist_ok=True)
    KEYS_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------------------
# Tabular + JSON outputs
# --------------------------------------------------------------------------------------

CSV_COLUMNS = [
    "key_hint", "raw_first_author", "raw_year", "raw_title", "raw_doi", "status",
    "title_similarity", "crossref_doi", "crossref_year", "crossref_first_author",
    "crossref_container", "flags",
]


def write_csv(items: list[DraftItem]) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for item in items:
            writer.writerow(
                {
                    "key_hint": item.key_hint,
                    "raw_first_author": item.raw_first_author,
                    "raw_year": item.raw_year if item.raw_year is not None else "",
                    "raw_title": item.raw_title,
                    "raw_doi": item.raw_doi,
                    "status": item.status,
                    "title_similarity": f"{item.title_similarity:.3f}",
                    "crossref_doi": item.cr_doi,
                    "crossref_year": item.cr_year if item.cr_year is not None else "",
                    "crossref_first_author": item.cr_first_author,
                    "crossref_container": item.cr_container,
                    "flags": ";".join(dict.fromkeys(item.flags)),
                }
            )


def write_json(items: list[DraftItem], n_in_bib: int) -> dict[str, Any]:
    counts = {s: sum(1 for i in items if i.status == s) for s in
              ("verified", "partial", "found_by_search", "mismatch", "unresolved", "unverified")}
    payload = {
        "ref_n_listed": sum(1 for i in items if i.part == 1),
        "ref_n_verified": counts["verified"],
        "ref_n_partial": counts["partial"],
        "ref_n_found_by_search": counts["found_by_search"],
        "ref_n_mismatch": counts["mismatch"],
        "ref_n_unresolved": counts["unresolved"],
        "ref_n_unverified": counts["unverified"],
        "ref_n_in_bib": n_in_bib,
        "ref_check_date": date.today().isoformat(),
    }
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return payload


# --------------------------------------------------------------------------------------
# Audit document
# --------------------------------------------------------------------------------------

INTRO = """# Reference audit (T06) - Crossref verification of section B.6

Generated by `scripts/verify_references.py`. Every verdict below comes from a live Crossref REST
API response cached under `outputs/crossref_cache/`; no bibliographic field in `refs.bib` was
taken from the draft text or from memory.

**Acceptance rule.** A DOI is `verified` only when the Crossref title similarity (token Jaccard,
lower-cased, markup and punctuation stripped) is >= 0.80, the Crossref `issued` year equals the
draft year, the folded first-author family name agrees, and the Crossref container title contains
the draft journal name or vice versa (skipped for book chapters and proceedings). `partial` means
title and author agree but the year is off by one (`year_off_by_one`, online-first vs issue) or
the container title fails. Anything else is `mismatch`; a 404 is `unresolved`; a draft entry
without a DOI that cannot be recovered is `unverified`. Items without a DOI are accepted only if
a bibliographic search returns a top hit with similarity >= 0.90, matching first author and year
+/-1.

Only `verified`, `partial` and `found_by_search` entries reach `manuscript/src/refs.bib`.
`partial` entries carry `keywords = {partial}` and must not be used for claims the architect
marks as strong.

In `outputs/tables/reference_verification.csv` the `crossref_*` columns always describe the
Crossref record that was examined, including top hits that were then *rejected*; the `status`,
`flags` and the reasons below say whether that record was accepted.

`key_hint` is built from the **draft** text (family + year + first significant title word) and is
only a label for the row. The keys in `refs.bib` are built from **Crossref** values, so the two can
differ where the draft is wrong: `chang2014disaster` becomes `chang2013disaster`, because Crossref
`issued` is 2013 (see section 3).

## 1. Counts

@@COUNTS@@

## 2. Items that must NOT be cited

@@BLOCKED@@

## 3. Partial entries (citable, with the flag attached)

@@PARTIALS@@

## 4. Ambiguities and choices

1. **TLS trust store.** The interpreter's configured CA bundle points to a non-existent
   PostgreSQL path (`C:\\Program Files\\PostgreSQL\\16\\ssl\\certs\\ca-bundle.crt`), so the client
   pins `certifi` explicitly. No e-mail address is sent to Crossref; the `User-Agent` is
   `paper03-reference-audit/1.0`, at most 4 requests run concurrently, timeout 20 s, and
   429/5xx responses are retried with exponential back-off.
2. **Part 2 hint DOIs.** The specification calls the hint DOIs "suggestions, not facts". Each
   Part 2 item is first resolved by title search; the hint DOI is fetched only as a fallback when
   the search is inconclusive, and it is accepted only if the record it resolves to passes the
   same agreement test (similarity >= 0.90, first author, year +/-1). Such rows would carry the
   flag `via_hint_doi`. **In this run the fallback was never needed**; every accepted Part 2 row
   comes from the title search. One hint differs from the record actually used: Kendall (1938)
   resolves to the JSTOR deposit `10.2307/2332226` (Biometrika 30(1/2), 81) instead of
   `10.1093/biomet/30.1-2.81`; the Crossref record is complete and is the one written to
   `refs.bib`.
3. **Key suffix scheme.** `<family><year><first significant title word>` is built from Crossref
   data (never from the draft). Stop words `a, an, the, of, on, in, and, or, for, to, with,
   from, at, by, as, is, are, be, into, under, over, toward, towards` are skipped. When one stem
   occurs more than once, *all* members of that group receive a suffix (`a`, `b`, ...) in sheet
   order, so the assignment does not depend on which entry happens to be written first.
4. **Page field.** `page` and, when absent, `article-number` both populate `pages`, as the
   specification lists them as alternatives for one field. No `articleno`/`eid` field is invented.
5. **DOI punctuation.** Trailing `.`, `,`, `;` and unbalanced `)` are trimmed from the DOI parsed
   out of the draft line; balanced parentheses (as in `10.1061/(ASCE)IS...`) are preserved.
6. **Book chapters.** For `book-chapter` records the draft's italic run is the book title, not a
   journal, so the container test is not applied (`container_not_applicable`). The Crossref
   `container-title` is still written to `booktitle`.
7. **Compound list item.** The line that begins `- UNDRR (2017)` carries two distinct documents
   (the UNDRR terminology and Directive (EU) 2022/2557). It is parsed as **one** item, keyed on
   the UNDRR report; the EU directive is legislation with no Crossref record and is therefore not
   separately verified. If the manuscript needs that directive it must be verified by hand.
8. **`raw_line`.** The CSV schema is fixed by the specification, so the verbatim draft lines are
   recorded in Appendix A below instead of an extra column.
9. **BibTeX escaping.** Only `& % _ #` are escaped in text fields; UTF-8 diacritics are kept as
   UTF-8 (the template is compiled with XeLaTeX). All-caps tokens in a Crossref title (GIS,
   CRITIC, AHP, MCDM) are wrapped in braces; no other case protection is added, and no field
   that Crossref does not provide (abstract, note, url) is introduced. DOIs are written unescaped
   so that `hyperref` can resolve them.
10. **No Crossref author.** One draft DOI (Rinaldi et al. 2001, `10.1109/37.969131`) resolves to a
    Crossref record that carries **no** `author` array at all (an IEEE deposit limitation, not a
    wrong DOI). The first-author test therefore cannot hold, the row is `mismatch` with the flag
    `crossref_author_missing`, and it is kept out of `refs.bib`: writing an author list there would
    mean copying it from the draft, which the integrity rule forbids. Title, volume, issue, pages
    and year of that record all agree, so the entry can be re-admitted after a manual check of the
    publisher page. No other record in this run lacks authors.
11. **Duplicate works across the two parts.** Part 2 repeats two works that the draft already lists
    without a DOI (Cova & Church 1997; Crucitti et al. 2006). Both routes resolve to the same
    Crossref DOI, so the later row keeps status `found_by_search` plus the flag
    `duplicate_of_part1` in the CSV but is written to `refs.bib` only once. `ref_n_in_bib` is
    therefore smaller than the sum of the accepted statuses.
12. **Rejected search hits are reported, not retried.** When the top hit fails the agreement test the
    item is `unverified`; the script does not walk down the result list looking for a better match,
    because that would turn the search into a confirmation exercise. Two works fail this way and
    genuinely have no Crossref record (checked with shorter queries): Hillier, Yang & Turner (2012,
    *Journal of Space Syntax*) and the UNDRR (2017) terminology.
"""


def write_audit(items: list[DraftItem], payload: dict[str, Any], keys: dict[int, str],
                n_requests: int) -> None:
    order = ["verified", "partial", "found_by_search", "mismatch", "unresolved", "unverified"]
    counts = {s: sum(1 for i in items if i.status == s) for s in order}
    n_part1 = sum(1 for i in items if i.part == 1)
    n_part2 = sum(1 for i in items if i.part == 2)

    counts_table = [
        "| status | Part 1 (draft list) | Part 2 (methodological) | total |",
        "|---|---:|---:|---:|",
    ]
    for status in order:
        p1 = sum(1 for i in items if i.part == 1 and i.status == status)
        p2 = sum(1 for i in items if i.part == 2 and i.status == status)
        counts_table.append(f"| `{status}` | {p1} | {p2} | {counts[status]} |")
    counts_table.append(f"| **total** | **{n_part1}** | **{n_part2}** | **{len(items)}** |")
    counts_table.append("")
    n_accepted = sum(1 for i in items if i.status in ACCEPTED)
    counts_table.append(
        f"Draft list items: {n_part1}. Part 2 items: {n_part2}. Accepted rows: {n_accepted}; "
        f"entries written to `refs.bib`: {payload['ref_n_in_bib']} (the difference is duplicate "
        f"DOIs, see note 11). Check date: {payload['ref_check_date']}. Crossref requests issued "
        f"in this run: {n_requests} - zero means every response came from "
        f"`outputs/crossref_cache/`; use `--refresh` to re-query."
    )

    blocked: list[str] = []
    for status, label in (
        ("mismatch", "Mismatch"),
        ("unresolved", "Unresolved"),
        ("unverified", "Unverified"),
    ):
        rows = [i for i in items if i.status == status]
        blocked.append(f"### {label} ({len(rows)})")
        blocked.append("")
        if not rows:
            blocked.append("None.")
            blocked.append("")
            continue
        for item in rows:
            where = "Part 1" if item.part == 1 else "Part 2"
            blocked.append(
                f"- `{item.key_hint}` ({where}) - {item.raw_first_author} ({item.raw_year}). "
                f"*{item.raw_title}*. Reason: {item.note}. "
                f"Flags: `{'`, `'.join(dict.fromkeys(item.flags))}`."
            )
        blocked.append("")

    partials: list[str] = []
    rows = [i for i in items if i.status == "partial"]
    if not rows:
        partials.append("None.")
    for item in items:
        if item.status != "partial":
            continue
        record = item.record or {}
        print_year = crossref_year({"published-print": record.get("published-print")}) or None
        extra = ""
        if print_year and print_year != item.cr_year:
            extra = (
                f" Crossref `issued` is {item.cr_year} but `published-print` is {print_year} "
                f"(volume/issue of the printed article); `refs.bib` uses the `issued` year as the "
                f"specification requires, so the author-date citation must follow it."
            )
        partials.append(
            f"- `{keys[id(item)]}` - {item.cr_first_author} ({item.cr_year}). "
            f"*{(record.get('title') or [''])[0]}*. "
            f"Flag(s): `{'`, `'.join(dict.fromkeys(item.flags))}`. {item.note}.{extra}"
        )
    partials.append("")

    appendix = [
        "## Appendix A - verbatim draft lines (Part 1)",
        "",
        "Recorded here because the CSV schema is fixed by the specification.",
        "",
        "| # | key_hint | status | raw line |",
        "|---:|---|---|---|",
    ]
    for idx, item in enumerate([i for i in items if i.part == 1], start=1):
        raw = item.raw_line.replace("|", "\\|")
        appendix.append(f"| {idx} | `{item.key_hint}` | `{item.status}` | {raw} |")
    appendix.append("")
    appendix.append("## Appendix B - Part 2 search strings")
    appendix.append("")
    appendix.append("| key_hint | status | query | top-hit DOI | similarity |")
    appendix.append("|---|---|---|---|---|")
    for item in [i for i in items if i.part == 2]:
        appendix.append(
            f"| `{item.key_hint}` | `{item.status}` | {item.raw_first_author} {item.raw_year} "
            f"{item.raw_title} | {item.cr_doi or '-'} | {item.title_similarity:.2f} |"
        )
    appendix.append("")

    text = (
        INTRO.replace("@@COUNTS@@", "\n".join(counts_table))
        .replace("@@BLOCKED@@", "\n".join(blocked))
        .replace("@@PARTIALS@@", "\n".join(partials))
    )
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(
        text + "\n" + "\n".join(appendix) + "\n", encoding="utf-8", newline="\n"
    )


# --------------------------------------------------------------------------------------
# Self-checks
# --------------------------------------------------------------------------------------

def self_check(items: list[DraftItem], accepted: list[DraftItem], keys: dict[int, str]) -> None:
    problems: list[str] = []
    bib_keys = [keys[id(i)] for i in accepted]
    if len(set(bib_keys)) != len(bib_keys):
        problems.append("duplicate BibTeX keys")
    for item, key in zip(accepted, bib_keys):
        record = item.record or {}
        if not (record.get("title") or []):
            problems.append(f"{key}: no title")
        if not bib_authors(record):
            problems.append(f"{key}: no author")
        if not crossref_year(record):
            problems.append(f"{key}: no year")
        if not (record.get("DOI") or ""):
            problems.append(f"{key}: no DOI")
    bib_text = BIB_PATH.read_text(encoding="utf-8") if BIB_PATH.exists() else ""
    csv_dois = {i.cr_doi.lower() for i in items if i.status in ACCEPTED}
    for doi in re.findall(r"doi\s*=\s*\{([^}]+)\}", bib_text):
        if doi.lower() not in csv_dois:
            problems.append(f"DOI {doi} in refs.bib without an accepted row in the CSV")
    for key in re.findall(r"^@\w+\{([^,]+),", bib_text, flags=re.M):
        if key not in bib_keys:
            problems.append(f"unexpected key in refs.bib: {key}")
    if problems:
        _log("SELF-CHECK FAILED:")
        for problem in problems:
            _log(f"  - {problem}")
        raise SystemExit(1)
    _log("Self-check passed: unique keys, title/author/year/DOI present, DOIs traceable to the CSV.")


def dedupe_accepted(items: list[DraftItem]) -> list[DraftItem]:
    """Keep one bib entry per Crossref DOI (Part 2 repeats two Part 1 items)."""
    seen: dict[str, DraftItem] = {}
    for item in items:
        if item.status not in ACCEPTED or not item.cr_doi:
            continue
        if item.cr_doi in seen:
            item.flags.append("duplicate_of_part1")
            item.note += (
                f"; the same Crossref DOI ({item.cr_doi}) is already carried by "
                f"'{seen[item.cr_doi].key_hint}', so only one entry is written"
            )
        else:
            seen[item.cr_doi] = item
    return [i for i in items if i.status in ACCEPTED and "duplicate_of_part1" not in i.flags]


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main() -> int:
    refresh = "--refresh" in sys.argv
    client = Crossref(CACHE_DIR, refresh=refresh)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    items = extract_draft_items(MANUSCRIPT)
    if not items:
        raise SystemExit("No reference list items were parsed from section B.6.")
    _log(f"Parsed {len(items)} reference list items from section B.6.")

    verify_part1(items, client)
    extra = part2_items()
    verify_part2(extra, client)
    items.extend(extra)

    accepted = dedupe_accepted(items)
    duplicates = sum(1 for i in items if "duplicate_of_part1" in i.flags)
    keys = assign_bib_keys(accepted)
    n_bib = write_bib(accepted, keys)
    write_keys_tex(accepted, keys, duplicates)
    write_csv(items)
    payload = write_json(items, n_bib)
    write_audit(items, payload, keys, client.requests_made)
    self_check(items, accepted, keys)

    _log("")
    _log("Final counts")
    _log("------------")
    for key, value in payload.items():
        _log(f"  {key:24s} {value}")
    _log("")
    _log("Not citable (mismatch / unresolved / unverified):")
    failed = [i for i in items if i.status not in ACCEPTED]
    if not failed:
        _log("  none")
    for item in failed:
        _log(f"  - [{item.status}] {item.key_hint}: {item.note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
