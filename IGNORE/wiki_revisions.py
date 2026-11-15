#!/usr/bin/env python3
"""
wiki_revisions.py - fetch and analyse a Wikipedia page's revision history
through the MediaWiki Action API. Drop-in replacement for wikirevparser.

Library use:
    from wiki_revisions import get_revision_history
    revs = get_revision_history("en", "Marie Curie")
    print(revs[0].to_dict())

CLI use:
    python wiki_revisions.py en "Marie Curie" -o marie_curie.json
    python wiki_revisions.py en "Marie Curie" -o marie_curie.csv

Requires: pip install requests mwparserfromhell
"""
from __future__ import annotations

import argparse
import csv
import difflib
import ipaddress
import itertools
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable, Iterator, Optional

import requests

# Wikimedia asks for a descriptive User-Agent with contact details. CHANGE THIS.
USER_AGENT = "wiki-revisions/1.0 oskarosw3@gmail.com"

# Local user groups counted as "mod". Add "rollbacker", "patroller", etc. if you want them.
# (Wikipedia has no formal "moderator" role; administrators = "sysop" are the closest.)
MOD_GROUPS = {"sysop", "bureaucrat", "checkuser", "oversight", "suppress", "interface-admin", "rollbacker", "patroller"}

# Change tags added by MediaWiki itself to edits that revert something.
REVERT_TAGS = {
    "mw-rollback": "rollback",
    "mw-undo": "undo",
    "mw-manual-revert": "manual",
}

# Temporary accounts (replace IP display on enwiki since Nov 2025), e.g. "~2025-01234-78"
TEMP_ACCOUNT_RE = re.compile(r"^~\d{4}-")
IMPLICIT_GROUPS = {"*", "user", "autoconfirmed"}

# Lift Wing (Wikimedia's ML platform). "revertrisk-multilingual" is the alternative model.
LIFTWING_URL = "https://api.wikimedia.org/service/lw/inference/v1/models/{model}:predict"
DEFAULT_RISK_MODEL = "revertrisk-language-agnostic"


# --------------------------------------------------------------------------- #
# API access
# --------------------------------------------------------------------------- #
class WikiAPIError(RuntimeError):
    pass


def _retry_delay(resp: requests.Response, attempt: int) -> float:
    try:
        return max(float(resp.headers["Retry-After"]), 1.0)
    except (KeyError, ValueError):
        return float(min(2 ** attempt, 60))


class WikiAPI:
    """Thin wrapper: one session, polite headers, retry on maxlag / 429 / 5xx."""

    def __init__(self, lang: str = "en", user_agent: str = USER_AGENT,
                 maxlag: int = 5, timeout: int = 60):
        self.url = f"https://{lang}.wikipedia.org/w/api.php"
        self.maxlag = maxlag
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = user_agent

    def get(self, **params) -> dict:
        params.update(format="json", formatversion=2, maxlag=self.maxlag)
        for attempt in range(8):
            resp = self.session.get(self.url, params=params, timeout=self.timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(_retry_delay(resp, attempt))
                continue
            resp.raise_for_status()
            data = resp.json()
            err = data.get("error")
            if err:
                if err.get("code") == "maxlag":
                    time.sleep(_retry_delay(resp, attempt))
                    continue
                raise WikiAPIError(f"{err.get('code')}: {err.get('info')}")
            return data
        raise WikiAPIError("giving up after repeated retries")


def iter_raw_revisions(api: WikiAPI, title: str, with_content: bool = True) -> Iterator[dict]:
    """Yield every revision of `title`, oldest first, following API continuation."""
    props = ["ids", "timestamp", "user", "userid", "comment", "size", "flags", "tags", "sha1"]
    if with_content:
        props.append("content")
    params = dict(
        action="query", prop="revisions", titles=title, redirects=1,
        rvprop="|".join(props), rvslots="main",
        rvlimit="max",      # 50/request with content (500 without)
        rvdir="newer",
    )
    while True:
        data = api.get(**params)
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing") or pages[0].get("invalid"):
            raise WikiAPIError(f"page not found: {title!r}")
        yield from pages[0].get("revisions", [])
        if "continue" not in data:
            return
        params.update(data["continue"])


# --------------------------------------------------------------------------- #
# Text diffing
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)


def _nonblank(lines: Iterable[str]) -> list[str]:
    return [l for l in lines if l.strip()]


def _word_diff(old: str, new: str) -> tuple[list[str], list[str]]:
    """Word-level diff of two small blocks -> (added fragments, removed fragments).
    If the blocks barely resemble each other, treat it as a plain replacement."""
    a, b = _TOKEN_RE.findall(old), _TOKEN_RE.findall(new)
    whole_lines = (_nonblank(new.splitlines()), _nonblank(old.splitlines()))
    if len(a) * len(b) > 2_000_000:          # huge rewrite: don't bother refining
        return whole_lines
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    words = lambda toks: sum(1 for t in toks if not t.isspace())
    matched = sum(words(a[m.a:m.a + m.size]) for m in sm.get_matching_blocks())
    if 2 * matched < 0.5 * (words(a) + words(b)):   # under ~50% of words shared
        return whole_lines
    added, removed = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "delete"):
            removed.append("".join(a[i1:i2]).strip())
        if tag in ("replace", "insert"):
            added.append("".join(b[j1:j2]).strip())
    return [x for x in added if x], [x for x in removed if x]


def diff_text(old: str, new: str) -> tuple[list[str], list[str]]:
    """
    Return (added, removed): lists of text pieces.
    Whole inserted/deleted lines come out as lines; edited lines are refined
    to just the words that changed.
    """
    old_lines, new_lines = old.splitlines(), new.splitlines()
    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    added, removed = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            added.extend(_nonblank(new_lines[j1:j2]))
        elif tag == "delete":
            removed.extend(_nonblank(old_lines[i1:i2]))
        else:  # replace
            a, r = _word_diff("\n".join(old_lines[i1:i2]), "\n".join(new_lines[j1:j2]))
            added.extend(a)
            removed.extend(r)
    return added, removed


# --------------------------------------------------------------------------- #
# Wikitext -> plain text
# --------------------------------------------------------------------------- #
_DEFAULT_LINK_PREFIXES = {"file", "image", "media", "category"}


def _link_prefixes(api: Optional[WikiAPI]) -> set:
    """Local names of the File/Image/Media/Category namespaces (they differ per language)."""
    prefixes = set(_DEFAULT_LINK_PREFIXES)
    if api is None:
        return prefixes
    try:
        data = api.get(action="query", meta="siteinfo", siprop="namespaces|namespacealiases")
        for ns in data["query"]["namespaces"].values():
            if ns["id"] in (-2, 6, 14):
                prefixes |= {ns["name"].lower(), ns.get("canonical", "").lower()}
        for al in data["query"].get("namespacealiases", []):
            if al["id"] in (-2, 6, 14):
                prefixes.add(al["alias"].lower())
    except Exception:
        pass            # fall back to the English defaults
    return prefixes - {""}


def make_plain_converter(api: Optional[WikiAPI] = None) -> Callable[[str], str]:
    """Return a function that turns wikitext into readable plain text.
    Templates (infoboxes, citations, {{lang}}, ...), references, comments, files and
    categories are dropped; links, bold/italics and headings are reduced to their text."""
    try:
        import mwparserfromhell
    except ImportError as e:
        raise ImportError("plain-text output needs: pip install mwparserfromhell "
                          "(or pass plain_text=False / --no-plain)") from e
    prefixes = _link_prefixes(api)

    def to_plain(text: str) -> str:
        code = mwparserfromhell.parse(text)
        for link in code.filter_wikilinks():
            title = str(link.title).strip()
            if title.startswith(":") or ":" not in title:      # [[:Category:X]] is a visible link
                continue
            if title.split(":", 1)[0].strip().lower() in prefixes:
                try:
                    code.remove(link)
                except ValueError:                             # already gone with its parent
                    pass
        plain = code.strip_code(normalize=True, collapse=True)
        plain = "\n".join(ln.strip() for ln in plain.splitlines())
        plain = re.sub(r"[ \t]{2,}", " ", plain)
        return re.sub(r"\n{3,}", "\n\n", plain).strip()

    return to_plain


# --------------------------------------------------------------------------- #
# Revision model + processing
# --------------------------------------------------------------------------- #
@dataclass
class Revision:
    revid: int
    parentid: int
    timestamp: str
    editor: Optional[str]            # None if username is hidden
    editor_type: str                 # registered | temporary | anonymous | hidden | other
    comment: Optional[str]
    size: int                        # page size in bytes after this edit
    size_delta: int                  # change in bytes vs previous revision
    minor: bool
    tags: list
    is_revert: bool                  # this edit reverts earlier edit(s)
    added: Optional[list] = None     # wikitext added by this edit (None if text unavailable)
    removed: Optional[list] = None   # wikitext removed by this edit
    added_plain: Optional[list] = None    # same, but diffed on plain text (markup-only edits -> empty)
    removed_plain: Optional[list] = None
    revert_type: Optional[str] = None        # rollback | undo | manual | identical-text
    reverted_to_revid: Optional[int] = None  # revision whose exact text was restored
    edits_reverted: Optional[int] = None     # how many edits were wiped out (identical-text only)
    was_reverted: bool = False               # this edit was later reverted
    reverted_by_revid: Optional[int] = None
    revert_risk: Optional[float] = None      # Lift Wing: probability (0-1) the edit gets reverted
    revert_risk_pred: Optional[bool] = None  # the model's yes/no call at its default threshold
    groups: list = field(default_factory=list)   # editor's CURRENT user groups
    is_mod: bool = False                         # based on CURRENT groups
    is_bot: bool = False
    text: Optional[str] = None                   # full wikitext, only if keep_text=True
    text_plain: Optional[str] = None             # full plain text, only if keep_text=True

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("text", "text_plain"):
            if d[k] is None:
                del d[k]
        return d


def _classify_editor(user: Optional[str], userid: int) -> str:
    if user is None:
        return "hidden"
    if TEMP_ACCOUNT_RE.match(user):
        return "temporary"
    if userid == 0:
        try:
            ipaddress.ip_address(user)
            return "anonymous"
        except ValueError:
            return "other"          # e.g. imported edits like "imported>SomeUser"
    return "registered"


def process_revisions(raw_iter: Iterable[dict], keep_text: bool = False,
                      to_plain: Optional[Callable[[str], str]] = None,
                      on_progress: Optional[Callable[[int], None]] = None) -> list[Revision]:
    """Turn raw API revisions (oldest first) into Revision objects. Streams: only the
    previous revision's text is held in memory unless keep_text=True."""
    revs: list[Revision] = []
    prev_text, prev_plain, prev_size = "", "", 0
    last_idx_by_sha1: dict[str, int] = {}

    for i, raw in enumerate(raw_iter):
        slot = raw.get("slots", {}).get("main", {})
        text = None if slot.get("texthidden") else slot.get("content")
        tags = raw.get("tags", [])
        size = raw.get("size", 0)
        sha1 = None if raw.get("sha1hidden") else raw.get("sha1")
        user = None if raw.get("userhidden") else raw.get("user")

        plain = added_plain = removed_plain = None
        if text is not None:
            added, removed = diff_text(prev_text, text)
            prev_text = text
            if to_plain:
                plain = to_plain(text)
                added_plain, removed_plain = diff_text(prev_plain, plain)
                prev_plain = plain
        else:
            added = removed = None

        # --- revert detection --------------------------------------------------
        # 1) identical text: this revision's hash equals an earlier, non-adjacent one
        reverted_to_idx = None
        if sha1:
            j = last_idx_by_sha1.get(sha1)
            if j is not None and j != i - 1:
                reverted_to_idx = j
            last_idx_by_sha1[sha1] = i
        # 2) MediaWiki's own tags (also catches undo/manual reverts that aren't byte-identical)
        tag_type = next((REVERT_TAGS[t] for t in REVERT_TAGS if t in tags), None)

        rev = Revision(
            revid=raw["revid"],
            parentid=raw.get("parentid", 0),
            timestamp=raw["timestamp"],
            editor=user,
            editor_type=_classify_editor(user, raw.get("userid", 0)),
            comment=None if raw.get("commenthidden") else raw.get("comment"),
            size=size,
            size_delta=size - prev_size,
            minor=bool(raw.get("minor", False)),
            tags=tags,
            added=added,
            removed=removed,
            added_plain=added_plain,
            removed_plain=removed_plain,
            is_revert=tag_type is not None or reverted_to_idx is not None,
            revert_type=tag_type or ("identical-text" if reverted_to_idx is not None else None),
            was_reverted="mw-reverted" in tags,
            text=text if keep_text else None,
            text_plain=plain if keep_text else None,
        )
        revs.append(rev)
        prev_size = size

        if reverted_to_idx is not None:
            rev.reverted_to_revid = revs[reverted_to_idx].revid
            rev.edits_reverted = i - reverted_to_idx - 1
            for victim in revs[reverted_to_idx + 1:i]:
                victim.was_reverted = True
                if victim.reverted_by_revid is None:
                    victim.reverted_by_revid = rev.revid

        if on_progress and (i + 1) % 250 == 0:
            on_progress(i + 1)
    return revs


def attach_user_groups(revs: list[Revision], api: WikiAPI,
                       mod_groups: set = MOD_GROUPS) -> None:
    """Fill in groups / is_mod / is_bot. NOTE: uses each user's *current* groups."""
    names = sorted({r.editor for r in revs if r.editor_type == "registered"})
    groups_by_user: dict[str, list] = {}
    for k in range(0, len(names), 50):
        data = api.get(action="query", list="users",
                       ususers="|".join(names[k:k + 50]), usprop="groups")
        for u in data["query"]["users"]:
            if "groups" in u:
                groups_by_user[u["name"]] = u["groups"]
    for r in revs:
        g = groups_by_user.get(r.editor, [])
        r.groups = [x for x in g if x not in IMPLICIT_GROUPS]
        r.is_bot = "bot" in g
        r.is_mod = bool(set(g) & set(mod_groups))


def score_revert_risk(revs: list[Revision], lang: str, model: str = DEFAULT_RISK_MODEL,
                      user_agent: str = USER_AGENT, max_workers: int = 4,
                      on_progress: Optional[Callable[[int], None]] = None) -> int:
    """Score every revision with Wikimedia's Lift Wing revert-risk model (1 request each).
    Fills revert_risk (0-1) and revert_risk_pred. Returns how many could not be scored."""
    url = LIFTWING_URL.format(model=model)
    session = requests.Session()
    session.headers["User-Agent"] = user_agent

    def score_one(rev: Revision):
        for attempt in range(6):
            try:
                resp = session.post(url, json={"rev_id": rev.revid, "lang": lang}, timeout=60)
            except requests.RequestException:
                time.sleep(min(2 ** attempt, 30))
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(_retry_delay(resp, attempt))
                continue
            if resp.status_code != 200:
                return None                      # e.g. deleted revision: model can't score it
            out = resp.json().get("output", {})
            return out.get("probabilities", {}).get("true"), out.get("prediction")
        return None

    failed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for n, (rev, res) in enumerate(zip(revs, pool.map(score_one, revs)), 1):
            if res is None or res[0] is None:
                failed += 1
            else:
                rev.revert_risk, rev.revert_risk_pred = res
            if on_progress and n % 250 == 0:
                on_progress(n)
    return failed


def get_revision_history(lang: str, title: str, *, keep_text: bool = False,
                         plain_text: bool = True, score: bool = True,
                         risk_model: str = DEFAULT_RISK_MODEL, score_workers: int = 4,
                         with_groups: bool = True, mod_groups: set = MOD_GROUPS,
                         max_revisions: Optional[int] = None,
                         user_agent: str = USER_AGENT, progress: bool = True) -> list[Revision]:
    api = WikiAPI(lang, user_agent)
    to_plain = make_plain_converter(api) if plain_text else None
    raw = iter_raw_revisions(api, title)
    if max_revisions:
        raw = itertools.islice(raw, max_revisions)

    def note(label):
        return (lambda n: print(f"  {label}: {n} revisions", file=sys.stderr)) if progress else None

    revs = process_revisions(raw, keep_text=keep_text, to_plain=to_plain, on_progress=note("parsed"))
    if with_groups:
        attach_user_groups(revs, api, mod_groups)
    if score:
        failed = score_revert_risk(revs, lang, risk_model, user_agent, score_workers, note("scored"))
        if failed and progress:
            print(f"  {failed} revisions could not be scored (left empty)", file=sys.stderr)
    return revs


# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #
def to_timestamp_dict(revs: list[Revision]) -> dict:
    """{timestamp: {...}} - same shape as the old wikirevparser output."""
    out = {}
    for r in revs:
        key = r.timestamp if r.timestamp not in out else f"{r.timestamp}#{r.revid}"
        out[key] = r.to_dict()
    return out


def save(revs: list[Revision], path: str) -> None:
    rows = [r.to_dict() for r in revs]
    if path.lower().endswith(".csv"):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            for row in rows:
                for k in ("tags", "groups", "added", "removed", "added_plain", "removed_plain"):
                    row[k] = "" if row[k] is None else json.dumps(row[k], ensure_ascii=False)
                w.writerow(row)
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)


def main() -> None:
    p = argparse.ArgumentParser(description="Download a Wikipedia page's revision history.")
    p.add_argument("lang", help="language code, e.g. en")
    p.add_argument("title", help="page title, e.g. 'Marie Curie'")
    p.add_argument("-o", "--output", default="revisions.json", help=".json or .csv")
    p.add_argument("--no-groups", action="store_true", help="skip editor group lookup")
    p.add_argument("--text", action="store_true", help="also keep the full text of each revision")
    p.add_argument("--no-plain", action="store_true", help="skip plain-text conversion")
    p.add_argument("--no-score", action="store_true", help="skip Lift Wing revert-risk scoring")
    p.add_argument("--risk-model", default=DEFAULT_RISK_MODEL,
                   help="revertrisk-language-agnostic (default) or revertrisk-multilingual")
    p.add_argument("--score-workers", type=int, default=4, help="parallel scoring requests")
    p.add_argument("--max", type=int, default=None, help="only the first N revisions")
    p.add_argument("--user-agent", default=USER_AGENT)
    a = p.parse_args()

    revs = get_revision_history(a.lang, a.title, keep_text=a.text, plain_text=not a.no_plain,
                                score=not a.no_score, risk_model=a.risk_model,
                                score_workers=a.score_workers, with_groups=not a.no_groups,
                                max_revisions=a.max, user_agent=a.user_agent)
    save(revs, a.output)
    print(f"Saved {len(revs)} revisions to {a.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
