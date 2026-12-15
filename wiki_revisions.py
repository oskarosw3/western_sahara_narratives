#!/usr/bin/env python3
"""
wiki_revisions.py - fetch and analyse a Wikipedia page's revision history
through the MediaWiki Action API. Drop-in replacement for wikirevparser.

Library use:
    from wiki_revisions import get_revision_history
    revs = get_revision_history("en", "Marie Curie")
    print(revs[0].to_dict())

Categories / links:
    get_page_categories("en", "Marie Curie")
    get_category_members("en", "Nobel laureates in Physics")
    get_category_links("en", "Nobel laureates in Physics", only_within_category=True)

CLI use (revisions only):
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
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable, Iterator, Optional

import requests

# Wikimedia asks for a descriptive User-Agent with contact details.
USER_AGENT = "wiki-revisions/1.0 oskarosw3@gmail.com)"

# Local user groups counted as "mod". Add "rollbacker", "patroller", etc. if you want them.
# (Wikipedia has no formal "moderator" role; administrators = "sysop" are the closest.)
MOD_GROUPS = {"sysop", "bureaucrat", "checkuser", "oversight", "suppress", "interface-admin"}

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


class _Throttle:
    """Shared by all scoring threads: spaces requests out and pauses everyone on a 429."""

    def __init__(self, per_hour: Optional[float] = None):
        self.lock = threading.Lock()
        self.interval = 3600.0 / per_hour if per_hour else 0.0
        self.not_before = 0.0       # earliest time the next request may start
        self.pause_until = 0.0      # end of the current rate-limit pause
        self.hits = 0               # consecutive rate-limit episodes (for backoff)

    def reserve(self) -> float:
        """Reserve the next request slot; returns how long the caller must wait."""
        with self.lock:
            now = time.monotonic()
            start = max(now, self.not_before)
            self.not_before = start + self.interval
            return start - now

    def rate_limited(self, retry_after: Optional[float]) -> float:
        """Register a 429. Returns the new pause length, or 0 if a pause is already running."""
        with self.lock:
            now = time.monotonic()
            if now < self.pause_until:
                return 0.0
            self.hits += 1
            delay = retry_after or min(30 * 2 ** (self.hits - 1), 900)
            self.pause_until = now + delay
            self.not_before = max(self.not_before, self.pause_until)
            return delay


def _load_cache(path: Optional[str]) -> dict:
    if path and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    return {}


def _save_cache(path: Optional[str], cache: dict) -> None:
    if path:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f)
        os.replace(tmp, path)


def score_revert_risk(revs: list[Revision], lang: str, model: str = DEFAULT_RISK_MODEL,
                      user_agent: str = USER_AGENT, max_workers: int = 4,
                      token: Optional[str] = None, max_per_hour: Optional[float] = None,
                      cache_path: Optional[str] = None,
                      score_filter: Optional[Callable[[Revision], bool]] = None,
                      on_progress: Optional[Callable[[int], None]] = None) -> int:
    """
    Score revisions with Wikimedia's Lift Wing revert-risk model (1 request each).
    Fills revert_risk (0-1) and revert_risk_pred. Returns how many could not be scored.

    * Rate limits (HTTP 429) pause ALL workers for Retry-After (or an exponential backoff
      up to 15 min) and then retry - nothing is silently dropped.
    * cache_path: scores are saved as they arrive, so an interrupted run resumes where it stopped.
    * token: Wikimedia API token (sent as a Bearer token), which normally earns a higher limit.
    * max_per_hour: space requests out to stay under a known limit (e.g. 450).
    * score_filter: only score revisions for which this returns True (fewer requests).
    """
    url = LIFTWING_URL.format(model=model)
    session = requests.Session()
    session.headers["User-Agent"] = user_agent
    if token:
        session.headers["Authorization"] = f"Bearer {token}"
    throttle = _Throttle(max_per_hour)
    stop = threading.Event()
    shown_headers = []

    cache = _load_cache(cache_path)
    key = lambda r: f"{lang}:{model}:{r.revid}"
    todo = []
    for r in revs:
        if score_filter and not score_filter(r):
            continue
        hit = cache.get(key(r), "miss")
        if hit == "miss":
            todo.append(r)
        elif hit is not None:
            r.revert_risk, r.revert_risk_pred = hit
    if cache_path and len(revs) != len(todo):
        print(f"  scoring: {len(cache)} cached, {len(todo)} to fetch", file=sys.stderr)

    def score_one(rev: Revision):
        """-> ('ok', (risk, pred)) | ('none', None) permanently unscoreable | ('fail', None)"""
        errors = 0
        while not stop.is_set():
            if stop.wait(throttle.reserve()):
                break
            try:
                resp = session.post(url, json={"rev_id": rev.revid, "lang": lang}, timeout=60)
            except requests.RequestException:
                errors += 1
                if errors > 5:
                    return "fail", None
                stop.wait(min(2 ** errors, 30))
                continue
            if resp.status_code == 429:
                if not shown_headers:       # once: show what the server says about its limit
                    shown_headers.append(1)
                    hdrs = {k: v for k, v in resp.headers.items()
                            if "limit" in k.lower() or k.lower() == "retry-after"}
                    print(f"  rate limited (429). headers: {hdrs} body: {resp.text[:200]!r}",
                          file=sys.stderr)
                try:
                    retry_after = float(resp.headers["Retry-After"])
                except (KeyError, ValueError):
                    retry_after = None
                delay = throttle.rate_limited(retry_after)
                if delay:
                    print(f"  rate limited - pausing {delay:.0f}s (Ctrl-C is safe: "
                          f"progress is kept{' in ' + cache_path if cache_path else ''})",
                          file=sys.stderr)
                continue
            if resp.status_code >= 500:
                errors += 1
                if errors > 5:
                    return "fail", None
                stop.wait(min(2 ** errors, 30))
                continue
            if resp.status_code != 200:
                return "none", None          # e.g. deleted revision: model can't score it
            throttle.hits = 0
            out = resp.json().get("output", {})
            return "ok", (out.get("probabilities", {}).get("true"), out.get("prediction"))
        return "fail", None

    failed = 0
    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        for n, (rev, (status, val)) in enumerate(zip(todo, pool.map(score_one, todo)), 1):
            if status == "ok" and val[0] is not None:
                rev.revert_risk, rev.revert_risk_pred = val
                cache[key(rev)] = list(val)
            elif status == "none":
                cache[key(rev)] = None
                failed += 1
            else:
                failed += 1
            if cache_path and n % 50 == 0:
                _save_cache(cache_path, cache)
            if on_progress and n % 250 == 0:
                on_progress(n)
    finally:                                  # also runs on Ctrl-C: don't hang, keep progress
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        _save_cache(cache_path, cache)
    return failed


def get_revision_history(lang: str, title: str, *, keep_text: bool = False,
                         plain_text: bool = True, score: bool = True,
                         risk_model: str = DEFAULT_RISK_MODEL, score_workers: int = 4,
                         score_token: Optional[str] = None, score_rate: Optional[float] = None,
                         score_cache: Optional[str] = None, score_skip_bots: bool = False,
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
        failed = score_revert_risk(
            revs, lang, risk_model, user_agent, score_workers,
            token=score_token or os.environ.get("WIKIMEDIA_API_TOKEN"),
            max_per_hour=score_rate, cache_path=score_cache,
            score_filter=(lambda r: not r.is_bot) if score_skip_bots else None,
            on_progress=note("scored"))
        if failed and progress:
            print(f"  {failed} revisions could not be scored (left empty)", file=sys.stderr)
    return revs


# --------------------------------------------------------------------------- #
# Categories and links
# --------------------------------------------------------------------------- #
def _iter_list(api: WikiAPI, list_key: str, **params) -> Iterator[dict]:
    """Yield every entry of a list=... query, following API continuation."""
    while True:
        data = api.get(**params)
        yield from data.get("query", {}).get(list_key, [])
        if "continue" not in data:
            return
        params.update(data["continue"])


def _prop_for_titles(api: WikiAPI, titles: list[str], prop: str, list_key: str,
                     redirects: bool = False, **extra) -> tuple[dict, set]:
    """prop=... for many pages (50 per request, with continuation).
    Returns ({page title: [entries]}, {titles of missing pages})."""
    out: dict[str, list] = {}
    missing: set = set()
    for i in range(0, len(titles), 50):
        params = dict(action="query", prop=prop, titles="|".join(titles[i:i + 50]), **extra)
        if redirects:
            params["redirects"] = 1
        while True:
            data = api.get(**params)
            for page in data.get("query", {}).get("pages", []):
                out.setdefault(page["title"], []).extend(page.get(list_key, []))
                if page.get("missing"):
                    missing.add(page["title"])
            if "continue" not in data:
                break
            params.update(data["continue"])
    return out, missing


def _category_title(name: str) -> str:
    name = name.strip().replace("_", " ")
    if name.lower().startswith("category:"):
        name = name[len("category:"):].strip()
    return "Category:" + name       # the canonical English prefix works on every wiki


def _strip_ns(title: str) -> str:
    return title.split(":", 1)[1] if ":" in title else title

def _cat_key(name: str) -> str:
    """Comparison key for a category name: ignores a 'Category:' prefix, underscores,
    surrounding spaces and the case of the first letter (MediaWiki ignores it too)."""
    name = name.strip().replace("_", " ")
    if name.lower().startswith("category:"):
        name = name[len("category:"):].strip()
    return name[:1].lower() + name[1:]
 


def get_categories_for_pages(lang: str, titles: list[str], *, include_hidden: bool = False,
                             user_agent: str = USER_AGENT) -> dict[str, list[str]]:
    """{page title: [category names]} for many pages at once (current version of each page)."""
    api = WikiAPI(lang, user_agent)
    extra = {} if include_hidden else {"clshow": "!hidden"}
    out, _ = _prop_for_titles(api, list(titles), "categories", "categories",
                              cllimit="max", **extra)
    return {t: [_strip_ns(c["title"]) for c in cats] for t, cats in out.items()}


def get_page_categories(lang: str, title: str, *, include_hidden: bool = False,
                        user_agent: str = USER_AGENT) -> list[str]:
    """
    Categories of one page, as names without the 'Category:' prefix.
    Follows redirects. Hidden maintenance categories ("Articles with short description",
    ...) are left out unless include_hidden=True. Reflects the page as it is NOW.
    """
    api = WikiAPI(lang, user_agent)
    extra = {} if include_hidden else {"clshow": "!hidden"}
    out, missing = _prop_for_titles(api, [title], "categories", "categories",
                                    redirects=True, cllimit="max", **extra)
    if missing or not out:
        raise WikiAPIError(f"page not found: {title!r}")
    return [_strip_ns(c["title"]) for cats in out.values() for c in cats]


def get_category_members(lang: str, category: str, *, namespaces: str = "0",
                         recursive: bool = False, max_depth: int = 2,
                         max_pages: Optional[int] = None,
                         skip_categories: Optional[Iterable[str]] = None,
                         user_agent: str = USER_AGENT) -> list[dict]:
    """
    Pages in a category: [{"title", "pageid", "ns", "category", "depth"}, ...].
 
    namespaces: "0" = articles only; "0|1" = articles + talk pages; "*" = everything.
    recursive:  also walk subcategories, up to max_depth levels (cycles are handled).
                Big topic trees (e.g. "Physics") hold thousands of subcategories and
                drift off-topic quickly, so keep max_depth small and/or set max_pages.
    skip_categories: categories not to visit, given as bare names or with the "Category:"
                prefix; underscores and first-letter case don't matter. A skipped category
                and everything reachable only through it is left out. A page that is ALSO
                directly in a category you do visit is still returned.
    """
    api = WikiAPI(lang, user_agent)
    skip = {_cat_key(c) for c in (skip_categories or ())}
    if _cat_key(category) in skip:
        return []
    start = _category_title(category)
    seen_cats, queue = {_cat_key(start)}, [(start, 0)]
    members: dict[str, dict] = {}
    ns_filter = {} if namespaces == "*" else {"cmnamespace": namespaces}
 
    while queue:
        cat, depth = queue.pop(0)
        for m in _iter_list(api, "categorymembers", action="query", list="categorymembers",
                            cmtitle=cat, cmtype="page|file", cmlimit="max", **ns_filter):
            if m["title"] not in members:
                members[m["title"]] = {"title": m["title"], "pageid": m["pageid"],
                                       "ns": m["ns"], "category": _strip_ns(cat), "depth": depth}
                if max_pages and len(members) >= max_pages:
                    return list(members.values())
        if recursive and depth < max_depth:
            for sub in _iter_list(api, "categorymembers", action="query", list="categorymembers",
                                  cmtitle=cat, cmtype="subcat", cmlimit="max"):
                key = _cat_key(_strip_ns(sub["title"]))   # API titles carry the wiki's own prefix
                if key not in seen_cats and key not in skip:
                    seen_cats.add(key)
                    queue.append((sub["title"], depth + 1))
    return list(members.values())



def get_links_for_pages(lang: str, titles: list[str], *, namespaces: str = "0",
                        user_agent: str = USER_AGENT) -> dict[str, list[str]]:
    """{page title: [titles it links to]} (outgoing links, 50 pages per request).
    Includes links that come from templates such as navboxes, not just the article body."""
    api = WikiAPI(lang, user_agent)
    extra = {} if namespaces == "*" else {"plnamespace": namespaces}
    out, _ = _prop_for_titles(api, list(titles), "links", "links", pllimit="max", **extra)
    return {t: [l["title"] for l in links] for t, links in out.items()}


def get_category_links(lang: str, category: str, *, recursive: bool = False, max_depth: int = 2,
                       max_pages: Optional[int] = None, member_namespaces: str = "0",
                       link_namespaces: str = "0", only_within_category: bool = False,
                       user_agent: str = USER_AGENT) -> list[tuple[str, str]]:
    """
    Every link going OUT of the pages in a category, as (source, target) pairs.
    only_within_category=True keeps just the links between the category's own pages
    (a ready-made network). For links coming IN, see the note on prop=linkshere.
    """
    members = get_category_members(lang, category, namespaces=member_namespaces,
                                   recursive=recursive, max_depth=max_depth,
                                   max_pages=max_pages, user_agent=user_agent)
    titles = [m["title"] for m in members]
    links = get_links_for_pages(lang, titles, namespaces=link_namespaces, user_agent=user_agent)
    inside = set(titles)
    return [(src, dst) for src, dsts in links.items() for dst in dsts
            if not only_within_category or dst in inside]


def _fetch_langlinks(api: WikiAPI, title: str, dest_lang: Optional[str] = None) -> tuple[str, dict]:
    """-> (title after following redirects, {language code: title in that language})."""
    params = dict(action="query", prop="langlinks", titles=title, redirects=1, lllimit="max")
    if dest_lang:
        params["lllang"] = dest_lang
    links: dict[str, str] = {}
    resolved = title
    while True:
        data = api.get(**params)
        pages = data.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing") or pages[0].get("invalid"):
            raise WikiAPIError(f"page not found: {title!r}")
        resolved = pages[0]["title"]
        for ll in pages[0].get("langlinks", []):
            links[ll["lang"]] = ll["title"]
        if "continue" not in data:
            return resolved, links
        params.update(data["continue"])
 
 
def get_article_in_language(src_lang: str, title: str, dest_lang: str, *,
                            user_agent: str = USER_AGENT) -> Optional[str]:
    """
    Title of the same article on another language's Wikipedia, or None if there is none.
 
        get_article_in_language("en", "Giant panda", "fr")   ->  "Panda géant"
 
    This uses the same interlanguage links that power the language menu on the site,
    so it works when the titles differ ("Giant panda" vs "Panda géant"). Redirects on
    the source side are followed ("Panda bear" -> "Giant panda"). It deliberately does
    NOT fall back to guessing the same title in the other language, because identical
    titles can mean different things. Raises WikiAPIError if the source page doesn't exist.
    """
    api = WikiAPI(src_lang, user_agent)
    if dest_lang == src_lang:
        return _fetch_langlinks(api, title)[0]
    _, links = _fetch_langlinks(api, title, dest_lang)
    return links.get(dest_lang)
 
 
def get_language_versions(src_lang: str, title: str, *,
                          user_agent: str = USER_AGENT) -> dict[str, str]:
    """
    {language code: article title} for EVERY language the article exists in, in a single
    request (the source language is included). Handy for looping over many languages.
    """
    api = WikiAPI(src_lang, user_agent)
    resolved, links = _fetch_langlinks(api, title)
    return {src_lang: resolved, **links}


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
    p.add_argument("--token", default=None,
                   help="Wikimedia API token for a higher rate limit (or set WIKIMEDIA_API_TOKEN)")
    p.add_argument("--score-rate", type=float, default=None,
                   help="max scoring requests per hour (spaces requests out), e.g. 450")
    p.add_argument("--score-cache", default=None,
                   help="where to save scores so reruns resume (default: <output>.scores.json)")
    p.add_argument("--score-skip-bots", action="store_true", help="don't score edits by bots")
    p.add_argument("--max", type=int, default=None, help="only the first N revisions")
    p.add_argument("--user-agent", default=USER_AGENT)
    a = p.parse_args()

    revs = get_revision_history(a.lang, a.title, keep_text=a.text, plain_text=not a.no_plain,
                                score=not a.no_score, risk_model=a.risk_model,
                                score_workers=a.score_workers, score_token=a.token,
                                score_rate=a.score_rate, score_skip_bots=a.score_skip_bots,
                                score_cache=a.score_cache or a.output + ".scores.json",
                                with_groups=not a.no_groups,
                                max_revisions=a.max, user_agent=a.user_agent)
    save(revs, a.output)
    print(f"Saved {len(revs)} revisions to {a.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
