"""ABC hemeroteca search -> Excel (date, description, url).
Requires: pip install curl_cffi beautifulsoup4 openpyxl
Usage: python3 abc_scrape.py [--limit N] [--out file.xlsx]
Listing: GET search page (36 results), then POST /ajax/v2/archive/search/ with hemerotecaOffset.
Per item: GET archive page, take the 'Descripción' block (OCR text of the page) + JSON-LD datePublished.

AI Disclosure Use:

This script was generated with Grok Bot. The search terms were manually derived.
"""
import sys, time, json, argparse, re, os, urllib.parse
from pathlib import Path
from bs4 import BeautifulSoup
from curl_cffi import requests
from openpyxl import Workbook


# <repo>/data/newspapers_data, wherever the script is started from
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "newspapers_data"

SEARCH = ("https://www.abc.es/archivo/buscador/?tipo=hemeroteca&fechaDesde=1970-1-1&fechaHasta=2026-1-1"
          "&publicacion=ABC&edicion=Madrid&sortDate=asc&allWords=S%C3%A1hara%20Marruecos%20Polisario%20Saharaui&exactWords=S%C3%A1hara")
DELAY = 1.2
S = requests.Session(impersonate="chrome")
S.headers.update({"Accept-Language": "es-ES,es;q=0.9"})

def get(url, **kw):
    for attempt in range(4):
        r = S.get(url, timeout=30, **kw) if "data" not in kw else S.post(url, timeout=30, **kw)
        if r.status_code == 200: return r
        print("  HTTP", r.status_code, url, file=sys.stderr); time.sleep(5 * (attempt + 1))
    r.raise_for_status()

def parse_items(html):
    b = BeautifulSoup(html, "html.parser")
    out = []
    for a in b.select("article[data-type]"):
        link = a.select_one("a.imagen")
        d = a.select_one(".imagen__info > span:nth-of-type(2)")
        if link: out.append({"id": a["data-id"], "url": link["href"].split("#")[0],
                             "list_date": d.get_text(strip=True) if d else ""})
    return out

def list_all(limit=None):
    r = get(SEARCH); b = BeautifulSoup(r.content.decode("utf-8"), "html.parser")
    total = int(b.select_one("#total-results").get_text(strip=True))
    search_url = b.select_one("#search-url")["value"]
    items = parse_items(str(b.select_one(".seccion-resultados")))
    print(f"total={total} first_page={len(items)}", file=sys.stderr)
    while len(items) < total and (limit is None or len(items) < limit):
        time.sleep(DELAY)
        f = f"{search_url}&imagesOffset=0&hemerotecaOffset={len(items)}&newsOffset=0"
        body = urllib.parse.urlencode({"url": f}, encoding="utf-8")  # pure ASCII body
        r = S.post("https://www.abc.es/ajax/v2/archive/search/", data=body, timeout=30,
                   headers={"X-Requested-With": "XMLHttpRequest", "Referer": SEARCH,
                            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8"})
        new = parse_items(json.loads(r.content.decode("utf-8")).get("html", ""))
        if not new: break
        items += new
        print(f"  listed {len(items)}/{total}", file=sys.stderr)
    return total, items[:limit] if limit else items

def article(it):
    r = get(it["url"]); b = BeautifulSoup(r.content.decode("utf-8"), "html.parser")
    date = ""
    for ld in b.find_all("script", type="application/ld+json"):
        try:
            j = json.loads(ld.string or "")
            if j.get("datePublished"): date = j["datePublished"][:10]; break
        except Exception: pass
    if not date:
        m = re.search(r"(\d{4})(\d{2})(\d{2})", it["id"]); date = "-".join(m.groups()) if m else it["list_date"]
    blk = b.select_one("article.descripcion .contenido")
    full = ""
    if blk:
        for x in blk.select("label, .ver-mas, .ver-menos"): x.decompose()
        full = blk.get_text("\n", strip=True)
        full = re.sub(r"\n?Ver (más|menos)$", "", full).strip()
        full = re.sub(r"\n?Ver (más|menos)$", "", full).strip()
    meta = b.find("meta", attrs={"name": "description"})
    short = (meta["content"] if meta else "").replace(" - Archivo ABC", "")
    return {"date": date, "description": full[:32000], "short": short, "url": it["url"]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); ap.add_argument("--out", default=str(DATA_DIR / "abc_sahara.xlsx"))
    a = ap.parse_args()
    total, items = list_all(a.limit)
    rows = []
    for i, it in enumerate(items, 1):
        time.sleep(DELAY)
        try: rows.append(article(it))
        except Exception as e: print("  FAIL", it["url"], e, file=sys.stderr); rows.append({"date": "", "description": f"ERROR {e}", "short": "", "url": it["url"]})
        print(f"  article {i}/{len(items)}", file=sys.stderr)
    seen, uniq = set(), []
    for r in rows:
        if r["url"] not in seen: seen.add(r["url"]); uniq.append(r)
    rows = sorted(uniq, key=lambda r: r["date"])
    wb = Workbook(); ws = wb.active; ws.title = "data"; ws.append(["date", "description", "url"])
    for r in rows: ws.append([r["date"], r["description"], r["url"]])
    wb.save(a.out); json.dump(rows, open(a.out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", a.out, len(rows), "rows; total in search:", total, file=sys.stderr)
