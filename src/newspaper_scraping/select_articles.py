#!/usr/bin/env python3
"""Collect SANAD articles containing any requested Arabic term.
Run: python3 select_articles.py [--root PATH]
Original article text is preserved; normalization is used only for matching.
"""
import argparse
import csv
import hashlib
import tempfile
from collections import Counter
from pathlib import Path
import re
import unicodedata

TERMS = ("الصحراء الغربية", "الصحراء المغربية", "بوليزاريو")
# Remove vowel marks, tatweel, and invisible direction/join controls.
IGNORABLE = re.compile("[\\u0610-\\u061a\\u0640\\u064b-\\u065f\\u0670\\u06d6-\\u06ed\\u200b-\\u200f\\u202a-\\u202e\\u2060-\\u206f\\ufeff]")
SPACE = re.compile(r"\s+")

def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return SPACE.sub(" ", IGNORABLE.sub("", text))

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "newspapers_data"
SOURCES = ("Akhbarona", "Arabiya", "Khaleej")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Directory containing all three extracted SANAD folders")
    args = parser.parse_args()
    output = DATA_DIR / "retained_article.txt"
    with (DATA_DIR / "publication_dates.csv").open(encoding="utf-8", newline="") as f:
        dates = {(r["source"], r["sha256"]): r["date"] for r in csv.DictReader(f)}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        draft = Path(tmp) / output.name
        select(root, draft, dates)
        draft.replace(output)
    print(f"Output: {output}")


def select(root, output, dates):
    terms = [(term, normalize(term)) for term in TERMS]
    scanned = retained = 0
    counts = Counter()
    failures = []
    with output.open("w", encoding="utf-8") as result:
        result.write("Retained SANAD articles — Western Sahara\n")
        result.write("Matches any of: " + " | ".join(TERMS) + "\n")
        result.write("Matching ignores Arabic presentation forms, diacritics, tatweel, invisible controls, and whitespace differences.\n")
        result.write("Each matching file is included once; duplicate articles in different source files are preserved.\n\n")
        paths = []
        for name in SOURCES:
            files = list((root / name).rglob("*.txt"))
            if not files:
                raise SystemExit(f"No text files found under {root / name}")
            paths.extend(files)
        for path in sorted(paths):
            scanned += 1
            try:
                original = path.read_text(encoding="utf-8-sig")
            except (UnicodeError, OSError) as exc:
                failures.append((str(path.relative_to(root)), str(exc)))
                continue
            normalized = normalize(original)
            matched = [term for term, needle in terms if needle in normalized]
            if not matched:
                continue
            retained += 1
            counts.update(matched)
            result.write("=" * 80 + "\n")
            result.write(f"Article {retained}\nSource: {path.relative_to(root)}\n")
            key = (path.relative_to(root).as_posix(), hashlib.sha256(original.encode()).hexdigest())
            date = dates.get(key, "Unresolved")
            result.write(f"Publication date: {date}\n")
            result.write("Matched terms: " + " | ".join(matched) + "\n")
            result.write("-" * 80 + "\n")
            result.write(original)
            result.write("\n\n")
        result.write("=" * 80 + "\nSUMMARY\n")
        result.write(f"Scanned files: {scanned}\nRetained files: {retained}\n")
        for term in TERMS:
            result.write(f"{term}: {counts[term]} files\n")
        result.write(f"Unreadable files: {len(failures)}\n")
        for path, error in failures:
            result.write(f"{path}: {error}\n")
    print(f"Scanned: {scanned}; retained: {retained}; unreadable: {len(failures)}", flush=True)
    for term in TERMS:
        print(f"{term}: {counts[term]}", flush=True)

    if not retained:
        raise SystemExit("No matches found. Existing output unchanged.")
    if failures:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
