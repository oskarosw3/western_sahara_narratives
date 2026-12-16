# SANAD articles on Western Sahara

Use Python 3.9 or later. 

Extract each of the Akhbarona, Arabiya and Khaleej archives into its own folder named after the ZIP file. The archives contain overlapping directory names, so extracting them into one folder can overwrite articles.

```text
SANAD/
├── Akhbarona/Culture/0230.txt
├── Arabiya/
├── Khaleej/
└── sanad_database/
    ├── select_articles.py
    ├── publication_dates.csv
    └── retained_article.txt
```

From the SANAD directory, run

```sh
python3 sanad_database/select_articles.py
```

If the extracted folders are elsewhere, supply their common parent directory.

```sh
python3 sanad_database/select_articles.py --root "/path/to/SANAD"
```

The script scans only the three input folders. It replaces a single UTF-8 file, `retained_article.txt`, beside the script. The reference run scanned 195,174 text files and retained 937. Duplicate articles in separate files are preserved.

Matching uses the phrases الصحراء الغربية, الصحراء المغربية and بوليزاريو. Normalization applies only to matching. Each entry includes its source path, publication date, matched terms and original text.

The input file `publication_dates.csv` stores 815 previously identified publisher dates. A date is reused only if both the relative path and SHA-256 of the decoded article text match. The other 122 entries are marked `Unresolved`. The script does not retrieve dates from the web.
