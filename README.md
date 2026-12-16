# Digital Narratives in Political Tension : The Case of Western Sahara 

This is a repository for the project done for Foundations of Digital Humanities (DH-401) by Gonzalez Soffner Carlos Rafael, Wachek Oskar and El-Zein Fatima Azahraa.

Disclosure of AI use:
The code for scraping articles from Archivo ABC (abc_scrape2.py) was made with Grok Bot. The SEARCH term was manual and inputed into the Python file.

The list of Newspapers for El País, La Vanguardia, Público and The Guardian was retrieved with Chat GPT. The tool was prompted repeatedly to retrieve the link for at least one article per year related to Western Sahara, from 1970. When it did not find a link, it did not output a result.

**FOLDER STRUCTURE**:

```
├── data
│   ├── codebook              fighting words in context, annotated by hand
│   ├── data_organisation *   scraping progress and merged Wikipedia edits
│   ├── labeled_edits         sample of edits labelled by hand
│   ├── newspapers_data       newspaper articles and Fighting Words results
│   ├── plots                 figures
│   └── scraped_revisions *   one CSV of edits per article and language
└── src
    ├── fighting_words        Fighting Words algorithm
    ├── newspaper_scraping    retrieving the newspaper articles
    ├── revisions_analysis    analysis of the labelled Wikipedia edits
    ├── revisions_labeling    codebook, annotator agreement and LLM labelling
    └── wikipedia_scraping    retrieving the Wikipedia edits
```

**FILES**:

*Retrieving data*:

**newspaper_scraping**

- abc_scrape2.py: Python script to retrieve articles from ABC

- spanish_newspapers_processing.ipynb: Jupyter notebook to retrieve all Spanish newspapers and The Guardian

- abc_sahara.xlsx: Retrieved articles with abc_scrape2.py

- TimesMatin_notfinal.xlsx: Retrieved fully with GrokBot, newspapers in English and French

- scrape_sps_arabic.ipynb: Jupyter Notebook to retrieve SPS newspaper.

**wikipedia_edits_scraping**

- wiki_revisions.py: Python script to retrieve Wikipedia edits

- Wikipedia_scraping.ipynb: Notebook implementing the previous script to retrieve Wikipedia edits.

*Running Fighting Words*:

- fighting_words_multilang.py: Python script to run Fighting Words algorithm

- fw_draft.ipynb: Jupyter notebook running the Fighting Words algorithm

- all_newspapers_with_stances.csv: CSV file with all retrieved articles and their stances