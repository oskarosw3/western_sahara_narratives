# Digital Narratives in Political Tension : The Case of Western Sahara 

This is a repository for the project done for Foundations of Digital Humanities (DH-401) by Gonzalez Soffner Carlos Rafael, Wachek Oskar and El-Zein Fatima Azahraa.


**FOLDER STRUCTURE**:

Folders marked with * are not on GitHub due to size limitation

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

## Run

The project is modular, and it is possible to reproduce each part of the pipeline using the existing notebooks and scripts. It is not advisable to do so due to requirement of scraping the newspapers and wikipedia revisions again, with addition to using an API of an LLM to label the edits. In the case of a need of reproduction from a certain stage, please contact the authors.

### Revision analysis

To achieve the final results based on the labeled edits,  run all the cells in `analysis_of_wikipedia_revisions.ipynb` with `all_edits.csv` present in the `data/data_organisation` folder.


## Files

*src*:

**newspaper_scraping**

- abc_scrape2.py: Python script to retrieve articles from ABC

- spanish_newspapers_processing.ipynb: Jupyter notebook to retrieve all Spanish newspapers and The Guardian

- scrape_sps_arabic.ipynb: Jupyter Notebook to retrieve SPS newspaper.

- inital_newspaper_analysis.ipynb: Jupyter notebook to merge all newspapers into one dataset, add their assumed stances and sample sentences for the codebook

- select_articles.py: Python script to retrieve articles from SANAD

**wikipedia_scraping**

- wiki_revisions.py: Python script to retrieve Wikipedia edits

- Wikipedia_scraping.ipynb: Notebook implementing the previous script to retrieve Wikipedia edits.

**fighting_words**:

- fighting_words_multilang.py: Python script to run Fighting Words algorithm

- fw_draft.ipynb: Jupyter notebook running the Fighting Words algorithm

**revisions_labeling**

- codebook_preparation.ipynb: Notebook to review the annotated fighting words for the codebook

- initial_LLM_testing.ipynb: Notebook with the first tests of LLM prompts for detecting stance

- extracting_edits.ipynb: Notebook to score how political edits are with an LLM and sample the edits we labelled by hand

- annotator_agreement.py: Python script to measure the agreement between annotators (Cohen's and Fleiss' kappa)

- llm_batch_labeling.py: Python script to label edits in batches with an LLM

**revisions_analysis**

- labelled_edits.ipynb: Jupyter notebook to compare our hand labels and label all edits with an LLM

- analysis_of_wikipedia_revisions.ipynb: Jupyter notebook analysing the labelled edits by article, topic and stance, and around key political events

*data*:

**newspapers_data**

- all_newspapers_with_stances.csv: CSV file with all retrieved articles and their stances

- TimesMatin_notfinal.xlsx: Retrieved fully with GrokBot, newspapers in English and French

- abc_sahara.xlsx: Articles from ABC, retrieved with abc_scrape2.py

- fighting_words.xlsx: Top 30 fighting words per language and stance, result of fighting_words_multilang.py

- publication_dates.csv: SANAD publication dates

- retained_article.txt: SANAD articles

**codebook**

- english_fighting_words.csv, spanish_fighting_words.csv, arabic_french_fighting_words.csv: Sample sentences containing the fighting words, with our yes/no annotations 

**labeled_edits**

- Carlos_sampled_edits.csv, Fatima_sampled_edits.csv, Oskar_sampled_edits.csv: Sampled Wikipedia edits with the stance labels given by each of us




## Disclosure of AI use:
Scraping:
The code for scraping articles from Archivo ABC (abc_scrape2.py) was made with Grok Bot. The SEARCH term was manual and inputed into the Python file.
The list of Newspapers for El País, La Vanguardia, Público and The Guardian was retrieved with Chat GPT. The tool was prompted repeatedly to retrieve the link for at least one article per year related to Western Sahara, from 1970. When it did not find a link, it did not output a result.

Analysis:
Claude Opus 5.5 was used extensively in creating analysis scripts, and in refactoring the notebooks for them to be more readable.
