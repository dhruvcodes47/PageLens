# Study Search

Multilingual semantic search over study material. Ask a question in English, Hindi or Marathi and get the matching pages from the PDFs, with file name and page number.

## What it does
1. `ingest.py` reads the PDFs and cuts each page into ~800-character chunks.
2. `build_index.py` embeds every chunk with Param 2 Embedding and saves the list of numbers(vectors).
3. `app.py` Streamlit embeds the user's question, ranks chunks by how close the results are to the question asked in the range of -1 to 1(cosine similarity) with numpy, and shows the top 5 results with file and page. Page numbers are PDF page indexes.

## Param 2 Embedding
| # | Where | What is sent |
|---|-------|--------------|
| 1 | `build_index.py` | every document chunk, once, offline |
| 2 | `app.py` | the user's typed question |
| 3 | `eval.py` | the 45 test questions |

All calls go through the `embed()` function in `embedder.py`. No LLM, re-ranker, translation or other embedding model is used. Ranking is plain cosine similarity.

## Evaluation:
I have taken 15 questions in English and translated them into Hindi and Marathi languages, making a total of 45 question for the test. A hit means one of the top-k chunks is from the correct file and contains an expected key term. The Hindi and Marathi questions do not contain the English key terms, so they test cross-language matching. Here recall@1 shows the fraction of questions where the right result was the first one; while recall@5 shows the fraction where it was anywhere in the top 5.    

| Language | recall@1 | recall@5 |
|----------|----------|----------|
| English  | 0.67 | 0.87 |
| Hindi    | 0.67 | 0.80 |
| Marathi  | 0.67 | 0.80 |
| All      | 0.67 | 0.82 |

Hindi and Marathi questions find the English pages almost as well as English questions do.

Limitations: only 9 PDF chapters were tested. Some answers are split across small 800-character chunks, which causes misses. Vague queries return related but not exact pages. The hit check uses key terms, so it can be wrong in both directions.

## Running it
First we need to install the python libraries pypdf numpy streamlit requests. The app can be run using the following commands:
```
pip install pypdf numpy streamlit requests
python ingest.py
python build_index.py
streamlit run app.py
```
The API key is kept in 'key.txt' and the data(PDFs) reside in 'data' file.

## Sources
Operating Systems: Three Easy Pieces (OSTEP), by Remzi and Andrea Arpaci-Dusseau, https://pages.cs.wisc.edu/~remzi/OSTEP/

Built for the BharatGen Embeddathon, Techfest IIT Bombay, 2026.