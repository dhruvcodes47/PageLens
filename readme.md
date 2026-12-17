# Study Search

Multilingual semantic search over study material. Ask a question in English, Hindi or Marathi and get the matching pages from the PDFs, with file name and page number.

## What it does
1. `ingest.py` reads the PDFs and cuts each page into ~800-character chunks.
2. `build_index.py` embeds every chunk with Param 2 Embedding and saves the vectors.
3. `app.py` (Streamlit) embeds the user's question, ranks chunks by cosine similarity with numpy, and shows the top 5 with file and page. Page numbers are PDF page indexes.

## Model calls (Param 2 Embedding is the only model used)
| # | Where | What is sent |
|---|-------|--------------|
| 1 | `build_index.py` | every document chunk, once, offline |
| 2 | `app.py` | the user's typed question, on each search |
| 3 | `eval.py` | the 45 evaluation questions |

All calls go through the `embed()` function in `embedder.py`. No LLM, re-ranker, translation or other embedding model is used. Ranking is plain cosine similarity.

## Evaluation
45 questions: the same 15 questions in English, Hindi and Marathi, over 9 PDFs. A hit means one of the top-k chunks is from the correct file and contains an expected key term (a lenient check). The Hindi and Marathi questions do not contain the English key terms, so they test cross-language matching.

| Language | recall@1 | recall@5 |
|----------|----------|----------|
| English  | 0.67 | 0.87 |
| Hindi    | 0.67 | 0.80 |
| Marathi  | 0.67 | 0.80 |
| All      | 0.67 | 0.82 |

Hindi and Marathi questions find the English pages almost as well as English questions do.

Limitations: only 9 PDF chapters were tested. Some answers are split across small 800-character chunks, which causes misses. Vague queries return related but not exact pages. The hit check uses key terms, so it can be wrong in both directions.

## Run it
```
pip install pypdf numpy streamlit requests
python ingest.py
python build_index.py
streamlit run app.py
```
Put your API key in `key.txt` (not included in this repo). Put the PDFs in `data/` (not included, see Sources).

## Sources
Operating Systems: Three Easy Pieces (OSTEP), by Remzi and Andrea Arpaci-Dusseau, https://pages.cs.wisc.edu/~remzi/OSTEP/ (chapter PDFs used for testing, not redistributed).

Built for the BharatGen Embeddathon, Techfest IIT Bombay, 2026.