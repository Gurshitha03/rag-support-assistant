---
title: Payments Support Assistant
emoji: 💳
sdk: gradio
app_file: app.py
---

# Payments Support Assistant (RAG)

A retrieval-augmented generation (RAG) assistant that answers payments support
questions from a document corpus and cites its sources.

**Note:** all documents in `docs/` are synthetic and written for this project
for a fictional service called "SamplePay".

## How it works
1. `ingest.py` splits documents into chunks, embeds them with
   `all-MiniLM-L6-v2` (sentence-transformers) and stores them in a FAISS index.
2. `rag.py` retrieves the top-k chunks for a question and asks an LLM
   (via Hugging Face Inference) to answer using only that context.
3. `evaluate.py` measures retrieval hit rate on `test.json` for different chunk
   sizes and top-k values.
4. `app.py` is a Gradio UI.

## Run locally
```bash
pip install -r requirements.txt
set HF_TOKEN=your_token      # Windows (PowerShell: $env:HF_TOKEN="your_token")
python ingest.py
python evaluate.py
python app.py
```

## Evaluation results
| Chunk size (words) | top-1 | top-3 | top-5 |
|---|---|---|---|
| 100 (54 chunks) | 0.88 | 0.95 | 1.00 |
| 200 (34 chunks) | 0.86 | 0.95 | 1.00 |
| 400 (20 chunks) | 0.88 | 1.00 | 1.00 |

42 test questions. Top-1 failures were caused by overlapping topics across
documents (e.g. account security vs notifications, conversion fees vs
international transfers). Questions outside the documents return "I don't know".
