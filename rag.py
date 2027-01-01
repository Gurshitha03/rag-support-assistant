"""Retrieve relevant chunks and generate a cited answer (local LLM, no API needed)."""
import os
import pickle

import faiss
from sentence_transformers import SentenceTransformer
from transformers import pipeline

import ingest

LLM_MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

model = SentenceTransformer(ingest.MODEL_NAME)

# Build the index automatically on first run (useful on Hugging Face Spaces).
if not (os.path.exists("index.faiss") and os.path.exists("chunks.pkl")):
    chunks, sources = ingest.load_chunks()
    index = ingest.build_index(chunks, model)
    faiss.write_index(index, "index.faiss")
    with open("chunks.pkl", "wb") as f:
        pickle.dump((chunks, sources), f)
else:
    index = faiss.read_index("index.faiss")
    with open("chunks.pkl", "rb") as f:
        chunks, sources = pickle.load(f)

generator = pipeline("text-generation", model=LLM_MODEL)


def retrieve(question, k=3):
    qv = model.encode([question], normalize_embeddings=True)
    _, ids = index.search(qv, k)
    return [(chunks[i], sources[i]) for i in ids[0]]


def answer(question, k=3):
    hits = retrieve(question, k)
    context = "\n\n".join(f"[{src}]\n{text}" for text, src in hits)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a payments support assistant. Answer using ONLY the "
                "context provided. If the answer is not in the context, say you "
                "don't know. Mention the source file names you used."
            ),
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    out = generator(messages, max_new_tokens=200, do_sample=False)
    return out[0]["generated_text"][-1]["content"], hits