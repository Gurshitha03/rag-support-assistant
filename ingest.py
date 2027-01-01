"""Chunk the documents, embed them, and build a FAISS index."""
import argparse
import glob
import pickle

import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"


def chunk_text(text, size, overlap):
    words = text.split()
    step = max(size - overlap, 1)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]


def load_chunks(size=200, overlap=40, docs_dir="docs"):
    chunks, sources = [], []
    for path in sorted(glob.glob(f"{docs_dir}/*.txt")):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for c in chunk_text(text, size, overlap):
            chunks.append(c)
            sources.append(path.replace("\\", "/"))
    return chunks, sources


def build_index(chunks, model):
    emb = model.encode(chunks, normalize_embeddings=True)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=200, help="words per chunk")
    parser.add_argument("--overlap", type=int, default=40)
    args = parser.parse_args()

    model = SentenceTransformer(MODEL_NAME)
    chunks, sources = load_chunks(args.size, args.overlap)
    index = build_index(chunks, model)
    faiss.write_index(index, "index.faiss")
    with open("chunks.pkl", "wb") as f:
        pickle.dump((chunks, sources), f)
    print(f"Indexed {len(chunks)} chunks from {len(set(sources))} documents.")


if __name__ == "__main__":
    main()
