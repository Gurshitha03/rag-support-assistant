"""Measure retrieval hit rate for different chunk sizes and top-k values,
and list the questions that fail at top-1."""
import json

from sentence_transformers import SentenceTransformer

import ingest

CHUNK_SIZES = [100, 200, 400]
TOP_KS = [1, 3, 5]
ANALYZE_SIZE = 200  # chunk size used for the failure analysis

model = SentenceTransformer(ingest.MODEL_NAME)
tests = json.load(open("test.json", encoding="utf-8"))
questions = [t["question"] for t in tests]
q_emb = model.encode(questions, normalize_embeddings=True)

print(f"{len(tests)} test questions\n")
print("| Chunk size (words) | " + " | ".join(f"top-{k}" for k in TOP_KS) + " |")
print("|---|" + "---|" * len(TOP_KS))

for size in CHUNK_SIZES:
    chunks, sources = ingest.load_chunks(size, size // 5)
    index = ingest.build_index(chunks, model)
    row = []
    for k in TOP_KS:
        _, ids = index.search(q_emb, k)
        hits = sum(
            tests[i]["source"] in [sources[j] for j in ids[i]]
            for i in range(len(tests))
        )
        row.append(f"{hits / len(tests):.2f}")
    print(f"| {size} ({len(chunks)} chunks) | " + " | ".join(row) + " |")

# ---- failure analysis at top-1 ----
chunks, sources = ingest.load_chunks(ANALYZE_SIZE, ANALYZE_SIZE // 5)
index = ingest.build_index(chunks, model)
_, ids = index.search(q_emb, 1)
print(f"\nTop-1 failures (chunk size {ANALYZE_SIZE}):")
fails = 0
for i, t in enumerate(tests):
    got = sources[ids[i][0]]
    if got != t["source"]:
        fails += 1
        print(f"- Q: {t['question']}\n    expected: {t['source']}\n    retrieved: {got}")
print(f"\n{fails} of {len(tests)} questions failed at top-1.")
