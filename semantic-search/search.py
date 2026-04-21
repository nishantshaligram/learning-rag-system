import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ── 1. Load the embedding model ───────────────────────────────────────────────
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
# First run will download ~90MB. Cached after that.

# ── 2. Load all .txt files from /notes ───────────────────────────────────────
def load_notes(folder="notes"):
    docs=[]
    for filename in os.listdir(folder):
        if filename.endswith(".txt"):
            path = os.path.join(folder, filename)
            with open(path, "r", encoding="UTF-8") as f:
                text = f.read().strip()
            docs.append({"filename": filename, "text": text})
    return docs

docs = load_notes()
print(f"Loaded {len(docs)} documents")

# ── 3. Embed every document ───────────────────────────────────────────────────
text = [d["text"] for d in docs]
print("Embedding Documents...")
embeddings = model.encode(text, show_progress_bar=True)
# embeddings.shape → (num_docs, 384)
# 384 is the dimension of all-MiniLM-L6-v2

# ── 4. Build FAISS index ─────────────────────────────────────────────────────
dimension = embeddings.shape[1]                  # 384
index = faiss.IndexFlatIP(dimension)             # IP = Inner Product (≈ cosine when normalized)

# Normalize vectors so dot product = cosine similarity
faiss.normalize_L2(embeddings)
index.add(embeddings.astype(np.float32))
print(f"Index built with {index.ntotal} vectors\n")

