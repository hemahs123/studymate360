# studymate_pipeline.py

import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Step 1: Extract text chunks from a PDF
def extract_chunks_from_pdf(pdf_path, chunk_size=300):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()

    chunks = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i+chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks

# Step 2: Embed chunks using SentenceTransformer
def embed_chunks(chunks, model_name="all-MiniLM-L6-v2"):
    embedder = SentenceTransformer(model_name)
    embeddings = embedder.encode(chunks, convert_to_tensor=False)
    return np.array(embeddings)

# Step 3: Build FAISS index
def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

# Step 4: Retrieve top-k relevant chunks
def retrieve_top_k_chunks(question, chunks, index, embedder, k=5):
    question_embedding = embedder.encode([question], convert_to_tensor=False)
    D, I = index.search(np.array(question_embedding), k)
    return [chunks[i] for i in I[0]]
