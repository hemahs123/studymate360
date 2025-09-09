# studymate_qa.py

from studymate_pipeline import (
    extract_chunks_from_pdf,
    embed_chunks,
    build_faiss_index,
    retrieve_top_k_chunks
)
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Load Granite model from Hugging Face
model_id = "ibm-granite/granite-3.3-8b-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
qa_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Answer generation function
def generate_answer(context_chunks, question):
    context = "\n\n".join(context_chunks)
    prompt = f"""You are an academic assistant. Use the following context to answer the question.

Context:
{context}

Question:
{question}

Answer:"""
    response = qa_pipeline(prompt, max_new_tokens=200)[0]["generated_text"]
    return response.split("Answer:")[-1].strip()

# Main flow
def answer_question_from_pdf(pdf_path, question):
    chunks = extract_chunks_from_pdf(pdf_path)
    embeddings = embed_chunks(chunks)
    index = build_faiss_index(embeddings)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    top_chunks = retrieve_top_k_chunks(question, chunks, index, embedder)
    answer = generate_answer(top_chunks, question)
    return answer
