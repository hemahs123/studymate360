from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Load Granite model from Hugging Face
model_id = "ibm-granite/granite-3.3-8b-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

# Create a text generation pipeline
qa_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Example prompt
prompt = """You are an academic assistant. Use the following context to answer the question.

Context:
Mitosis results in two identical daughter cells. Meiosis produces four genetically distinct cells.

Question:
What is the difference between mitosis and meiosis?

Answer:"""

# Generate answer
response = qa_pipeline(prompt, max_new_tokens=200)[0]["generated_text"]
print(response)
