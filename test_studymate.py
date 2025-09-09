from studymate_qa import answer_question_from_pdf

pdf_path = "yourfile.pdf"  # Make sure this file exists in your folder
question = "Explain the process of photosynthesis."

answer = answer_question_from_pdf(pdf_path, question)
print("🧠 Answer:", answer)
