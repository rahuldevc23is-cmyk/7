!pip install -U transformers

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "sshleifer/distilbart-cnn-12-6"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

text = "Artificial Intelligence is transforming industries like healthcare, education, and finance by analyzing data and improving decisions."

inputs = tokenizer(text, max_length=1024, return_tensors="pt", truncation=True)

summary_ids = model.generate(inputs["input_ids"], max_length=30, min_length=10, num_beams=4, early_stopping=True)
summary_text = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

print(summary_text)
