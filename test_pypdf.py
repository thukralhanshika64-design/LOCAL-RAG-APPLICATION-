import pypdf
import os

pdf_path = "./Community-Guidelines.pdf"
reader = pypdf.PdfReader(pdf_path)
text = ""
for page in reader.pages:
    text += page.extract_text()
print(f"Extracted {len(text)} characters.")
print("Sample:", text[:100])
