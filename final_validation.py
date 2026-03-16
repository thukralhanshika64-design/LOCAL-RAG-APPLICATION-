import requests
import numpy as np
import pypdf
import os

def test_final_robust():
    # Setup
    OLLAMA_URL = "http://localhost:11434"
    PDF_PATH = "./Community-Guidelines.pdf"
    
    print("1. Reading PDF...")
    reader = pypdf.PdfReader(PDF_PATH)
    text = reader.pages[0].extract_text()
    chunk = text[:500]
    
    print("2. Getting Embeddings from Ollama...")
    embed_url = f"{OLLAMA_URL}/api/embeddings"
    res = requests.post(embed_url, json={"model": "nomic-embed-text", "prompt": chunk})
    if res.status_code == 200:
        print("Embeddings SUCCESS!")
    else:
        print(f"Embeddings FAILED: {res.text}")
        return

    print("3. Getting LLM Response from Ollama...")
    gen_url = f"{OLLAMA_URL}/api/generate"
    res = requests.post(gen_url, json={"model": "llama3", "prompt": "Say 'System OK'", "stream": False})
    if res.status_code == 200:
        print(f"LLM SUCCESS: {res.json()['response']}")
    else:
        print(f"LLM FAILED: {res.text}")
        return

    print("\n--- ALL CORE SYSTEMS FULLY WORKING ---")

if __name__ == "__main__":
    test_final_robust()
