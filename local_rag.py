import os
import json
import requests
import numpy as np
import pypdf
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Settings
PDF_PATH = "./Community-Guidelines.pdf"
LLM_MODEL = "llama-3.1-8b-instant"
GROQ_API_KEY = "" # "YOUR_GROQ_API_KEY_HERE"

class LocalRAG:
    def __init__(self):
        self.chunks: List[str] = []
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.chunk_embeddings = None

    def load_pdf(self, path: str):
        print(f"--- Loading {path} ---")
        reader = pypdf.PdfReader(path)
        text = ""
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content + "\n"
        
        # Simple chunking by paragraph/newline
        raw_chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
        
        # Ensure chunks aren't too massive
        self.chunks = []
        for c in raw_chunks:
            if len(c) > 1000:
                self.chunks.extend([c[i:i+1000] for i in range(0, len(c), 1000)])
            else:
                self.chunks.append(c)
        print(f"Extracted {len(self.chunks)} chunks.")

    def build_index(self):
        print("--- Building Mathematical Index (Offline via Scikit-Learn) ---")
        if not self.chunks:
            return
        
        # Vectorize chunks directly into math space (Fast and RAM-efficient)
        self.chunk_embeddings = self.vectorizer.fit_transform(self.chunks)
        print("Index ready. 100% offline retrieval running.")

    def search(self, query: str, k: int = 3) -> List[str]:
        if not self.chunks or self.chunk_embeddings is None:
            return []
            
        # Convert user query into internal mathematical space
        query_vec = self.vectorizer.transform([query])
        
        # Perform rigorous cosine distance operation
        similarities = cosine_similarity(query_vec, self.chunk_embeddings).flatten()
        
        # Find the mathematical top matches
        top_indices = np.argsort(similarities)[-k:][::-1]
        
        # If similarities are all 0, we can fall back to the first chunk or ignore
        if similarities[top_indices[0]] == 0:
            return [self.chunks[0]] # Give the first chunk at least if totally irrelevant
            
        return [self.chunks[i] for i in top_indices]

    def ask(self, question: str, api_key: str = None):
        context_chunks = self.search(question)
        context = "\n\n".join(context_chunks)
        
        # Override the hardcoded key if a new one is provided
        active_key = api_key if api_key and api_key.strip() != "" else GROQ_API_KEY
        
        url = "https://api.groq.com/openai/v1/chat/completions"
        prompt = f"""
        You are a helpful AI assistant. Use the provided context to answer the question.
        
        Context:
        {context}
        
        Question:
        {question}
        
        Answer concisely in no more than three sentences.
        """
        
        headers = {
            "Authorization": f"Bearer {active_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3
        }
        
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

def main():
    if not os.path.exists(PDF_PATH):
        print("Error: Community-Guidelines.pdf not found.")
        return

    rag = LocalRAG()
    rag.load_pdf(PDF_PATH)
    rag.build_index()

    print("\n" + "="*40)
    print(" GROQ + LOCAL RAG SYSTEM READY ")
    print("="*40)
    print("Type 'exit' to quit\n")

    while True:
        query = input("Ask a question: ")
        if query.lower() == "exit":
            break
        if not query.strip():
            continue
            
        print("\nThinking...")
        try:
            answer = rag.ask(query, api_key=None)
            print(f"\nAnswer:\n{answer}\n")
            print("-" * 20 + "\n")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
