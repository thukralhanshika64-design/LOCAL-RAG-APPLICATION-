from langchain_ollama import OllamaEmbeddings

try:
    embeddings = OllamaEmbeddings(model="llama3")
    text = "This is a test."
    vector = embeddings.embed_query(text)
    print(f"Ollama Embeddings work! Dimension: {len(vector)}")
except Exception as e:
    print(f"Ollama Embeddings failed: {e}")
