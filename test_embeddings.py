from langchain_huggingface import HuggingFaceEmbeddings

try:
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en")
    text = "This is a test document."
    query_result = embeddings.embed_query(text)
    print(f"Embeddings work! Dimension: {len(query_result)}")
except Exception as e:
    print(f"Embeddings failed: {e}")
