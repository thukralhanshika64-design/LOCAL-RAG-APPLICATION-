import os
import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

# Robust Vector Store using NumPy
class SimpleVectorStore:
    def __init__(self, embeddings_model):
        self.embeddings_model = embeddings_model
        self.documents = []
        self.vectors = []

    def add_documents(self, docs):
        self.documents.extend(docs)
        contents = [doc.page_content for doc in docs]
        new_vectors = self.embeddings_model.embed_documents(contents)
        if self.vectors:
            self.vectors = np.vstack([self.vectors, new_vectors])
        else:
            self.vectors = np.array(new_vectors)

    def similarity_search(self, query, k=3):
        query_vector = self.embeddings_model.embed_query(query)
        # Cosine similarity
        similarities = np.dot(self.vectors, query_vector) / (
            np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(query_vector)
        )
        top_indices = np.argsort(similarities)[-k:][::-1]
        return [self.documents[i] for i in top_indices]

# Setup
pdf_path = "./Community-Guidelines.pdf"
if not os.path.exists(pdf_path):
    print("PDF not found. Please ensure Community-Guidelines.pdf exists.")
    exit(1)

print("--- Loading and Splitting ---")
loader = PyPDFLoader(pdf_path)
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)

print("--- Initializing Ollama (Embeddings + LLM) ---")
# Using nomic-embed-text for high quality local embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = OllamaLLM(model="llama3")

print("--- Indexing Documents ---")
vector_store = SimpleVectorStore(embeddings)
vector_store.add_documents(chunks)

# RAG Chain components
def retriever(query):
    docs = vector_store.similarity_search(query, k=3)
    return "\n\n".join(doc.page_content for doc in docs)

prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.
Use the following context to answer the question.

Context:
{context}

Question:
{question}

Answer concisely.
""")

def rag_pipeline(question):
    context = retriever(question)
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": context, "question": question})

print("\n" + "="*30)
print("LOCAL RAG READY (Robust Version)")
print("="*30)
print("Type 'exit' to quit\n")

if __name__ == "__main__":
    while True:
        user_input = input("Ask: ")
        if user_input.lower() == "exit":
            break
        if not user_input.strip():
            continue
            
        print("Thinking...")
        try:
            print("\nAnswer:", rag_pipeline(user_input), "\n")
        except Exception as e:
            print(f"Error: {e}")
