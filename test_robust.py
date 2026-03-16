import os
import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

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
        similarities = np.dot(self.vectors, query_vector) / (
            np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(query_vector)
        )
        top_indices = np.argsort(similarities)[-k:][::-1]
        return [self.documents[i] for i in top_indices]

def test_robust():
    pdf_path = "./Community-Guidelines.pdf"
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    llm = OllamaLLM(model="llama3")

    vector_store = SimpleVectorStore(embeddings)
    vector_store.add_documents(chunks)

    def retriever(query):
        docs = vector_store.similarity_search(query, k=3)
        return "\n\n".join(doc.page_content for doc in docs)

    prompt = ChatPromptTemplate.from_template("Context: {context}\nQuestion: {question}\nAnswer:")
    
    question = "What is the rule about freedom of speech?"
    context = retriever(question)
    response = (prompt | llm | StrOutputParser()).invoke({"context": context, "question": question})
    
    print(f"\nQuestion: {question}")
    print(f"Answer: {response}")

if __name__ == "__main__":
    test_robust()
