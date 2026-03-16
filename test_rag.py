import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core")

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def test_system():
    pdf_path = "./Community-Guidelines.pdf"
    if not os.path.exists(pdf_path):
        print("PDF not found!")
        return

    print("Loading PDF...")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    print("Splitting...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)

    print("Embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en")

    print("Vector Store (FAISS)...")
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    llm = OllamaLLM(model="llama3")

    prompt = ChatPromptTemplate.from_template("""
    Context: {context}
    Question: {question}
    Answer:
    """)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("Invoking...")
    question = "What are the rules about hate speech?"
    response = rag_chain.invoke(question)
    print(f"\nQuestion: {question}")
    print(f"Answer: {response}")

if __name__ == "__main__":
    test_system()
