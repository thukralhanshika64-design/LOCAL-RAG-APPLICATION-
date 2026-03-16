import sys
print("Python version:", sys.version)
print("Importing langchain...")
import langchain
print("Langchain imported!")
from langchain_community.document_loaders import PyPDFLoader
print("PyPDFLoader imported!")
