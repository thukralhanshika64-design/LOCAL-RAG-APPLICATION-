import streamlit as st
import os
import importlib
import local_rag
importlib.reload(local_rag)
from local_rag import LocalRAG
st.set_page_config(page_title="Local RAG System", page_icon="🦙", layout="centered")

st.title("🦙 Hybrid RAG System")
st.caption("Powered by Groq API (Llama 3) & Local Scikit-Learn Mathematics")

# Force cache invalidation step 8
@st.cache_resource(show_spinner=False)
def init_rag_v2():
    rag = LocalRAG()
    pdf_path = "./Community-Guidelines.pdf"
    if os.path.exists(pdf_path):
        rag.load_pdf(pdf_path)
        rag.build_index()
        return rag
    else:
        st.error(f"Cannot find {pdf_path}. Please generate it first.")
        return None

rag = init_rag_v2()

st.sidebar.title("⚙️ Configuration")
user_api_key = st.sidebar.text_input("Groq API Key", type="password", help="Enter your Groq API key here to override the default key.", placeholder="gsk_...")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Ask a question about the guidelines..."):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    if rag:
        with st.chat_message("assistant"):
            with st.spinner("Thinking... (Local Offline Math Search + LLM via Groq)"):
                try:
                    response = rag.ask(prompt, api_key=user_api_key)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                except Exception as e:
                    st.error(f"An error occurred: {e}")
    else:
        st.error("RAG system failed to initialize.")
