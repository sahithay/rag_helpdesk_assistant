import streamlit as st
import os
from rag import build_vectorstore, answer_question

st.set_page_config(page_title="Helpdesk RAG Assistant", layout="wide")

st.title("🛠️ AI Helpdesk RAG Assistant")

# Sidebar
st.sidebar.header("📂 Knowledge Base Upload")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

docs_folder = "data/docs"
os.makedirs(docs_folder, exist_ok=True)

if uploaded_files:
    for file in uploaded_files:
        file_path = os.path.join(docs_folder, file.name)
        with open(file_path, "wb") as f:
            f.write(file.read())
    st.sidebar.success("Files uploaded successfully!")

if st.sidebar.button("🔄 Rebuild Knowledge Base"):
    vectorstore = build_vectorstore(docs_folder, force_rebuild=True)
    st.sidebar.success("Knowledge base rebuilt!")
else:
    vectorstore = build_vectorstore(docs_folder)

if st.sidebar.button("🗑 Clear Chat"):
    st.session_state.chat_history = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_question = st.chat_input("Ask a helpdesk question...")

if user_question:
    st.session_state.chat_history.append(("user", user_question))

    with st.spinner("Searching documents and generating answer..."):
        answer, sources = answer_question(vectorstore, user_question)

    st.session_state.chat_history.append(("assistant", answer, sources))

for message in st.session_state.chat_history:
    if message[0] == "user":
        with st.chat_message("user"):
            st.write(message[1])
    else:
        with st.chat_message("assistant"):
            st.write(message[1])

            # Show sources in expandable section
            if len(message) > 2 and message[2]:
                with st.expander("📚 Sources"):
                    for source in message[2]:
                        st.write(f"- {source}")