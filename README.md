# AI Helpdesk RAG Assistant

A Retrieval-Augmented Generation (RAG) system built with LangChain and OpenAI API.

## Features
- Upload PDF or TXT support documents
- Vector database using FAISS
- Semantic retrieval
- Source-grounded answers
- Chat-style interface
- Rebuild knowledge base
- Clear chat

## Tech Stack
- Python
- Streamlit
- LangChain
- OpenAI Embeddings
- FAISS Vector Store

## How It Works
1. Documents are chunked.
2. Embeddings are generated.
3. Stored in FAISS.
4. Relevant chunks retrieved for each query.
5. LLM generates grounded answer.