import os
from dotenv import load_dotenv

load_dotenv()

from typing import List, Tuple
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from pypdf import PdfReader
load_dotenv()

INDEX_PATH = "data/index"


def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def load_documents(folder_path: str) -> List[Document]:
    docs = []

    for fname in os.listdir(folder_path):
        full_path = os.path.join(folder_path, fname)

        if fname.lower().endswith(".txt"):
            with open(full_path, "r", encoding="utf-8") as f:
                text = f.read()
            docs.append(Document(page_content=text, metadata={"source": fname}))

        elif fname.lower().endswith(".pdf"):
            text = extract_text_from_pdf(full_path)
            docs.append(Document(page_content=text, metadata={"source": fname}))

    return docs


def build_vectorstore(docs_folder: str, force_rebuild: bool = False) -> FAISS:
    embeddings = OpenAIEmbeddings(
    api_key=os.getenv("OPENAI_API_KEY")
)

    if os.path.exists(INDEX_PATH) and not force_rebuild:
        return FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)

    docs = load_documents(docs_folder)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )

    chunks = splitter.split_documents(docs)

    vectorstore = FAISS.from_documents(chunks, embeddings)

    os.makedirs(INDEX_PATH, exist_ok=True)
    vectorstore.save_local(INDEX_PATH)

    return vectorstore


def answer_question(vectorstore: FAISS, question: str, k: int = 4) -> Tuple[str, List[str]]:
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    retrieved_docs = retriever.invoke(question)

    context = "\n\n---\n\n".join(
        [f"Source: {d.metadata.get('source')}\n{d.page_content}" for d in retrieved_docs]
    )

    llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0.2,
    api_key=os.getenv("OPENAI_API_KEY")
)

    prompt = f"""
You are a professional IT Helpdesk assistant.

Use ONLY the context below.
If answer not found, say:
"I don't know based on the provided documents."

Provide step-by-step instructions.

CONTEXT:
{context}

QUESTION:
{question}
"""

    response = llm.invoke(prompt)

    sources = list({d.metadata.get("source") for d in retrieved_docs})

    return response.content, sources