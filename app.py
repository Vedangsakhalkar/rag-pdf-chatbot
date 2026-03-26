    # =====================================================
    # NEURODOCS AI — FINAL STABLE BUILD (Ultra Clean)
    # =====================================================

import streamlit as st
import os
import hashlib
import re
import time
from dotenv import load_dotenv
from PyPDF2 import PdfReader

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.schema import Document

    # =====================================================
    # PAGE CONFIG
    # =====================================================

st.set_page_config(page_title="NeuroDocs AI", layout="wide")

    # =====================================================
    # STYLING
    # =====================================================

st.markdown("""
    <style>

    html, body, [class*="css"] {
        background-color: #0b0f19;
        color: #e6edf3;
        font-family: 'Segoe UI', sans-serif;
    }

    .header-title {
        font-size: 28px;
        font-weight: 600;
        background: linear-gradient(90deg, #00e5ff, #8f00ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .chat-container {
        max-width: 900px;
        margin: auto;
    }

    .user-bubble {
        background: linear-gradient(135deg, #00e5ff22, #00e5ff11);
        border: 1px solid #00e5ff55;
        padding: 14px 18px;
        border-radius: 18px 18px 4px 18px;
        margin: 12px 0;
        margin-left: 25%;
        text-align: right;
    }

    .assistant-wrapper {
        position: relative;
        margin: 12px 0;
        margin-right: 25%;
    }

    .assistant-bubble {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(143,0,255,0.4);
        padding: 18px;
        padding-top: 45px;
        border-radius: 18px 18px 18px 4px;
        line-height: 1.7;
    }

    .copy-icon {
        position: absolute;
        top: 10px;
        right: 14px;
        cursor: pointer;
        font-size: 14px;
        opacity: 0.6;
        background: rgba(143,0,255,0.2);
        border: 1px solid rgba(143,0,255,0.4);
        padding: 4px 10px;
        border-radius: 8px;
        transition: all 0.2s ease;
    }

    .copy-icon:hover {
        opacity: 1;
        background: rgba(143,0,255,0.4);
    }

    .watch-badge {
        margin-top: 8px;
        font-size: 12px;
        opacity: 0.75;
        color: #00e5ff;
    }

    a {
        color: #00e5ff !important;
        text-decoration: none;
    }

    hr {
        border: none;
        height: 1px;
        background: linear-gradient(to right, transparent, #8f00ff, transparent);
        margin: 25px 0;
    }

    /* Improved Source Formatting */
    .source-header {
        font-size: 13px;
        font-weight: 600;
        color: #00e5ff;
        margin-bottom: 10px;
    }

    .source-block {
        background: rgba(255,255,255,0.03);
        border-left: 3px solid rgba(143,0,255,0.5);
        padding: 14px 18px;
        border-radius: 0 10px 10px 0;
        font-size: 14px;
        line-height: 1.8;
        color: #c9d1d9;
        white-space: pre-wrap;
        word-break: break-word;
    }

    .source-copy-btn {
        margin-top: 10px;
        cursor: pointer;
        font-size: 12px;
        background: rgba(0,229,255,0.08);
        border: 1px solid rgba(0,229,255,0.25);
        padding: 4px 10px;
        border-radius: 8px;
    }

    .source-copy-btn:hover {
        background: rgba(0,229,255,0.2);
    }

    </style>

    <script>
    function copyText(id) {
        const el = document.getElementById(id);
        if (!el) return;
        const text = el.innerText;
        navigator.clipboard.writeText(text);
    }
    </script>
    """, unsafe_allow_html=True)

st.markdown("<div class='header-title'>⚡ NeuroDocs AI</div>", unsafe_allow_html=True)
st.caption("Futuristic AI Knowledge Interface")

    # =====================================================
    # LOAD API
    # =====================================================

load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

    # =====================================================
    # SESSION STATE
    # =====================================================

if "messages" not in st.session_state:
        st.session_state.messages = []

if "vector_store" not in st.session_state:
        st.session_state.vector_store = None

if "file_hash" not in st.session_state:
        st.session_state.file_hash = None

if "last_sources" not in st.session_state:
        st.session_state.last_sources = []

    # =====================================================
    # SIDEBAR
    # =====================================================

with st.sidebar:
        st.header("⚙ Control Panel")
        top_k = st.slider("Top-K Retrieval", 2, 8, 4)
        memory_window = st.slider("Memory Depth", 1, 6, 3)

        if st.button("🧹 Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    # =====================================================
    # FILE UPLOAD
    # =====================================================

uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type="pdf",
        accept_multiple_files=True
    )

    # =====================================================
    # HELPERS
    # =====================================================

def get_hash(file):
        content = file.read()
        h = hashlib.md5(content).hexdigest()
        file.seek(0)
        return h

def clean_text(text):
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
        return text.strip()

def format_source_text(text):
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return "\n\n".join(sentences)

def extract_documents(files):
        docs = []
        for file in files:
            reader = PdfReader(file)
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    docs.append(
                        Document(
                            page_content=clean_text(text),
                            metadata={
                                "page": i + 1,
                                "source": file.name
                            }
                        )
                    )
        return docs

def split_documents(docs):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150
        )
        return splitter.split_documents(docs)

def create_index(docs):
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001"
        )
        return FAISS.from_documents(docs, embeddings)

def get_llm():
        return ChatGoogleGenerativeAI(
            model="models/gemini-2.5-flash",
            temperature=0.3
        )

def build_prompt(query, docs):
        context = ""
        for i, doc in enumerate(docs):
            context += f"[{i+1}] {doc.page_content}\n\n"

        return f"""
    Use only provided context.
    Every paragraph must end with citation like [number].
    If not found say: Answer not found in document.

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

def make_citations_clickable(answer, sources):
        def replace(match):
            nums = [n.strip() for n in match.group(1).split(",")]
            clickable = []
            for num in nums:
                if num.isdigit() and int(num) <= len(sources):
                    clickable.append(f"<a href='#source-{num}'>[{num}]</a>")
                else:
                    clickable.append(f"[{num}]")
            return " ".join(clickable)
        return re.sub(r"\[(.*?)\]", replace, answer)

    # =====================================================
    # BUILD INDEX
    # =====================================================

if uploaded_files:
        combined_hash = "".join([get_hash(f) for f in uploaded_files])

        if st.session_state.file_hash != combined_hash:
            st.session_state.messages = []
            st.session_state.file_hash = combined_hash

            with st.spinner("Indexing documents..."):
                docs = extract_documents(uploaded_files)
                split = split_documents(docs)
                st.session_state.vector_store = create_index(split)

            st.success("Documents Ready.")

    # =====================================================
    # RENDER CHAT
    # =====================================================

st.markdown("<div class='chat-container'>", unsafe_allow_html=True)

for idx, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            st.markdown(
                f"<div class='user-bubble'>{msg['content']}</div>",
                unsafe_allow_html=True
            )
        else:
            bubble_id = f"bubble-{idx}"
            st.markdown(f"""
            <div class='assistant-wrapper'>
                <div class='copy-icon' onclick="copyText('{bubble_id}')">📋</div>
                <div class='assistant-bubble' id='{bubble_id}'>
                    {msg['content']}
                </div>
                <div class='watch-badge'>⏱ {msg['time']}s</div>
            </div>
            """, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

    # =====================================================
    # USER INPUT
    # =====================================================

if st.session_state.vector_store:
        query = st.chat_input("Ask your AI something...")

        if query:
            st.session_state.messages.append({"role": "user", "content": query})

            start_time = time.time()

            retrieved_raw = st.session_state.vector_store.similarity_search(query, k=top_k)

            unique_sources = []
            seen = set()

            for doc in retrieved_raw:
                key = (doc.metadata["source"], doc.metadata["page"])
                if key not in seen:
                    seen.add(key)
                    unique_sources.append(doc)

            if not unique_sources:
                response_text = "Answer not found in document."
            else:
                prompt = build_prompt(query, unique_sources)
                llm = get_llm()
                response = llm.invoke(prompt)
                response_text = response.content

            total_seconds = round(time.time() - start_time, 2)

            response_text = make_citations_clickable(response_text, unique_sources)

            st.session_state.last_sources = unique_sources

            st.session_state.messages.append({
                "role": "assistant",
                "content": response_text,
                "time": total_seconds
            })

            st.rerun()

    # =====================================================
    # SOURCES
    # =====================================================

if st.session_state.last_sources:

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("### 🔎 Sources")

        for i, doc in enumerate(st.session_state.last_sources):
            source_id = f"source-{i+1}"
            formatted = format_source_text(doc.page_content)

            with st.expander(f"[{i+1}] {doc.metadata['source']} — Page {doc.metadata['page']}"):
                st.markdown(f"""
                <div class='source-header'>📄 Extracted Content</div>
                <div id='{source_id}' class='source-block'>{formatted}</div>
                <button class='source-copy-btn'
                    onclick="copyText('{source_id}')">
                    📋 Copy
                </button>
                """, unsafe_allow_html=True)