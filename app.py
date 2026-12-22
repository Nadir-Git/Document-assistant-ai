import os
import re
import hashlib
import io
import tempfile
from pathlib import Path

import faiss
import gdown
import numpy as np
import streamlit as st
from docx import Document
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ----------------------------
# App configuration
# ----------------------------
st.set_page_config(
    page_title="AI Document Assistant",
    page_icon="📚",
    layout="wide"
)

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

st.title("📚 AI Document Assistant")
st.caption("Upload documents or load public Google Drive files, then ask questions using hybrid search.")


# ----------------------------
# Session state
# ----------------------------
def initialize_state():
    defaults = {
        "chunks": [],
        "index": None,
        "processed_ids": set(),
        "document_info": [],
        "messages": []
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()


# ----------------------------
# Models
# ----------------------------
@st.cache_resource(show_spinner="Loading the embedding model...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_groq_api_key():
    """Read the API key from Streamlit secrets or an environment variable."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""

    return key or os.getenv("GROQ_API_KEY", "")


# ----------------------------
# Document extraction
# Each function returns records with text, filename and page.
# ----------------------------
def extract_pdf(file_bytes, filename):
    records = []
    reader = PdfReader(io.BytesIO(file_bytes))

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            records.append({
                "text": text.strip(),
                "filename": filename,
                "page": page_number
            })
    return records


def extract_docx(file_bytes, filename):
    document = Document(io.BytesIO(file_bytes))
    text = "\n".join(
        paragraph.text for paragraph in document.paragraphs
        if paragraph.text.strip()
    )

    # DOCX paragraphs do not reliably expose printed page numbers.
    return [{
        "text": text,
        "filename": filename,
        "page": None
    }] if text.strip() else []


def extract_txt(file_bytes, filename):
    text = file_bytes.decode("utf-8", errors="replace")
    return [{
        "text": text.strip(),
        "filename": filename,
        "page": None
    }] if text.strip() else []


def extract_md(file_bytes, filename):
    text = file_bytes.decode("utf-8", errors="replace")
    return [{
        "text": text.strip(),
        "filename": filename,
        "page": None
    }] if text.strip() else []


def extract_document(file_bytes, filename):
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        return extract_pdf(file_bytes, filename)
    if extension == ".docx":
        return extract_docx(file_bytes, filename)
    if extension == ".txt":
        return extract_txt(file_bytes, filename)
    if extension == ".md":
        return extract_md(file_bytes, filename)

    raise ValueError(f"Unsupported file type: {extension}")


# ----------------------------
# Chunking
# ----------------------------
def split_into_chunks(records, chunk_size=900, overlap=150):
    """Split text into overlapping character chunks and retain source metadata."""
    if chunk_size <= overlap:
        raise ValueError("Chunk size must be greater than overlap.")

    chunks = []
    step = chunk_size - overlap

    for record in records:
        text = record["text"].strip()
        if not text:
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "filename": record["filename"],
                    "page": record.get("page")
                })

            if end >= len(text):
                break
            start += step

    return chunks


# ----------------------------
# Embeddings and FAISS
# ----------------------------
def add_chunks_to_index(new_chunks):
    """Embed only new chunks, then add their vectors to the existing FAISS index."""
    if not new_chunks:
        return 0

    model = load_embedding_model()
    texts = [chunk["text"] for chunk in new_chunks]

    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")

    if st.session_state.index is None:
        dimension = vectors.shape[1]
        st.session_state.index = faiss.IndexFlatIP(dimension)

    st.session_state.index.add(vectors)
    st.session_state.chunks.extend(new_chunks)
    return len(new_chunks)


def make_file_id(filename, file_bytes):
    digest = hashlib.sha256(file_bytes).hexdigest()
    return f"{filename}:{digest}"


def process_file(file_bytes, filename):
    file_id = make_file_id(filename, file_bytes)

    if file_id in st.session_state.processed_ids:
        return "already_processed", 0, 0

    records = extract_document(file_bytes, filename)
    if not records:
        return "empty", 0, 0

    new_chunks = split_into_chunks(records)
    added_count = add_chunks_to_index(new_chunks)

    st.session_state.processed_ids.add(file_id)
    st.session_state.document_info.append({
        "filename": filename,
        "pages_or_sections": len(records),
        "chunks": added_count,
        "characters": sum(len(record["text"]) for record in records)
    })

    return "processed", len(records), added_count


# ----------------------------
# Keyword and hybrid search
# ----------------------------
STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "when",
    "where", "why", "how", "who", "which", "to", "of", "in", "on",
    "for", "and", "or", "with", "from", "by", "about", "does", "do",
    "did", "can", "could", "would", "should", "please", "explain",
    "tell", "me", "this", "that", "it", "be", "as", "at"
}


def important_words(text):
    words = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    return {word for word in words if len(word) > 2 and word not in STOP_WORDS}


def keyword_search(question, chunks):
    query_words = important_words(question)
    if not query_words:
        return []

    scored = []
    for index, chunk in enumerate(chunks):
        chunk_words = important_words(chunk["text"])
        matches = len(query_words.intersection(chunk_words))
        score = matches / len(query_words)
        if score > 0:
            scored.append((index, float(score)))

    return sorted(scored, key=lambda item: item[1], reverse=True)


def hybrid_search(question, top_k=5):
    chunks = st.session_state.chunks
    index = st.session_state.index

    if not chunks or index is None:
        return []

    # Semantic results from FAISS (vectors are normalized, so IP = cosine similarity).
    model = load_embedding_model()
    query_vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    semantic_scores, semantic_ids = index.search(
        query_vector,
        min(max(top_k * 3, top_k), len(chunks))
    )

    semantic_rank = {}
    for rank, chunk_id in enumerate(semantic_ids[0], start=1):
        if chunk_id >= 0:
            semantic_rank[int(chunk_id)] = rank

    keyword_results = keyword_search(question, chunks)
    keyword_rank = {
        chunk_id: rank
        for rank, (chunk_id, _) in enumerate(keyword_results, start=1)
    }

    # Reciprocal Rank Fusion combines the two rankings without mixing score scales.
    all_ids = set(semantic_rank) | set(keyword_rank)
    fused = []

    for chunk_id in all_ids:
        semantic_r = semantic_rank.get(chunk_id)
        keyword_r = keyword_rank.get(chunk_id)

        score = 0.0
        if semantic_r is not None:
            score += 1.0 / (60 + semantic_r)
        if keyword_r is not None:
            score += 1.0 / (60 + keyword_r)

        fused.append((chunk_id, score))

    fused.sort(key=lambda item: item[1], reverse=True)

    results = []
    for chunk_id, score in fused[:top_k]:
        result = dict(chunks[chunk_id])
        result["hybrid_score"] = score
        results.append(result)

    return results


# ----------------------------
# Google Drive loading
# Supports public/shared links that gdown can access.
# ----------------------------
def load_google_drive_link(drive_url):
    downloaded_files = []

    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            if "folders/" in drive_url or "drive.google.com/drive/folders" in drive_url:
                paths = gdown.download_folder(
                    url=drive_url,
                    output=temp_dir,
                    quiet=True,
                    use_cookies=False
                )
                downloaded_files = paths or []
            else:
                # A trailing slash tells gdown to save using the original
                # Drive filename, including its extension.
                result = gdown.download(
                    url=drive_url,
                    output=temp_dir + os.sep,
                    quiet=True,
                    fuzzy=True
                )
                if result:
                    downloaded_files = [result]

            loaded = []
            skipped = []

            for path in downloaded_files:
                path_obj = Path(path)
                if not path_obj.is_file():
                    continue

                if path_obj.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    skipped.append(path_obj.name)
                    continue

                loaded.append((path_obj.name, path_obj.read_bytes()))

            return loaded, skipped

        except Exception as error:
            raise RuntimeError(
                "Google Drive download failed. Check that the link is public "
                "or accessible to anyone with the link."
            ) from error


# ----------------------------
# Sidebar settings
# ----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    groq_model = st.text_input(
        "Groq model name",
        value=DEFAULT_GROQ_MODEL,
        help="You can change this to another model available in your Groq account."
    )
    top_k = st.slider("Retrieved chunks", min_value=1, max_value=10, value=5)
    st.divider()
    st.markdown("**Embedding model**")
    st.caption(EMBEDDING_MODEL_NAME)
    st.markdown("**Groq API key**")
    st.caption("Loaded from Streamlit secrets or the GROQ_API_KEY environment variable.")


# ----------------------------
# Document sources
# ----------------------------
upload_tab, drive_tab = st.tabs(["📁 Local upload", "☁️ Google Drive"])

with upload_tab:
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT or MD files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True
    )

    if st.button("Process uploaded documents", type="primary", disabled=not uploaded_files):
        success_count = 0
        errors = []

        progress = st.progress(0)
        for file_number, uploaded_file in enumerate(uploaded_files, start=1):
            try:
                status, _, chunk_count = process_file(
                    uploaded_file.getvalue(),
                    uploaded_file.name
                )
                if status == "processed":
                    success_count += 1
                    st.success(f"Processed {uploaded_file.name}: {chunk_count} chunks")
                elif status == "already_processed":
                    st.info(f"{uploaded_file.name} is already processed.")
                else:
                    st.warning(f"No readable text found in {uploaded_file.name}.")
            except Exception as error:
                errors.append(f"{uploaded_file.name}: {error}")

            progress.progress(file_number / len(uploaded_files))

        if success_count:
            st.success(f"Finished processing {success_count} new document(s).")
        for error in errors:
            st.error(error)


with drive_tab:
    drive_url = st.text_input(
        "Google Drive file or folder link",
        placeholder="https://drive.google.com/..."
    )

    if st.button("Load from Google Drive", disabled=not drive_url.strip()):
        try:
            with st.spinner("Downloading and processing Google Drive documents..."):
                drive_files, skipped_files = load_google_drive_link(drive_url.strip())

                if not drive_files:
                    st.warning(
                        "No supported files were found. Make sure the link is public "
                        "and contains PDF, DOCX, TXT or MD files."
                    )

                for filename, file_bytes in drive_files:
                    try:
                        status, _, chunk_count = process_file(file_bytes, filename)
                        if status == "processed":
                            st.success(f"Loaded {filename}: {chunk_count} chunks")
                        elif status == "already_processed":
                            st.info(f"{filename} is already processed.")
                        else:
                            st.warning(f"No readable text found in {filename}.")
                    except Exception as error:
                        st.error(f"Could not process {filename}: {error}")

                if skipped_files:
                    st.warning("Skipped unsupported files: " + ", ".join(skipped_files))

        except Exception as error:
            st.error(str(error))


# ----------------------------
# Document information
# ----------------------------
st.divider()
st.subheader("📄 Document information")

col1, col2, col3 = st.columns(3)
col1.metric("Documents processed", len(st.session_state.document_info))
col2.metric("Total chunks", len(st.session_state.chunks))
col3.metric("FAISS vectors", st.session_state.index.ntotal if st.session_state.index else 0)

if st.session_state.document_info:
    st.dataframe(
        st.session_state.document_info,
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("Upload a document or load a Google Drive link to get started.")


# ----------------------------
# Ask questions
# ----------------------------
st.divider()
st.subheader("💬 Ask your documents")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Retrieved sources", expanded=True):
                for source_number, source in enumerate(message["sources"], start=1):
                    page_text = (
                        f"Page {source['page']}"
                        if source.get("page") is not None
                        else "Page not available"
                    )
                    st.markdown(f"**Source {source_number}: {source['filename']} · {page_text}**")
                    st.write(source["text"])


question = st.chat_input(
    "Ask a question about your documents...",
    disabled=not st.session_state.chunks
)

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        api_key = get_groq_api_key()

        if not api_key:
            answer = (
                "Groq API key not found. Add `GROQ_API_KEY` to "
                "`.streamlit/secrets.toml` or your environment variables."
            )
            sources = []
            st.error(answer)
        else:
            try:
                with st.spinner("Searching documents and preparing an answer..."):
                    sources = hybrid_search(question, top_k=top_k)

                    if not sources:
                        answer = "I could not find relevant information in the uploaded documents."
                    else:
                        context_parts = []
                        for source_number, source in enumerate(sources, start=1):
                            page = source.get("page")
                            page_label = f"page {page}" if page is not None else "page unavailable"
                            context_parts.append(
                                f"[Source {source_number}: {source['filename']}, {page_label}]\n"
                                f"{source['text']}"
                            )

                        context = "\n\n".join(context_parts)
                        client = Groq(api_key=api_key)

                        completion = client.chat.completions.create(
                            model=groq_model.strip(),
                            temperature=0.1,
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You are an AI document assistant. Answer the user's "
                                        "question using only the supplied document context. "
                                        "Do not use outside knowledge or invent facts. "
                                        "If the context does not contain the answer, clearly say: "
                                        "'The information is not available in the provided documents.' "
                                        "When possible, refer to source filenames and page numbers."
                                    )
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        f"DOCUMENT CONTEXT:\n{context}\n\n"
                                        f"QUESTION:\n{question}"
                                    )
                                }
                            ]
                        )

                        answer = completion.choices[0].message.content or (
                            "The model returned an empty response."
                        )

                st.markdown(answer)

                if sources:
                    with st.expander("Retrieved sources", expanded=True):
                        for source_number, source in enumerate(sources, start=1):
                            page_text = (
                                f"Page {source['page']}"
                                if source.get("page") is not None
                                else "Page not available"
                            )
                            st.markdown(
                                f"**Source {source_number}: {source['filename']} · {page_text}**"
                            )
                            st.write(source["text"])

            except Exception as error:
                answer = (
                    f"An error occurred while answering your question: {error}\n\n"
                    "Check your Groq model name, API key, and network connection."
                )
                sources = []
                st.error(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })


# ----------------------------
# Clear session
# ----------------------------
with st.sidebar:
    st.divider()
    if st.button("Clear all documents and chat"):
        st.session_state.chunks = []
        st.session_state.index = None
        st.session_state.processed_ids = set()
        st.session_state.document_info = []
        st.session_state.messages = []
        st.rerun()
