# AI Document Assistant

A simple Streamlit application that lets users upload documents, search their contents, and ask questions using Groq.

## Features

- Upload PDF, DOCX, TXT and Markdown (`.md`) files.
- Load supported files from publicly accessible Google Drive file or folder links.
- Extract text while retaining filenames and page numbers where available.
- Split text into overlapping chunks.
- Create Sentence Transformers embeddings.
- Store vectors in a FAISS index during the current Streamlit session.
- Use hybrid retrieval: semantic search + keyword search.
- Ask questions using Groq.
- Display retrieved source chunks below every answer.
- Avoid re-embedding documents for each question.
- Keep the Groq API key out of the source code.

## Project files

```text
ai_document_assistant/
├── app.py
├── requirements.txt
└── README.md
```

## 1. Requirements

Use Python 3.11 or 3.12. FAISS and Sentence Transformers may take a little time to install, especially on the first run.

Create and activate a virtual environment:

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## 2. Configure the Groq API key

Create a folder named `.streamlit` in the project directory. Inside it, create `secrets.toml`:

```toml
GROQ_API_KEY = "paste-your-groq-api-key-here"
```

Do not commit `secrets.toml` to GitHub. Add it to `.gitignore`.

Alternatively, set the `GROQ_API_KEY` environment variable.

## 3. Run the application

```bash
streamlit run app.py
```

Streamlit will show a local URL in the terminal, usually:

```text
http://localhost:8501
```

## 4. Using the application

1. Upload one or more PDF, DOCX, TXT or MD files, then click **Process uploaded documents**.
2. Alternatively, open the Google Drive tab and paste a file or folder link.
3. For Google Drive, files must be publicly accessible to anyone with the link. Google Drive may restrict downloads due to permissions, quotas, or large-file confirmation screens.
4. Review the document information and chunk count.
5. Ask a question in the chat box.
6. Review the retrieved source chunks displayed below the answer.

## 5. Model settings

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Default Groq chat model:** `openai/gpt-oss-20b`

The Groq model can be changed in the sidebar. Model availability depends on the models enabled for your Groq account. If a model is unavailable, select a currently supported model from your Groq Console.

## 6. How the application works

### Document extraction

Each format has its own extraction function:

- `extract_pdf()`
- `extract_docx()`
- `extract_txt()`
- `extract_md()`

PDF text is extracted page by page. DOCX, TXT and MD files are extracted as document-level text; their page numbers are not reliably available.

### Chunking

`split_into_chunks()` creates overlapping character chunks. Each chunk stores:

- Text
- Filename
- Page number, if available

### Embeddings and FAISS

The Sentence Transformers model converts each chunk into a vector. Vectors are normalized and stored in a FAISS `IndexFlatIP` index. Since vectors are normalized, inner-product search is equivalent to cosine-similarity search.

New documents are embedded only when they are first processed in the current session. Asking more questions reuses the existing index.

### Hybrid search

The app combines:
- Semantic search from FAISS.
- Keyword search based on important matching words.

Reciprocal Rank Fusion combines the two result rankings.

### Groq answer generation

The application sends the question and retrieved chunks to Groq. The system prompt instructs the model to answer only from the supplied context and to say when the answer is unavailable.

## 7. Important notes and limitations

- The FAISS index and processed document metadata are stored in Streamlit session state. They are not permanent storage. Restarting the app or starting a new session requires processing the documents again.
- This version keeps embeddings in memory and does not save a persistent FAISS index to disk.
- Scanned/image-only PDFs need OCR. This version extracts selectable PDF text and does not perform OCR.
- DOCX does not provide dependable page-number information through ordinary paragraph extraction.
- Google Drive folder downloads work only when `gdown` can access the shared folder. Private files requiring Google sign-in are not supported by this simple public-link workflow.
- The app sends retrieved document text to Groq when a question is asked. Do not upload confidential documents unless you are comfortable sending relevant excerpts to the configured API provider.
- The model is instructed to stay within the retrieved context, but language models can still make mistakes. Verify important answers against the displayed source excerpts.

## 8. Deployment

For Streamlit Community Cloud:

1. Push `app.py`, `requirements.txt`, and `README.md` to a GitHub repository.
2. Create a new app in Streamlit Community Cloud.
3. Select the repository and `app.py`.
4. Open the app's **Secrets** settings.
5. Add:

```toml
GROQ_API_KEY = "your-groq-api-key"
```

6. Deploy the app.

Never upload your real API key to GitHub.
