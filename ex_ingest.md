# 📄 In-Depth Technical Guide: Document Ingestion Pipeline (`ingestion_pipeline.py`)

This document provides a systematic, function-by-function technical explanation of our RAG **Document Ingestion Pipeline**. It is designed for study, class presentations, and technical interviews.

---

## 🏗️ High-Level Overview: The ETL Architecture

The ingestion pipeline is an **ETL (Extract, Transform, Load)** process for unstructured text:

```text
  [ EXTRACT ]                 [ TRANSFORM ]                   [ LOAD ]
┌──────────────┐           ┌──────────────────┐           ┌──────────────┐
│ Raw Files    │  ──────►  │ Text Chunks      │  ──────►  │ ChromaDB     │
│ (TXT & PDF)  │           │ (1000 / 100 ovl) │           │ (Vectors)    │
└──────────────┘           └──────────────────┘           └──────────────┘
 load_documents()            split_documents()          create_vector_store()
```

---

## 1️⃣ Function 1: `load_documents(docs_path="docs")`

```python
def load_documents(docs_path="docs"):
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist. Please create it and add your files.")
    
    documents = []

    # 1. Load all .txt files
    try:
        txt_loader = DirectoryLoader(
            path=docs_path,
            glob="*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8-sig"}
        )
        txt_docs = txt_loader.load()
        documents.extend(txt_docs)
        print(f"Loaded {len(txt_docs)} .txt document(s).")
    except Exception as e:
        print(f"Note: Error or no .txt files found: {e}")

    # 2. Load all .pdf files
    try:
        pdf_loader = DirectoryLoader(
            path=docs_path,
            glob="*.pdf",
            loader_cls=PyPDFLoader
        )
        pdf_docs = pdf_loader.load()
        documents.extend(pdf_docs)
        print(f"Loaded {len(pdf_docs)} .pdf page(s).")
    except Exception as e:
        print(f"Note: Error or no .pdf files found: {e}")

    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt or .pdf files found in {docs_path}. Please add your documents.")

    print(f"Total documents/pages loaded: {len(documents)}")
    return documents
```

### 🔍 Systematic Breakdown:
1. **Safety Checks (Defensive Programming):**
   - `if not os.path.exists(docs_path):` Guarantees the script fails immediately with a descriptive error if the folder is missing, rather than crashing cryptically later.
   - `if len(documents) == 0:` Prevents creating an empty vector database if the folder contains unsupported files or is empty.

2. **Dual Directory Loaders (`.txt` & `.pdf`):**
   - **`DirectoryLoader` for `.txt` files:** Uses `TextLoader` with `encoding="utf-8-sig"`. This handles UTF-8 files with Byte Order Marks (BOM) common on Windows, avoiding `UnicodeDecodeError`.
   - **`DirectoryLoader` for `.pdf` files:** Uses `PyPDFLoader`, which automatically parses multi-page PDFs page-by-page, attaching metadata like page numbers and document names.

3. **Isolated `try-except` Blocks:**
   - Wrapping text and PDF loading in separate `try-except` blocks ensures that if a user has only PDFs or only TXT files, the absence of the other format will not crash the script.

4. **Return Value:**
   - Returns a unified list of LangChain `Document` objects. Each document contains:
     - `page_content`: The raw extracted text.
     - `metadata`: Dictionary containing the file path (`source`) and page number.

---

## 2️⃣ Function 2: `split_documents(documents, chunk_size=1000, chunk_overlap=100)`

```python
def split_documents(documents, chunk_size=1000, chunk_overlap=100):
    print("Splitting documents into chunks...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")
    return chunks
```

### 🔍 Systematic Breakdown:

1. **Why is Chunking Necessary?**
   - **Embedding Limits:** Embedding models cannot process 50-page documents all at once due to context window limits.
   - **Retrieval Precision:** Searching for small, highly relevant paragraphs is much more accurate than pulling entire 10-page chapters.

2. **Why `RecursiveCharacterTextSplitter`?**
   - Unlike naive character splitters (which slice blindly at character index 1000 even in the middle of a word), the recursive splitter splits by hierarchy:
     1. `"\n\n"` (Double newlines / Paragraphs)
     2. `"\n"` (Single newlines / Lines)
     3. `" "` (Spaces / Words)
     4. `""` (Individual characters — only as a last resort)
   - This keeps paragraphs, sentences, and complete thoughts intact.

3. **Chunk Size (`chunk_size=1000`):**
   - Defines the maximum character length for each piece. 1,000 characters (~150–200 words) is the industry sweet spot for containing a full, coherent semantic concept without overwhelming the prompt.

4. **Chunk Overlap (`chunk_overlap=100`):**
   - **The Problem:** If an important sentence is split between character 980 and 1020, the first chunk gets the beginning and the second chunk gets the end, destroying the context.
   - **The Solution:** A 100-character overlap copies the trailing text from chunk $N$ to the beginning of chunk $N+1$, ensuring zero semantic loss across boundaries.

---

## 3️⃣ Function 3: `create_vector_store(chunks, persist_directory="db/chroma_db")`

```python
def create_vector_store(chunks, persist_directory="db/chroma_db"):
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    if os.path.exists(persist_directory):
        print(f"Removing old vector store at {persist_directory} for a clean rebuild...")
        shutil.rmtree(persist_directory)

    print("--- Creating fresh vector store ---")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory, 
        collection_metadata={"hnsw:space": "cosine"}
    )
    print("--- Finished creating vector store ---")
    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore
```

### 🔍 Systematic Breakdown:

1. **Embedding Model Selection (`all-MiniLM-L6-v2`):**
   - **Local & 100% Free:** Runs directly on your machine's CPU without needing API keys, cloud billing, or internet access during inference.
   - **384 Dimensions:** Compact vector size that is fast to compute and search while retaining state-of-the-art semantic accuracy on sentence benchmarks.

2. **Clean Rebuild Logic (`shutil.rmtree`):**
   - ChromaDB by default **appends** new vectors to existing ones. If you re-run ingestion without deleting the folder, you get duplicate chunks (546 chunks $\rightarrow$ 1,092 chunks).
   - `shutil.rmtree(persist_directory)` wipes the old database directory first, ensuring a clean, duplicate-free index every time you ingest.

3. **ChromaDB Vector Store & Metric (`hnsw:space: "cosine"`):**
   - **`Chroma.from_documents()`:** Takes the text chunks, passes them through the embedding model to generate 384-dimensional vectors, and writes both text and vectors to disk.
   - **Cosine Similarity:** Measures the **angle** between the query vector and document vectors ($0$ to $1$). Cosine is superior to Euclidean distance for text because it evaluates semantic alignment regardless of whether one chunk is longer than another.

---

## 4️⃣ Function 4: `main()` and the `if __name__ == "__main__":` Guard

```python
def main():
    documents = load_documents(docs_path="./docs")
    chunks = split_documents(documents)
    vectorstore = create_vector_store(chunks)

if __name__ == "__main__":
    main()
```

### 🔍 Systematic Breakdown:

1. **Coordination (`def main()`):**
   - Acts as the central controller connecting the three stages in sequential order:
     $$\text{Raw Files} \xrightarrow{\text{load\_documents}} \text{Documents} \xrightarrow{\text{split\_documents}} \text{Chunks} \xrightarrow{\text{create\_vector\_store}} \text{Vector Database}$$

2. **Why use `if __name__ == "__main__":`?**
   - In Python, every file has a built-in variable called `__name__`.
   - **When executed directly:** (`python ingestion_pipeline.py`), Python sets `__name__ = "__main__"`. The condition is `True`, so `main()` runs and rebuilds the database.
   - **When imported into another file:** (e.g., `from ingestion_pipeline import load_documents` inside a future script or web app), Python sets `__name__ = "ingestion_pipeline"`. The condition is `False`, so `main()` **does not run automatically**.
   - This prevents accidental database rebuilds when simply importing helper functions.

---

## 📊 Summary Table for Quick Revision

| Step | Function | Key Input | Key Output | Core Technology |
| :--- | :--- | :--- | :--- | :--- |
| **1. Extract** | `load_documents()` | `docs/` folder | `List[Document]` | `DirectoryLoader`, `TextLoader`, `PyPDFLoader` |
| **2. Transform** | `split_documents()` | `List[Document]` | `List[Chunks]` (546) | `RecursiveCharacterTextSplitter` (1000/100) |
| **3. Load** | `create_vector_store()` | `List[Chunks]` | Persistent DB | `HuggingFaceEmbeddings` + `ChromaDB` (Cosine) |
| **4. Execute** | `main()` | Terminal command | End-to-end DB | Python entry point idiom (`__name__`) |
