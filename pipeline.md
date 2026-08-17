# 🧠 RAG (Retrieval-Augmented Generation) Architecture & Pipeline

This document details the end-to-end architecture and data flow of our local RAG pipeline.

---

## 📊 Pipeline Flowchart

```text
========================================================================================
1. INGESTION PIPELINE (ingestion_pipeline.py)
========================================================================================
   [ Raw Documents ]  --> docs/Google.txt & docs/microsoft.txt
          │
          ▼
   [ DirectoryLoader ] --> Loads files with utf-8-sig encoding
          │
          ▼
   [ Text Splitter ]   --> RecursiveCharacterTextSplitter (1000 chars)
          │
          ▼
   [ Embeddings ]      --> HuggingFace (all-MiniLM-L6-v2) [Local & Free]
          │
          ▼
   [ Vector Database ] --> ChromaDB (persisted at db/chroma_db)


========================================================================================
2. RETRIEVAL & GENERATION (retrieval_pipeline.py)
========================================================================================
   [ User Query ]      --> "Who founded Google?"
          │
          ▼
   [ Query Embedding ] --> Converted to vector using all-MiniLM-L6-v2
          │
          ▼
   [ Vector Search ]   --> Cosine Similarity Search in ChromaDB (Top-5 Chunks)
          │
          ▼
   [ Prompt Assembly ] --> Injects retrieved context + anti-hallucination rules
          │
          ▼
   [ Groq LLM ]        --> Meta Llama 3.1 8B Instant (~500+ tokens/sec)
          │
          ▼
   [ Final Answer ]    --> Grounded answer based strictly on documents


========================================================================================
3. CONVERSATIONAL MEMORY (chat_history.py)
========================================================================================
   [ Follow-up Query ] --> "Where did they meet?"
          │
          ▼
   [ Query Rewriter ]  --> AI rewrites using chat history:
                           "Where did Larry Page and Sergey Brin meet?"
          │
          ▼
   [ Vector Search ]   --> Searches ChromaDB with the standalone query
          │
          ▼
   [ Multi-turn Chat ] --> Generates answer & appends (Human + AI) to history
========================================================================================
```

---

## 🛠️ Pipeline Stages Explained

### 1. Ingestion Pipeline ([`ingestion_pipeline.py`](file:///c:/Users/Vishnu/Desktop/ORION/GEN%20AI/RAG/ingestion_pipeline.py))
- **Loading:** Loads documents from [`docs/`](file:///c:/Users/Vishnu/Desktop/ORION/GEN%20AI/RAG/docs) using `DirectoryLoader` with `utf-8-sig` encoding (prevents Windows Unicode and BOM issues).
- **Chunking:** Splits documents into 1,000-character pieces using `RecursiveCharacterTextSplitter` (splits cleanly by paragraphs $\rightarrow$ sentences $\rightarrow$ words).
- **Embedding:** Converts each text chunk into numerical vector embeddings using **HuggingFace `all-MiniLM-L6-v2`** (100% free, runs locally on CPU).
- **Storage:** Cleans old indexes with `shutil.rmtree` and persists fresh vectors into **ChromaDB** at [`db/chroma_db`](file:///c:/Users/Vishnu/Desktop/ORION/GEN%20AI/RAG/db/chroma_db).

---

### 2. Retrieval & Generation Pipeline ([`retrieval_pipeline.py`](file:///c:/Users/Vishnu/Desktop/ORION/GEN%20AI/RAG/retrieval_pipeline.py))
- **Query Embedding:** Converts the user query into the identical vector space.
- **Similarity Search:** Retrieves the top $k=5$ most relevant chunks using cosine similarity.
- **Defensive Prompting:** Injects the retrieved chunks into a prompt that instructs the model to answer *strictly* using the provided documents to prevent hallucinations.
- **Generation:** Generates answers instantly using **Groq (`llama-3.1-8b-instant`)**.

---

### 3. Conversational Memory ([`chat_history.py`](file:///c:/Users/Vishnu/Desktop/ORION/GEN%20AI/RAG/chat_history.py))
- **Contextual Query Rewriting:** Uses the LLM to rewrite ambiguous follow-up questions containing pronouns (e.g., *"Where did they meet?"*) into clear, standalone search queries before searching the vector database.
- **History Tracking:** Appends `HumanMessage` and `AIMessage` pairs to maintain a coherent multi-turn conversation.

---

## 🧰 Technology Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Framework** | [LangChain](https://www.langchain.com/) | End-to-end orchestration |
| **Vector DB** | [ChromaDB](https://www.trychroma.com/) | Local vector indexing and storage |
| **Embeddings** | [HuggingFace `all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 100% Free local CPU vector embeddings |
| **LLM Provider** | [Groq](https://console.groq.com/) | Ultra-fast inference engine (~500+ tok/s) |
| **Model** | [Meta Llama 3.1 8B Instant](https://llama.meta.com/) | Question answering & Query contextualization |
