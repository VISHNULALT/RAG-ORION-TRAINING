# RAG Pipeline & Tech Stack
---

## Pipeline Flowchart

```text
========================================================================================
 1. INGESTION PIPELINE (ingestion_pipeline.py)
========================================================================================
   [ Raw Documents ]  --> docs/*.pdf & docs/*.txt
          │
          ▼
   [ Document Loaders ] --> PyPDFLoader & DirectoryLoader
          │
          ▼
   [ Text Splitter ]    --> Semantic Chunker + Recursive Character Splitter
          │
          ▼
   [ Embeddings ]       --> HuggingFace all-MiniLM-L6-v2 (Local)
          │
          ▼
   [ Vector Database ]  --> ChromaDB (db/chroma_db)

========================================================================================
 2. RETRIEVAL & GENERATION (retrieval_pipeline.py)
========================================================================================
   [ User Query ]      
          │
          ▼
   [ Query Embedding ]  --> all-MiniLM-L6-v2
          │
          ▼
   [ Vector Search ]    --> Cosine Similarity in ChromaDB (Top-k)
          │
          ▼
   [ Prompt Assembly ]  --> Retrieved Context + Citation Rules
          │
          ▼
   [ Groq LLM ]         --> openai/gpt-oss-120b
          │
          ▼
   [ Final Answer ]     --> Grounded Answer with Source Citations

========================================================================================
 3. CONVERSATIONAL MEMORY (chat_history.py & app.py)
========================================================================================
   [ Follow-up Query ]  --> "Where did they meet?"
          │
          ▼
   [ Query Rewriter ]   --> AI rewrites: "Where did Larry Page and Sergey Brin meet?"
          │
          ▼
   [ Vector Search ]    --> Queries ChromaDB with standalone rewritten question
          │
          ▼
   [ Multi-turn Chat ]  --> Generates answer & appends to chat history
========================================================================================
```



## Tech Stack

- **Language:** Python
- **Framework:** LangChain
- **LLM Provider:** Groq
- **Models:** openai/gpt-oss-120b
- **Embeddings:** HuggingFace all-MiniLM-L6-v2
- **Vector DB:** ChromaDB
- **Text Chunking:** Semantic Chunker + Recursive Character Splitter
- **Document Loaders:** PyPDFLoader (.pdf), DirectoryLoader (.txt)
- **Frontend / UI:** Streamlit

