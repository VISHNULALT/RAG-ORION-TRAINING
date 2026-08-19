#  Project TODO List

##  Completed
- [x] Set up Python virtual environment (`venv`)
- [x] Build document ingestion pipeline with `DirectoryLoader` and `utf-8-sig`
- [x] Implement semantic chunking with `SemanticChunker` (embedding-distance topic shifts)
- [x] Configure free local vector embeddings with Hugging Face `all-MiniLM-L6-v2`
- [x] Set up ChromaDB with clean rebuild logic
- [x] Build query retrieval pipeline with Groq / Llama 3.1
- [x] Add multi-turn conversational memory and query rewriting in `chat_history.py`
- [x] Add PDF document support (`PyPDFLoader`) with multi-format ingestion
- [x] Add source citation metadata in chat answers
- [x] Build a modular Streamlit web chat UI (`app.py`) with real-time streaming

---

##  Future
- [ ] Export conversation history to file
- [ ] Implement Hybrid Search (BM25 + Vector)





semantic chunking
also answers where wrong,like  uploaded avengers and askedd qn but was ans