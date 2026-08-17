# 📋 Project Roadmap & TODO List

## ✅ Completed
- [x] Set up Python virtual environment (`venv`)
- [x] Build document ingestion pipeline with `DirectoryLoader` and `utf-8-sig`
- [x] Implement semantic chunking with `RecursiveCharacterTextSplitter`
- [x] Configure free local vector embeddings with Hugging Face `all-MiniLM-L6-v2`
- [x] Set up ChromaDB with clean rebuild logic
- [x] Build query retrieval pipeline with Groq / Llama 3.1
- [x] Add multi-turn conversational memory and query rewriting in `chat_history.py`
- [x] Add PDF document support (`PyPDFLoader`) with multi-format ingestion

---

## 🚀 In Progress / Next Up
- [ ] Add source citation metadata in chat answers
- [ ] Build a Streamlit web chat UI with real-time streaming

---

## 🔮 Future Enhancements
- [ ] Implement Hybrid Search (BM25 Keyword + Dense Vector)
- [ ] Add Cross-Encoder Re-ranking (`bge-reranker`)
- [ ] Export conversation history to file
