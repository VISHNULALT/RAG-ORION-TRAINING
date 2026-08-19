
## Pipeline Flowchart


```text



========================================================================================
 INGESTION PIPELINE (ingestion_pipeline.py)
========================================================================================
   [ Raw Documents ]  --> eg: docs/Google.txt 
          │
          ▼
   [ DirectoryLoader ] --> Loads files with utf-8-sig encoding
          │
          ▼
   [ Text Splitter ]   --> SemanticChunker (Topic-shift via sentence embeddings)
          │
          ▼
   [ Embeddings ]      --> HuggingFace (all-MiniLM-L6-v2) [Local & Free]
          │
          ▼
   [ Vector Database ] --> ChromaDB (persisted at db/chroma_db)



========================================================================================
 RETRIEVAL & GENERATION (retrieval_pipeline.py)
========================================================================================
   [ User Query ]      
          │
          ▼
   [ Query Embedding ] --> Converted to vector using all-MiniLM-L6-v2
          │
          ▼
   [ Vector Search ]   --> Cosine Similarity Search in ChromaDB (Top-7 Chunks)
          │
          ▼
   [ Prompt Assembly ] --> Injects retrieved context + anti-hallucination rules
          │
          ▼
   [ Groq LLM ]        --> llama-3.3-70b-versatile
          │
          ▼
   [ Final Answer ]    --> Grounded answer based strictly on documents




========================================================================================
 CONVERSATIONAL MEMORY (chat_history.py)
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

---------------------------------------------------------------------------------------------------------------------------------------------

