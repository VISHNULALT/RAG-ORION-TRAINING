import os
import streamlit as st
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_groq import ChatGroq

# Import backend logic directly from your existing pipeline files
from ingestion_pipeline import load_documents, split_documents, create_vector_store
from chat_history import db

# Page configuration
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="🧠",
    layout="wide"
)

DOCS_DIR = "docs"
os.makedirs(DOCS_DIR, exist_ok=True)


# ==========================================
# 1. Sidebar: Document Management
# ==========================================
with st.sidebar:
    st.title("📂 Document Hub")
    st.caption("Manage your knowledge base")

    # API Status indicator
    if os.getenv("GROQ_API_KEY"):
        st.success("✅ Connected to Groq LLM")
    else:
        st.error("❌ GROQ_API_KEY missing in .env")

    st.divider()

    # Model Settings
    st.subheader("🤖 Model Selection")
    selected_model_name = st.selectbox(
        "Select Groq Model",
        options=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        index=0,
        help="gpt-oss-120b is high-accuracy (120B), gpt-oss-20b is faster."
    )
    llm = ChatGroq(model=selected_model_name)

    st.divider()

    # Upload new documents
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload .txt or .pdf files",
        type=["txt", "pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for file in uploaded_files:
            save_path = os.path.join(DOCS_DIR, file.name)
            with open(save_path, "wb") as f:
                f.write(file.getbuffer())
        st.success(f"Saved {len(uploaded_files)} file(s) to docs/!")

    # Ingestion button
    if st.button("🔄 Rebuild Vector Database", use_container_width=True):
        with st.spinner("Processing documents and creating embeddings..."):
            try:
                raw_docs = load_documents(docs_path=DOCS_DIR)
                chunks = split_documents(raw_docs)
                create_vector_store(chunks)
                st.success(f"Indexed {len(chunks)} chunks into ChromaDB!")
                st.rerun()
            except Exception as e:
                st.error(f"Error during ingestion: {e}")

    st.divider()

    # List active documents
    st.subheader("Active Documents in `docs/`:")
    active_docs = os.listdir(DOCS_DIR)
    if active_docs:
        for doc in active_docs:
            st.text(f"📄 {doc}")
    else:
        st.info("No documents found in docs/ folder.")

    st.divider()

    # Retrieval Settings
    st.subheader("⚙️ Retrieval Settings")
    top_k = st.slider("Top Chunks to Retrieve (k)", min_value=1, max_value=15, value=7, step=1)

    st.divider()

    # Clear chat button
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history_llm = []
        st.rerun()


# ==========================================
# 2. Main Chat Interface
# ==========================================
st.title("🧠 Local RAG Assistant")
st.markdown("Ask questions grounded strictly in your indexed documents (`.txt` and `.pdf`).")

# Initialize conversation memory in session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history_llm" not in st.session_state:
    st.session_state.chat_history_llm = []

# Display previous conversation messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 View Retrieved Sources"):
                for idx, src in enumerate(msg["sources"], 1):
                    st.markdown(f"**Source {idx}:** `{src['source']}`")
                    st.caption(src["content"])
                    st.divider()

# Handle new user question
if prompt := st.chat_input("Ask a question about your documents..."):
    # 1. Display user query in chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Step 1: Question Rewriting (using recent conversation history window)
    recent_history = st.session_state.chat_history_llm[-6:]

    if recent_history:
        rewrite_messages = [
            SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewritten question."),
        ] + recent_history + [
            HumanMessage(content=f"New question: {prompt}")
        ]
        rewrite_result = llm.invoke(rewrite_messages)
        search_query = rewrite_result.content.strip()
    else:
        search_query = prompt

    # 3. Step 2: Vector Search in ChromaDB
    retriever = db.as_retriever(search_kwargs={"k": top_k})
    retrieved_docs = retriever.invoke(search_query)

    # Format context with source and page metadata
    formatted_docs = []
    for doc in retrieved_docs:
        src_raw = doc.metadata.get("source", "Unknown")
        src_name = os.path.basename(src_raw)
        page_num = doc.metadata.get("page")
        page_tag = f" (Page {page_num + 1})" if page_num is not None else ""
        formatted_docs.append(f"[{src_name}{page_tag}]:\n{doc.page_content}")

    docs_text = "\n\n".join(formatted_docs)
    combined_input = f"""Based on the following documents, please answer this question: {prompt}

Documents:
{docs_text}

Please provide a clear, helpful answer using only the information from these documents. Whenever you reference information from a document or PDF, cite the document name and page number (e.g. [Captain_america.pdf, Page 4]). If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
"""

    # 4. Step 3: Prepare LLM messages
    llm_messages = [
        SystemMessage(content="You are a helpful assistant that answers questions based on provided documents and conversation history."),
    ] + recent_history + [
        HumanMessage(content=combined_input)
    ]

    # 5. Step 4: Stream response live to UI
    with st.chat_message("assistant"):
        response_container = st.empty()
        full_response = ""

        for chunk in llm.stream(llm_messages):
            full_response += chunk.content
            response_container.markdown(full_response + "▌")
        response_container.markdown(full_response)

        # 6. Show source citations
        sources_data = []
        for doc in retrieved_docs:
            src_raw = doc.metadata.get("source", "Unknown")
            src_name = os.path.basename(src_raw)
            page_num = doc.metadata.get("page")
            page_tag = f" (Page {page_num + 1})" if page_num is not None else ""
            sources_data.append({
                "source": f"{src_name}{page_tag}",
                "content": doc.page_content
            })

        with st.expander("📚 View Retrieved Sources"):
            for idx, src in enumerate(sources_data, 1):
                st.markdown(f"**Source {idx}:** `{src['source']}`")
                st.caption(src["content"])
                st.divider()

    # 7. Step 5: Save conversation to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "sources": sources_data
    })
    st.session_state.chat_history_llm.append(HumanMessage(content=prompt))
    st.session_state.chat_history_llm.append(AIMessage(content=full_response))
