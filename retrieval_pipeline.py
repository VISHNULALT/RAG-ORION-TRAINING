import sys
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

persistent_directory = "db/chroma_db"

# Load embeddings and vector store
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}  
)

# Search for relevant documents
query = "Who were the founders of Google and what was its original name?"

retriever = db.as_retriever(search_kwargs={"k": 7})

relevant_docs = retriever.invoke(query)

print(f"\n User Query: {query}")
# Display results
"""print("--- Context ---")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")
"""

# Combine the query and the relevant document contents with page metadata
import os
formatted_docs = []
for doc in relevant_docs:
    src_name = os.path.basename(doc.metadata.get("source", "Unknown"))
    page_num = doc.metadata.get("page")
    page_tag = f" (Page {page_num + 1})" if page_num is not None else ""
    formatted_docs.append(f"[{src_name}{page_tag}]:\n{doc.page_content}")

docs_text = "\n\n".join(formatted_docs)

combined_input = f"""Based on the following documents, please answer this question: {query}

Documents:
{docs_text}

Please provide a clear, helpful answer using only the information from these documents. Whenever you reference information from a document or PDF, cite the document name and page number (e.g. [Captain_america.pdf, Page 4]). If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
"""

# Create a ChatGroq model
model = ChatGroq(model="openai/gpt-oss-120b")

# Define the messages for the model
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=combined_input),
]

# Invoke the model with the combined input
result = model.invoke(messages)

# Display the full result and content only
print("\n--- Generated Response ---")
print(result.content)
print("\n")