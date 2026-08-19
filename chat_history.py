import sys
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_groq import ChatGroq

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

persistent_directory = "db/chroma_db"

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}  
)

model = ChatGroq(model="openai/gpt-oss-120b")

chat_history = []

def ask_question(user_question):
    print(f"\n--- You asked: {user_question} ---")
    
    if chat_history:

        messages = [
            SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewritten question."),
        ] + chat_history + [
            HumanMessage(content=f"New question: {user_question}")
        ]
        
        result = model.invoke(messages)
        search_question = result.content.strip()
        print(f"Searching for: {search_question}")
    else:
        search_question = user_question
    
    retriever = db.as_retriever(search_kwargs={"k": 7})
    docs = retriever.invoke(search_question)
    

    import os
    formatted_docs = []
    for doc in docs:
        src_name = os.path.basename(doc.metadata.get("source", "Unknown"))
        page_num = doc.metadata.get("page")
        page_tag = f" (Page {page_num + 1})" if page_num is not None else ""
        formatted_docs.append(f"[{src_name}{page_tag}]:\n{doc.page_content}")

    docs_text = "\n\n".join(formatted_docs)
    
    combined_input = f"""Based on the following documents, please answer this question: {user_question}

Documents:
{docs_text}

Please provide a clear, helpful answer using only the information from these documents. Whenever you reference information from a document or PDF, cite the document name and page number (e.g. [Captain_america.pdf, Page 4]). If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
"""
    

    messages = [
        SystemMessage(content="You are a helpful assistant that answers questions based on provided documents and conversation history."),
    ] + chat_history + [
        HumanMessage(content=combined_input)
    ]
    
    result = model.invoke(messages)
    answer = result.content

    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))
    
    print(f"\nAnswer: {answer}\n")
    return answer


def start_chat():
    print("Ask me questions! Type 'quit' to exit.")
    
    while True:
        question = input("\nYour question: ")
        
        if question.lower() == 'quit':
            print("Goodbye!")
            break
            
        ask_question(question)

if __name__ == "__main__":
    start_chat()