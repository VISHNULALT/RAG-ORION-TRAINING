import os
import shutil
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

def load_documents(docs_path="docs"):
    """Load all .txt and .pdf documents from the docs directory"""
    print(f"Loading documents from {docs_path}...")
    
    # Check if docs directory exists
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

def split_documents(documents, chunk_size=1000, chunk_overlap=100):
    """Split documents into smaller chunks with overlap"""
    print("Splitting documents into chunks...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Total chunks created: {len(chunks)}")
    
    return chunks

def create_vector_store(chunks, persist_directory="db/chroma_db"):
    """Create and persist ChromaDB vector store using HuggingFace embeddings"""
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Remove existing database for a clean rebuild (prevents duplicate chunks)
    if os.path.exists(persist_directory):
        print(f"Removing old vector store at {persist_directory} for a clean rebuild...")
        shutil.rmtree(persist_directory)
    
    # Create ChromaDB vector store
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


def main():
    #loader = DirectoryLoader('./data', glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents = load_documents(docs_path="./docs")
    chunks = split_documents(documents)
    vectorstore = create_vector_store(chunks)


if __name__ == "__main__":
    main()