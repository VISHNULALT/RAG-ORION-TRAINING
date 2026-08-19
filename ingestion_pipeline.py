import os
import shutil
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

def get_embedding_model(model_name="all-MiniLM-L6-v2"):
    return HuggingFaceEmbeddings(model_name=model_name)

def load_documents(docs_path="docs"):
    print(f"Loading documents from {docs_path}...")
    
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist. Please create it and add your files.")
    
    documents = []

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

from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(documents, embedding_model=None, breakpoint_threshold_type="percentile", breakpoint_threshold_amount=75.0, max_chunk_size=1000, chunk_overlap=100):
    print("Splitting documents into semantic chunks using SemanticChunker...")
    
    if embedding_model is None:
        embedding_model = get_embedding_model()
    
    semantic_splitter = SemanticChunker(
        embeddings=embedding_model,
        breakpoint_threshold_type=breakpoint_threshold_type,
        breakpoint_threshold_amount=breakpoint_threshold_amount
    )
    
    initial_chunks = semantic_splitter.split_documents(documents)
    
    # Secondary safety pass: if any semantic chunk is too large, split it cleanly
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    final_chunks = []
    for chunk in initial_chunks:
        if len(chunk.page_content) > max_chunk_size:
            sub_chunks = fallback_splitter.split_documents([chunk])
            final_chunks.extend(sub_chunks)
        else:
            final_chunks.append(chunk)
            
    print(f"Total semantic chunks created: {len(final_chunks)}")
    return final_chunks

def create_vector_store(chunks, persist_directory="db/chroma_db", embedding_model=None):
    """Create and persist ChromaDB vector store using HuggingFace embeddings"""
    if embedding_model is None:
        embedding_model = get_embedding_model()
    
    if os.path.exists(persist_directory):
        try:
            print(f"Removing old vector store at {persist_directory} for a clean rebuild...")
            shutil.rmtree(persist_directory)
        except Exception as e:
            print(f"Notice: Directory locked by active process, overwriting in-place ({e})")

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
    embedding_model = get_embedding_model()
    documents = load_documents(docs_path="./docs")
    chunks = split_documents(documents, embedding_model=embedding_model)
    vectorstore = create_vector_store(chunks, embedding_model=embedding_model)

if __name__ == "__main__":
    main()