import os
import pandas as pd
from langchain_community.document_loaders import (
    PyPDFLoader, 
    TextLoader, 
    UnstructuredWordDocumentLoader,
    CSVLoader,
    UnstructuredExcelLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

def load_documents(data_dir):
    documents = []
    for file in os.listdir(data_dir):
        file_path = os.path.join(data_dir, file)
        ext = file.split('.')[-1].lower()
        
        if file.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
            new_docs = loader.load()
        elif file.endswith('.docx'):
            loader = UnstructuredWordDocumentLoader(file_path)
            new_docs = loader.load()
        elif file.endswith('.txt'):
            loader = TextLoader(file_path, encoding='utf-8')
            new_docs = loader.load()
        elif file.endswith('.csv'):
            loader = CSVLoader(file_path)
            new_docs = loader.load()
        elif file.endswith('.xlsx') or file.endswith('.xls'):
            loader = UnstructuredExcelLoader(file_path)
            new_docs = loader.load()
        else:
            continue
            
        # Add file_type to metadata for filtering bonus
        for doc in new_docs:
            doc.metadata["file_type"] = ext
            doc.metadata["source_file"] = file
        documents.extend(new_docs)
    return documents

def create_vector_store(data_dir, index_path="faiss_index"):
    print("Loading documents...")
    docs = load_documents(data_dir)
    
    print(f"Splitting {len(docs)} documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)
    
    print(f"Creating embeddings for {len(chunks)} chunks...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("Storing in FAISS...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(index_path)
    print(f"FAISS index saved to {index_path}")

if __name__ == "__main__":
    DATA_DIR = "data"
    IF_NOT_EXISTS_CREATE = "faiss_index"
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    create_vector_store(DATA_DIR)
