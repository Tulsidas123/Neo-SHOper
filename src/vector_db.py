import os
from typing import List
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

class VectorDatabase:
    def __init__(self, index_path: str, embedding_model: str = "all-MiniLM-L6-v2"):
        self.index_path = index_path
        self.embedding_model_name = embedding_model
        self.embedding_function = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        print(f"[INFO] VectorDatabase initialized with model: {self.embedding_model_name}")

    def build_or_load_index(self, documents: List[Document]) -> FAISS:
        if os.path.isdir(self.index_path) and os.listdir(self.index_path):
            vector_store = FAISS.load_local(self.index_path, self.embedding_function, allow_dangerous_deserialization=True,)
            return vector_store
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = text_splitter.split_documents(documents)
        vector_store = FAISS.from_documents(chunks, self.embedding_function)
        vector_store.save_local(self.index_path)     
        return vector_store
    



















