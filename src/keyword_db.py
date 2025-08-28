import os
import joblib
import pickle
from typing import List
from langchain.schema import Document
from sklearn.feature_extraction.text import TfidfVectorizer

class KeywordDatabase:
    def __init__(self, index_path: str):
        self.index_path = index_path
        self.vectorizer = None
        self.tfidf_matrix = None
        self.documents = None

    def build_or_load_index(self, documents: List[Document]):
        os.makedirs(self.index_path, exist_ok=True)
        vectorizer_path = os.path.join(self.index_path, "tfidf_vectorizer.joblib")
        docs_path = os.path.join(self.index_path, "tfidf_docs.pkl")
        
        if os.path.exists(vectorizer_path) and os.path.exists(docs_path):
            self.vectorizer = joblib.load(vectorizer_path)
            with open(docs_path, "rb") as f:
                self.documents, self.tfidf_matrix = pickle.load(f)
        else:
            texts = [doc.page_content for doc in documents]           # Build a new index
            self.vectorizer = TfidfVectorizer()
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)
            self.documents = documents
            joblib.dump(self.vectorizer, vectorizer_path)
            with open(docs_path, "wb") as f:
                pickle.dump((self.documents, self.tfidf_matrix), f)

    def retrieve(self, query: str, k: int = 10) -> List[Document]:
        if self.vectorizer is None or self.tfidf_matrix is None:
            return []
        query_vector = self.vectorizer.transform([query])
        cosine_similarities = self.tfidf_matrix.dot(query_vector.T).toarray().flatten()
        top_indices = cosine_similarities.argsort()[-k:][::-1]
        return [self.documents[i] for i in top_indices]