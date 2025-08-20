import os
import joblib
import pickle
from typing import List
from langchain.schema import Document
from sklearn.feature_extraction.text import TfidfVectorizer

class KeywordDatabase:
    """
    Manages the creation, loading, and saving of a TF-IDF index for keyword-based search.
    """
    def __init__(self, index_path: str):
        self.index_path = index_path
        self.vectorizer = None
        self.tfidf_matrix = None
        self.documents = None

    def build_or_load_index(self, documents: List[Document]):
        """
        Builds a new TF-IDF index from documents or loads an existing one.
        Args:
            documents (List[Document]): A list of documents to index.
        """
        os.makedirs(self.index_path, exist_ok=True)
        vectorizer_path = os.path.join(self.index_path, "tfidf_vectorizer.joblib")
        docs_path = os.path.join(self.index_path, "tfidf_docs.pkl")
        
        if os.path.exists(vectorizer_path) and os.path.exists(docs_path):
            # Load existing index
            self.vectorizer = joblib.load(vectorizer_path)
            with open(docs_path, "rb") as f:
                self.documents, self.tfidf_matrix = pickle.load(f)
            print("[INFO] TF-IDF index loaded successfully.")
        else:
            # Build a new index
            texts = [doc.page_content for doc in documents]
            self.vectorizer = TfidfVectorizer()
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)
            self.documents = documents
            # Save the new index
            joblib.dump(self.vectorizer, vectorizer_path)
            with open(docs_path, "wb") as f:
                pickle.dump((self.documents, self.tfidf_matrix), f)
            print("[INFO] New TF-IDF index built and saved successfully.")

    def retrieve(self, query: str, k: int = 10) -> List[Document]:
        """
        Retrieves top-k documents based on TF-IDF similarity to the query.
        Args:
            query (str): The user query string.
            k (int): The number of documents to retrieve.
        Returns:
            List[Document]: The top-k documents.
        """
        if self.vectorizer is None or self.tfidf_matrix is None:
            return []
        
        query_vector = self.vectorizer.transform([query])
        # Calculate cosine similarity between query and document vectors
        cosine_similarities = self.tfidf_matrix.dot(query_vector.T).toarray().flatten()
        # Get the top-k document indices
        top_indices = cosine_similarities.argsort()[-k:][::-1]
        # Retrieve and return the documents
        return [self.documents[i] for i in top_indices]