from typing import List, Tuple
from langchain.schema import Document
from sentence_transformers import CrossEncoder
class Reranker:
    """
    A reranker that uses a Hugging Face cross-encoder model to re-score documents
    based on a query.
    """
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initializes the reranker with a specified Hugging Face model.
        Args:
            model_name (str): The name of the cross-encoder model to use.
        """
        self.model = CrossEncoder(model_name)
        print("[INFO] Reranker initialized successfully.")

    def rerank(self, query: str, documents: List[Document], k: int = 5) -> List[Document]:
        """
        Re-ranks a list of documents based on a query and returns the top k.
        Args:
            query (str): The user's query.
            documents (List[Document]): A list of documents to be reranked.
            k (int): The number of top documents to return after reranking.
        Returns:
            List[Document]: The top-k documents sorted by relevance score.
        """
        if not documents:
            return []
        # Create pairs of (query, document_content) for the cross-encoder
        document_contents = [doc.page_content for doc in documents]
        sentence_pairs = [[query, doc] for doc in document_contents]
        # Predict scores for each pair
        scores = self.model.predict(sentence_pairs)
        # Combine documents with their scores
        scored_documents = list(zip(documents, scores))
        # Sort documents by score in descending order
        scored_documents.sort(key=lambda x: x[1], reverse=True)
        # Return the top k documents
        return [doc for doc, score in scored_documents[:k]]