from typing import List, Tuple
from langchain.schema import Document
from sentence_transformers import CrossEncoder
class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, documents: List[Document], k: int = 5) -> List[Document]:
        if not documents:
            return []
        document_contents = [doc.page_content for doc in documents]
        sentence_pairs = [[query, doc] for doc in document_contents]
        scores = self.model.predict(sentence_pairs)
        scored_documents = list(zip(documents, scores))
        scored_documents.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored_documents[:k]]