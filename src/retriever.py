from typing import List, Dict
from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from vector_db import VectorDatabase
from keyword_db import KeywordDatabase
from reranker import Reranker

class AdvancedRetriever:
    def __init__(self, vector_store: FAISS, keyword_db: KeywordDatabase):
        self.vector_store = vector_store
        self.keyword_db = keyword_db
        self.reranker = Reranker() 

    def _reciprocal_rank_fusion(self, results: List[List[Document]], k: int = 60) -> List[Document]:
        fused_scores: Dict[str, float] = {}
        unique_documents: Dict[str, Document] = {}
        for ranked_list in results:
            for rank, doc in enumerate(ranked_list, start=1):
                doc_id = doc.page_content + doc.metadata.get('source', '')
                if doc_id not in unique_documents:
                    unique_documents[doc_id] = doc
                score = 1.0 / (k + rank)
                fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + score
        sorted_doc_ids = sorted(fused_scores.keys(), key=lambda doc_id: fused_scores[doc_id], reverse=True)
        return [unique_documents[doc_id] for doc_id in sorted_doc_ids]

    def retrieve(self, query: str, k_semantic: int = 10, k_keyword: int = 5, k_fusion: int = 10, k_final: int = 8, k: int = None) -> List[Document]:
        if k is not None:
            k_final = k
        semantic_results = self.vector_store.similarity_search(query, k=k_semantic)
        keyword_results = self.keyword_db.retrieve(query, k=k_keyword)
        fused_results = self._reciprocal_rank_fusion([semantic_results, keyword_results])
        results_for_reranking = fused_results[:k_fusion]
        if not results_for_reranking:
            print("[INFO] No documents found after fusion.")
            return []
        final_docs = self.reranker.rerank(query, results_for_reranking, k=k_final)
        return final_docs