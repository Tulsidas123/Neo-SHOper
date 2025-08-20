from typing import List, Dict
from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from vector_db import VectorDatabase
from keyword_db import KeywordDatabase
from reranker import Reranker

class AdvancedRetriever:
    """
    An advanced retriever that implements a full RAG pipeline:
    1. Dual retrieval from a semantic (FAISS) and keyword (TF-IDF) index.
    2. Reciprocal Rank Fusion (RRF) to combine results.
    3. Reranking of the fused results using a cross-encoder model.
    """
    def __init__(self, vector_store: FAISS, keyword_db: KeywordDatabase):
        """
        Initializes the retriever with both a vector store and a keyword database.
        Args:
            vector_store (FAISS): The FAISS index for semantic search.
            keyword_db (KeywordDatabase): The TF-IDF index for keyword search.
        """
        self.vector_store = vector_store
        self.keyword_db = keyword_db
        self.reranker = Reranker() 

    def _reciprocal_rank_fusion(self, results: List[List[Document]], k: int = 60) -> List[Document]:
        """
        Performs Reciprocal Rank Fusion on multiple ranked lists of documents.
        Args:
            results (List[List[Document]]): A list of ranked document lists.
            k (int): A constant to control the weight of top-ranked results.
        Returns:
            List[Document]: A single, fused, and re-ranked list of documents.
        """
        fused_scores: Dict[str, float] = {}
        # Keep track of unique documents and their metadata
        unique_documents: Dict[str, Document] = {}
        for ranked_list in results:
            for rank, doc in enumerate(ranked_list, start=1):
                # Use a unique identifier for the document (e.g., a combination of source and content)
                doc_id = doc.page_content + doc.metadata.get('source', '')
                if doc_id not in unique_documents:
                    unique_documents[doc_id] = doc
                # Calculate RRF score
                score = 1.0 / (k + rank)
                fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + score

        # Sort documents by their fused scores in descending order
        sorted_doc_ids = sorted(fused_scores.keys(), key=lambda doc_id: fused_scores[doc_id], reverse=True)
        return [unique_documents[doc_id] for doc_id in sorted_doc_ids]

    def retrieve(self, query: str, k_semantic: int = 10, k_keyword: int = 5, k_fusion: int = 10, k_final: int = 8, k: int = None) -> List[Document]:
        """
        Retrieves and re-ranks documents using a multi-stage approach.
        1. Retrieves from semantic and keyword indexes.
        2. Fuses the results using RRF.
        3. Reranks the top fused results.
        4. Returns the final top-k documents.
        Args:
            query (str): The user's search query.
            k_semantic (int): Number of documents to retrieve from semantic search.
            k_keyword (int): Number of documents to retrieve from keyword search.
            k_fusion (int): Number of documents to keep after rank fusion.
            k_final (int): The final number of documents to return after reranking.
        Returns:
            List[Document]: The final list of the most relevant documents.
        """
        if k is not None:
            k_final = k

        # print(f"[INFO] Retrieving {k_semantic} documents from FAISS...")
        semantic_results = self.vector_store.similarity_search(query, k=k_semantic)
        # print(f"[INFO] Retrieving {k_keyword} documents from TF-IDF...")
        keyword_results = self.keyword_db.retrieve(query, k=k_keyword)
        fused_results = self._reciprocal_rank_fusion([semantic_results, keyword_results])
        results_for_reranking = fused_results[:k_fusion]
        if not results_for_reranking:
            print("[INFO] No documents found after fusion.")
            return []
        # print(f"[INFO] Reranking the top {len(results_for_reranking)} documents...")
        final_docs = self.reranker.rerank(query, results_for_reranking, k=k_final)
        # print(f"[INFO] Final documents retrieved: {len(final_docs)}")
        return final_docs