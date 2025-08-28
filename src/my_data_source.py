import os
import json
import logging
from typing import List, Dict
from dataclasses import dataclass
from teams.ai.tokenizers import Tokenizer
from teams.ai.data_sources import DataSource
from teams.state.state import TurnContext
from teams.state.memory import Memory
from langchain.prompts import PromptTemplate
from langchain.schema import Document

from config import Config 
from mcp_connector import MCPExcelConnector
from vector_db import VectorDatabase
from keyword_db import KeywordDatabase
from retriever import AdvancedRetriever
from Search_tool import GoogleSearchTool 
from sentence_transformers import SentenceTransformer
import numpy as np
@dataclass
class Result:
    output: str
    length: int
    too_long: bool

class MyDataSource(DataSource):
    """
    An integrated data source for a RAG pipeline that uses both a private knowledge base 
    and a Google Search fallback for external queries.
    """
    BASE_DIR = os.path.dirname(__file__)
    DATA_DIR = os.path.join(BASE_DIR, "data")
    VECTOR_DIR = os.path.join(BASE_DIR, "faiss_index")
    KEYWORD_DIR = os.path.join(BASE_DIR, "tfidf_index")

    def __init__(self, name: str = "ExcelKB"):
        super().__init__()
        self._name = name    
        
        os.makedirs(self.DATA_DIR, exist_ok=True)
        os.makedirs(self.VECTOR_DIR, exist_ok=True)
        os.makedirs(self.KEYWORD_DIR, exist_ok=True)

        self.mcp_connector = MCPExcelConnector(data_dir=self.DATA_DIR)
        all_documents = self.mcp_connector.get_all_documents()
        
        # print("[INFO] Enriching document chunks with context...")
        enriched_documents = self._enrich_documents(all_documents)

        self.vector_db_manager = VectorDatabase(index_path=self.VECTOR_DIR)  
        self.vector_store = self.vector_db_manager.build_or_load_index(enriched_documents)
        
        self.keyword_db_manager = KeywordDatabase(index_path=self.KEYWORD_DIR)
        self.keyword_db_manager.build_or_load_index(enriched_documents)

        self.internal_retriever = AdvancedRetriever(vector_store=self.vector_store,keyword_db=self.keyword_db_manager)       
            
        # Initialize Google Search tool
        self.config = Config()
        self.Search_tool = GoogleSearchTool(self.config.GOOGLE_API_KEY, self.config.GOOGLE_CSE_ID)

        print("--- MyDataSource Initialization Complete ---")

    def _enrich_documents(self, documents: List[Document]) -> List[Document]:
        context_prompt_template = PromptTemplate.from_template(
            "The following is a section of a larger document. "
            "Please summarize this section in the context of the overall document. "
            "Section:\n{text}\n\nSummary:"
        )
        enriched_docs = []
        for doc in documents:
            enriched_content = f"Contextual Summary: {doc.page_content}"
            enriched_docs.append(Document(page_content=enriched_content, metadata=doc.metadata))
        return enriched_docs

    @property
    def name(self) -> str:
        return self._name
    async def render_data(self, context: TurnContext, memory: Memory, tokenizer: Tokenizer, max_tokens: int) -> Result:
        """
        Renders the retrieved data as context for the AI model, with sophisticated fallback pipeline.
        """
        query = memory.get("temp.input")      
        if not query:
            return Result(output="", length=0, too_long=False)

        docs = []
        response_source = None
    
        if self.internal_retriever:
            # logging.info(f"[INFO] Attempting to retrieve from internal knowledge base for query: '{query}'")
            query_variations = [query]  # query_variations = self._expand_medical_query(query)
            best_docs = []
            best_relevance_score = 0.0
            for i, variant_query in enumerate(query_variations):
                if i > 0:
                    logging.info(f"[INFO] Trying query variation: '{variant_query}'")
            
                variant_docs = self.internal_retriever.retrieve(variant_query, k=8)
            
                if variant_docs:
                    relevance_score = self._calculate_comprehensive_relevance(variant_docs, query)
                    if relevance_score > best_relevance_score:
                        best_docs = variant_docs
                        best_relevance_score = relevance_score
        
            # Use best results if they meet relevance criteria
            if best_docs and self._are_results_relevant_advanced(best_docs, query, best_relevance_score):
                docs = best_docs
                response_source = "knowledge_base"
                # logging.info(f"[INFO] Found {len(docs)} relevant documents from internal knowledge base (score: {best_relevance_score:.3f}).")
            else:
                # if best_docs:
                #     logging.info(f"[INFO] Internal retriever returned {len(best_docs)} documents but they appear irrelevant (score: {best_relevance_score:.3f}).")
                # else:
                #     logging.info(f"[INFO] Internal retriever returned no documents.")
            
                # logging.info(f"[INFO] Falling back to Google Search for query: '{query}'")
                docs = self.Search_tool.search(query, num_results=5)
                # if docs:
                response_source = "google_search"
                #     logging.info(f"[INFO] Found {len(docs)} documents from Google Search.")
                # else:
                #     logging.info(f"[INFO] Google Search returned no results.")
        else:
            # logging.info(f"[INFO] No internal retriever available. Using Google Search directly.")
            docs = self.Search_tool.search(query, num_results=5)
            response_source = "google_search"

        # Log response source
        if response_source == "knowledge_base":
            print("[RESPONSE SOURCE] Response generated from Internal Knowledge Base.")
        elif response_source == "google_search":
            print("[RESPONSE SOURCE] Response generated from Google Search.")
        else:
            print("[RESPONSE SOURCE] No relevant sources found.")
    
        if not docs:
            # logging.info("[INFO] No relevant documents found from any source.")
            return Result(output="", length=0, too_long=False)

        # Build context with source identification
        context_parts = []
        total_tokens = 0
    
        # Add source identifier to context
        if response_source == "knowledge_base":
            context_parts.append("<internal_context>")
        elif response_source == "google_search":
            context_parts.append("<external_context>")

        for d in docs:
            # Handle different metadata structures
            if response_source == "knowledge_base":
                source_info = d.metadata.get('source', 'Unknown Internal Source')
            else:
                source_info = d.metadata.get('source', d.metadata.get('title', 'Unknown External Source'))
        
            doc_str = f"[{source_info}] {d.page_content}"
            tokens = tokenizer.encode(doc_str)        
        
            if total_tokens + len(tokens) > max_tokens:
                break          
        
            context_parts.append(doc_str)
            total_tokens += len(tokens)

        # Close context tags
        if response_source == "knowledge_base":
            context_parts.append("</internal_context>")
        elif response_source == "google_search":
            context_parts.append("</external_context>")

        output = f"<context>\n{chr(10).join(context_parts)}\n</context>"
        return Result(output=output, length=total_tokens, too_long=(total_tokens >= max_tokens))


    def _calculate_comprehensive_relevance(self, docs: List, query: str) -> float:
        """Calculate comprehensive relevance score using multiple methods"""
        if not docs:
            return 0.0
        # Initialize scores
        similarity_score = 0.0
        coherence_score = 0.0
        similarity_score = self._get_semantic_similarity_score(docs, query) 
        coherence_score = self._get_coherence_score(docs, query) 
        overall_score = (similarity_score * 0.7 + coherence_score * 0.3)
        return overall_score


    def _get_semantic_similarity_score(self, docs: List, query: str) -> float:
        """Calculate semantic similarity using sentence transformers"""
        model = SentenceTransformer('all-MiniLM-L6-v2')
        query_embedding = model.encode(query, convert_to_tensor=False)
        max_similarity = 0.0
        for doc in docs[:3]: #3
            doc_embedding = doc.metadata.get('embedding')
            if doc_embedding is None:
                doc_embedding = model.encode(doc.page_content[:], convert_to_tensor=False) #512
            else:
                doc_embedding = np.array(doc_embedding)
            similarity = float(np.dot(query_embedding, doc_embedding) / (np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)))
            max_similarity = max(max_similarity, similarity)
        return max_similarity

    def _get_coherence_score(self, docs: List, query: str) -> float:
        """Calculate semantic coherence between query and documents"""
        model = SentenceTransformer('all-MiniLM-L6-v2')
        all_texts = [query] + [doc.page_content[:256] for doc in docs[:3]] #256,3
        embeddings = model.encode(all_texts, convert_to_tensor=False)
        query_emb = embeddings[0]
        doc_embs = embeddings[1:]
        similarities = [float(np.dot(query_emb, doc_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(doc_emb))) for doc_emb in doc_embs]
        return np.mean(similarities) if similarities else 0.0


    def _are_results_relevant_advanced(self, docs: List, query: str, relevance_score: float) -> bool:
        """Advanced relevance checking with multiple criteria"""
        # Multi-threshold approach, Required fine tuning based on how tightly you want to control relevance for respnose from external KB and Google Search
        RELEVANCE_THRESHOLD = 0.6
        MIN_SIMILARITY_THRESHOLD = 0.6
        similarity_score = self._get_semantic_similarity_score(docs, query)
        is_relevant = (relevance_score >= RELEVANCE_THRESHOLD or similarity_score >= MIN_SIMILARITY_THRESHOLD)
        if not is_relevant:
            logging.info(f"[INFO] Relevance check failed - Overall: {relevance_score:.3f}")
        return is_relevant
    





















