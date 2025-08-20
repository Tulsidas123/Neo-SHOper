import os
import json
import asyncio
import pandas as pd
from typing import List, Dict, Any
from dataclasses import dataclass
from datetime import datetime

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (faithfulness, answer_correctness, context_recall, context_precision)
from ragas.llms import LangchainLLMWrapper
from langchain_openai import AzureChatOpenAI  

from my_data_source import MyDataSource
from langchain.schema import Document
from config import Config
from langchain_openai import AzureChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings 
from ragas.embeddings import LangchainEmbeddingsWrapper 
from sentence_transformers import SentenceTransformer


@dataclass
class EvaluationResult:
    """Container for evaluation results"""
    question: str
    answer: str
    contexts: List[str]
    ground_truth: str
    faithfulness_score: float
    answer_correctness_score: float
    context_recall_score: float
    context_precision_score: float


class RAGEvaluator:
    """
    Evaluation framework for RAG system performance using RAGAS metrics.
    Focuses on internal knowledge base evaluation.
    """
    def __init__(self, data_source: MyDataSource):
        self.data_source = data_source
        self.internal_retriever = data_source.internal_retriever
        self.evaluation_results = []

        try:
            # Initialize Langchain's AzureChatOpenAI with your Config details
            self.llm = AzureChatOpenAI(
                azure_endpoint=Config.AZURE_OPENAI_ENDPOINT,
                api_key=Config.AZURE_OPENAI_API_KEY,
                azure_deployment=Config.AZURE_OPENAI_MODEL_DEPLOYMENT_NAME,
                api_version="2024-12-01-preview", 
                temperature=0.0
            )
            # Wrap the LangChain LLM for Ragas to use
            self.ragas_llm_wrapper = LangchainLLMWrapper(self.llm)
            self.embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            self.ragas_embeddings_wrapper = LangchainEmbeddingsWrapper(self.embeddings_model)
            print(f"[INFO] LLM initialized for RAGAS evaluation with Azure OpenAI using deployment: {Config.AZURE_OPENAI_MODEL_DEPLOYMENT_NAME}")
        except Exception as e:
            print(f"[WARNING] Could not initialize Azure OpenAI LLM for Ragas: {e}")
            # self.llm = None
            # self.ragas_llm_wrapper = None
        
        self.qa_pairs = [
            {
                "question": "Which three insurers are explicitly marked 'INN' (in-network) for Dr. Vaughn?",
                "ground_truth": "Blue Cross Blue Shield, Cigna, and UnitedHealthcare (UHC)."
            },
            {
                "question": "According to General guidelines, what should you do with a claim that totals $0.00?",
                "ground_truth": "Do not create or submit the claim."
            },
            {
                "question": "Before posting any J-code, what must be documented in the chart notes?",
                "ground_truth": "The exact number of units; if no units appear, skip the J-code."
            },
             {
                "question": "Should an office-visit CPT be billed when the patient is still in a global surgical period?",
                "ground_truth": "An office-visit CPT should not be billed if the patient is in a global surgical period, unless the DX is different from the surgery and a modifier is used."
            },
            {
                "question": "For Blue Choice plans, which physician must be set as the billing provider?",
                "ground_truth": "The billing provider should be Dr. Ryan V."
            },
            {
                "question": "In commercial insurance acupuncture claims, name two acceptable rendering providers other than Lisa.",
                "ground_truth": "Dr. Ryan V. and Dr. Vaughn are acceptable rendering providers for acupuncture claims."
            },
            {
                "question": "What is the main office phone number listed for Exhale Sinus and Facial Pain Center?",
                "ground_truth": "773-234-5880"
            },
            {
                "question": "For Blue Choice claims, which billing provider name should be used?",
                "ground_truth": "Dr. Ryan V"
            },
            {
                "question": "According to the General Guidelines sheet, what should you do if a patient paid out-of-pocket for acupuncture before the claim is billed?",
                "ground_truth": "Do not bill the insurance; apply the patient payment and close the claim."
            },
             {
                "question": "When billing Medicare for acupuncture (97810, 97811), which rendering provider must be selected and what is the only billable diagnosis code?",
                "ground_truth": "Rendering provider – Dr. Ryan; DX – M54.59."
            },
            {
                "question": "If no referring provider is on file for a commercial consult code, how should the code be changed?",
                "ground_truth": "Change the consult code to an office visit (OV)."
            },
            {
                "question": "Which two CPT codes “cannot be billed together” per the General Guidelines sheet?",
                "ground_truth": "69200 and 69210."
            },
            {
                "question": "During a global period, can you bill an office visit?",
                "ground_truth": "No, Do not bill Office Visit during global period."
            },
            {
                "question": "What instruction is given for claims that show a charge amount of $0?",
                "ground_truth": "Do not create claim for zero dollar."
            },
            {
                "question": "If a consult code 99245 is paired with a purchase provider, what does the guideline instruct?",
                "ground_truth": "99245 cannot be billed with purchase provider."
            },
             {
                "question": "For rendering provider Lisa, when should you avoid creating a claim altogether?",
                "ground_truth": "Do not create claim for rendering provider Lisa” (for unspecified situations per the sheet)"
            },
            {
                "question": "When billing acupuncture to commercial insurance, under which provider should the office-visit code be billed and under which provider should the acupuncture code be billed?",
                "ground_truth": "Office visit under Dr. Ryan; acupuncture code under Lisa (supervising Dr. Ryan)."
            }
        ]



    def _simulate_llm_answer(self, question: str, contexts: List[str]) -> str:
        """Generate an answer from the LLM using the retrieved contexts."""
        if not self.llm:
            return "LLM is not initialized."

        combined_context = " ".join(contexts)
        from langchain_core.prompts import ChatPromptTemplate
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant. Use the following context to answer the user's question. If you cannot find the answer in the context, just say that you don't have enough information."),
            ("human", "Context: {context}\n\nQuestion: {question}")
        ])
        chain = prompt_template | self.llm
        response = chain.invoke({"context": combined_context, "question": question})
        return response.content


    async def evaluate_single_query(self, question: str, ground_truth: str) -> EvaluationResult:
        """Evaluate a single query against the internal knowledge base"""
        retrieved_docs = self.internal_retriever.retrieve(question, k=8)
        contexts = [doc.page_content for doc in retrieved_docs]
        answer = self._simulate_llm_answer(question, contexts)
        clean_contexts = [ctx.strip() for ctx in contexts if isinstance(ctx, str) and ctx.strip()]
        if not clean_contexts:
            clean_contexts = ["No relevant context available."]

        eval_data = {
            'question': [question],
            'answer': [answer],
            'contexts': [clean_contexts],
            'ground_truth': [ground_truth]
        }

        print(f"[DEBUG] Eval data prepared with {len(clean_contexts)} contexts")
        dataset = Dataset.from_dict(eval_data)

        try:
            if self.ragas_llm_wrapper and self.ragas_embeddings_wrapper:
                result = evaluate(
                    dataset,
                    metrics=[faithfulness, answer_correctness, context_recall, context_precision],
                    llm=self.ragas_llm_wrapper,  # Pass the wrapped Azure OpenAI LLM here
                    embeddings=self.ragas_embeddings_wrapper 
                )
            else:
                print("[WARNING] No LLM available for RAGAS")

            if hasattr(result, 'to_pandas'):
                scores = result.to_pandas().iloc[0]
                faithfulness_score = scores.get('faithfulness', 0.0)
                answer_correctness_score = scores.get('answer_correctness', 0.0)
                context_recall_score = scores.get('context_recall', 0.0)
                context_precision_score = scores.get('context_precision', 0.0)
            else:
                # Handle dictionary result from basic evaluation
                faithfulness_score = result.get('faithfulness', 0.0)
                answer_correctness_score = result.get('answer_correctness', 0.0)
                context_recall_score = result.get('context_recall', 0.0)
                context_precision_score = result.get('context_precision', 0.0)

            print(f"[DEBUG] Scores - F: {faithfulness_score:.3f}, AC: {answer_correctness_score:.3f}, CR: {context_recall_score:.3f}, CP: {context_precision_score:.3f}")

            return EvaluationResult(
                question=question,
                answer=answer,
                contexts=clean_contexts,
                ground_truth=ground_truth,
                faithfulness_score=faithfulness_score,
                answer_correctness_score=answer_correctness_score,
                context_recall_score=context_recall_score,
                context_precision_score=context_precision_score,
            )

        except Exception as e:
            print(f"[ERROR] Error evaluating question: {question}")

    async def run_full_evaluation(self) -> Dict[str, Any]:
        """Run evaluation on all QA pairs"""
        self.evaluation_results = []
        for i, qa_pair in enumerate(self.qa_pairs, 1):
            result = await self.evaluate_single_query(
                qa_pair['question'],
                qa_pair['ground_truth']
            )
            self.evaluation_results.append(result)
        return self._calculate_aggregate_metrics()


    def _calculate_aggregate_metrics(self) -> Dict[str, Any]:
        if not self.evaluation_results:
            return {}
        metrics = {
            'faithfulness': [r.faithfulness_score for r in self.evaluation_results],
            'answer_correctness': [r.answer_correctness_score for r in self.evaluation_results],
            'context_recall': [r.context_recall_score for r in self.evaluation_results],
            'context_precision': [r.context_precision_score for r in self.evaluation_results]
        }
        aggregate = {
            'total_questions': len(self.evaluation_results),
            'metrics': {}
        }
        for metric_name, scores in metrics.items():
            valid_scores = [s for s in scores if s > 0]
            if valid_scores:
                aggregate['metrics'][metric_name] = {
                    'mean': sum(valid_scores) / len(valid_scores),
                    'min': min(valid_scores),
                    'max': max(valid_scores),
                    'count': len(valid_scores)
                }
            else:
                aggregate['metrics'][metric_name] = {
                    'mean': 0.0, 'min': 0.0, 'max': 0.0, 'count': 0
                }
        return aggregate
    

    def save_results(self, output_dir: str = "evaluation_results"):
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        detailed_results = []
        for result in self.evaluation_results:
            detailed_results.append({
                'question': result.question,
                'answer': result.answer,
                'ground_truth': result.ground_truth,
                'contexts': result.contexts,
                'faithfulness': result.faithfulness_score,
                'answer_correctness': result.answer_correctness_score,
                'context_recall': result.context_recall_score,
                'context_precision': result.context_precision_score,
            })
        with open(f"{output_dir}/detailed_results_{timestamp}.json", 'w', encoding='utf-8') as f:
            json.dump(detailed_results, f, indent=2, ensure_ascii=False)
        
        df = pd.DataFrame(detailed_results)
        df.to_csv(f"{output_dir}/results_{timestamp}.csv", index=False)
        return f"{output_dir}/results_{timestamp}.csv"

    def print_summary(self):
        aggregate = self._calculate_aggregate_metrics()
        for metric_name, stats in aggregate['metrics'].items():
            print(f"{metric_name.replace('_', ' ').title():<20}: {stats['mean']:.3f} (min: {stats['min']:.3f}, max: {stats['max']:.3f})")


# Usage example and main execution
async def main():
    data_source = MyDataSource("hybrid-retriever-KnowledgeBase-google-fallback")
    evaluator = RAGEvaluator(data_source)
    aggregate_results = await evaluator.run_full_evaluation()
    evaluator.print_summary()
    output_file = evaluator.save_results()
    print(f"\nDetailed results saved to: {output_file}")
    return aggregate_results


if __name__ == "__main__":
    results = asyncio.run(main())







