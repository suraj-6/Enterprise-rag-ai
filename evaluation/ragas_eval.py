# evaluation/ragas_eval.py — replace EVERYTHING from imports down to the pipeline section

import sys
import os
import asyncio
from dotenv import load_dotenv
load_dotenv()

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ragas import SingleTurnSample
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecisionWithoutReference,
)

# RAGAS 0.4.3 native Google support — no LangChain wrappers
from ragas.llms import llm_factory
from ragas.embeddings import GoogleEmbeddings
import google.genai as genai

from ingestion.loader import load_documents
from ingestion.chunking import split_documents
from ingestion.embedding import create_embeddings
from vectordb.vector_store import create_faiss_vector_store
from retrieval.retriever import create_retriever
from rag.rag_chain import create_rag_chain

TEST_QUESTIONS = [
    "What is Slack used for?",
    "What is the PERT formula?",
    "What are the steps in CPM?",
    "Why is review important?",
    "Compare Jira and Trello",
    "What are the advantages of Microsoft Teams?",
    "What is Monday.com best for?",
    "How does peer review promote collaboration?",
]


async def evaluate_rag():

    print("Building RAG pipeline...")
    docs         = load_documents()
    chunks       = split_documents(docs)
    embeddings   = create_embeddings()
    vector_store, chunks = create_faiss_vector_store(chunks, embeddings)
    retriever    = create_retriever(vector_store, documents=chunks)
    rag_chain    = create_rag_chain(retriever)
    print("RAG pipeline ready.\n")

    # ── RAGAS 0.4.3 native Google client ──────────────────────────────────────
    # Create the Google genai client directly
    google_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

    # llm_factory creates an InstructorLLM that RAGAS metrics accept
    evaluator_llm = llm_factory(
        model="gemini-2.0-flash",
        client=google_client
    )

    # GoogleEmbeddings for AnswerRelevancy metric
    evaluator_embeddings = GoogleEmbeddings(
        model="models/text-embedding-004",
        client=google_client
    )

    # Initialise metrics
    faithfulness_metric      = Faithfulness(llm=evaluator_llm)
    relevancy_metric         = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
    context_precision_metric = ContextPrecisionWithoutReference(llm=evaluator_llm)

    print(f"Evaluating {len(TEST_QUESTIONS)} questions...\n")
    print("-" * 60)

    all_results = []

    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"[{i}/{len(TEST_QUESTIONS)}] Q: {question}")

        response    = rag_chain.invoke(question)
        answer      = response["answer"]
        source_docs = response["source_documents"]
        contexts    = [doc.page_content for doc in source_docs]

        sample = SingleTurnSample(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts
        )

        faith_score = await faithfulness_metric.single_turn_ascore(sample)
        rel_score   = await relevancy_metric.single_turn_ascore(sample)
        ctx_score   = await context_precision_metric.single_turn_ascore(sample)

        result = {
            "question":          question,
            "answer":            answer,
            "faithfulness":      round(faith_score, 3),
            "answer_relevancy":  round(rel_score,   3),
            "context_precision": round(ctx_score,   3),
        }
        all_results.append(result)

        print(f"    Answer            : {answer[:80]}...")
        print(f"    Faithfulness      : {result['faithfulness']}")
        print(f"    Answer Relevancy  : {result['answer_relevancy']}")
        print(f"    Context Precision : {result['context_precision']}")
        print()

    print("=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    avg_faith = sum(r["faithfulness"]      for r in all_results) / len(all_results)
    avg_rel   = sum(r["answer_relevancy"]  for r in all_results) / len(all_results)
    avg_ctx   = sum(r["context_precision"] for r in all_results) / len(all_results)

    print(f"Questions evaluated  : {len(all_results)}")
    print(f"Avg Faithfulness     : {round(avg_faith, 3)}")
    print(f"Avg Answer Relevancy : {round(avg_rel,   3)}")
    print(f"Avg Context Precision: {round(avg_ctx,   3)}")
    print("Score guide: > 0.8 = strong  |  0.5-0.8 = acceptable  |  < 0.5 = needs work")
    print("=" * 60)

    import csv
    os.makedirs("evaluation", exist_ok=True)
    output_path = "evaluation/eval_results.csv"
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "question", "answer", "faithfulness",
            "answer_relevancy", "context_precision"
        ])
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    asyncio.run(evaluate_rag())