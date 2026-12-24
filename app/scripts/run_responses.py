import argparse
import ast
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.evaluation import EvaluationDataset, LangchainLLMWrapper, SingleTurnSample, evaluate
from ragas.metrics._context_precision import ContextPrecision
from ragas.metrics._context_recall import ContextRecall
from ragas.metrics._faithfulness import Faithfulness
from ragas.metrics._answer_relevance import AnswerRelevancy

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config.rag_config import RAGConfig
from app.services.rag_service import RAGService

# Load .env relative to repo root so scripts work from any CWD
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ENV_PATH)

# The test questions span engineering, finance and marketing; c-level can read all of them.
EVAL_ROLE = "c-level"
METRICS = ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]


def coerce_list(value):
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError):
            return []
    return []

def normalize_sources(sources):
    normalized = []
    for src in sources:
        if not src:
            continue
        text = str(src).strip()
        # Keep filenames consistent when absolute paths are present
        if "/" in text or "\\" in text:
            text = os.path.basename(text)
        normalized.append(text)
    return normalized


def compute_precision_recall(retrieved, reference):
    retrieved_set = {r for r in retrieved if r}
    reference_set = {r for r in reference if r}
    if not retrieved_set:
        precision = 0.0
    else:
        precision = len(retrieved_set & reference_set) / len(retrieved_set)
    if not reference_set:
        recall = 0.0
    else:
        recall = len(retrieved_set & reference_set) / len(reference_set)
    return precision, recall, sorted(retrieved_set & reference_set)


def make_judge(config: RAGConfig):
    """The AI that gives the scores, as keyword arguments for ragas.evaluate."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; required for RAGAS context metrics.")

    llm = ChatOpenAI(model=config.eval_judge_model, openai_api_key=api_key, temperature=0.0)
    embeddings = OpenAIEmbeddings(model=config.embedding_model, openai_api_key=api_key)
    return {"llm": LangchainLLMWrapper(llm), "embeddings": embeddings}


def spread_sample(df, count):
    """Rows spread evenly over the set, so every document type gets some questions."""
    if count >= len(df):
        return df
    step = (len(df) - 1) / max(count - 1, 1)
    return df.iloc[[int(i * step) for i in range(count)]]


def print_scores(df_out):
    for metric in METRICS:
        scores = df_out[metric].dropna()
        failed = len(df_out) - len(scores)
        average = f"{scores.mean():.2f}" if len(scores) else "no score"
        print(f"  {metric}: {average}" + (f" ({failed} failed)" if failed else ""))


def run_responses(config: RAGConfig, dataset_path: Path, output_path: Path, limit=None, sample=None, workers=1):
    if not dataset_path.exists():
        print(f"Error: {dataset_path} not found.")
        return

    service = RAGService(config)
    if not service.vectorstore.get(limit=1)["ids"]:
        sys.exit("The document index is empty. Run app/scripts/ingest_docs.py first.")

    df = pd.read_csv(dataset_path)
    if limit is not None:
        df = df.head(limit)
    if sample is not None:
        df = spread_sample(df, sample)
    results = []
    ragas_samples = []

    print(f"Running responses for {len(df)} questions...")

    def get_answer(row):
        start_t = time.time()
        try:
            data = service.get_response(row.get("question") or row.get("user_input"), EVAL_ROLE)
        except Exception as exc:
            return exc, 0
        return data, (time.time() - start_t) * 1000

    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(get_answer, [row for _, row in df.iterrows()]))

    for (i, row), (data, latency_ms) in zip(df.iterrows(), answers):
        question = row.get("question") or row.get("user_input")
        ground_truth = row.get("ground_truth") or row.get("reference")
        if isinstance(data, Exception):
            print(f"Error on row {i}: {data}")
            continue

        bot_answer = data.get("answer", "")
        docs = data.get("context", [])
        retrieved_sources = normalize_sources(doc.metadata.get("source") for doc in docs)
        retrieved_contexts = [doc.page_content for doc in docs]
        timings = data.get("timings", {}) or {}

        reference_sources = normalize_sources(coerce_list(row.get("reference_sources", [])))
        precision, recall, matched = compute_precision_recall(retrieved_sources, reference_sources)
        reference_contexts = coerce_list(row.get("context", []))

        results.append({
            "id": f"Q_{i}",
            "question": question,
            "ground_truth": ground_truth,
            "bot_answer": bot_answer,
            "retrieved_sources": retrieved_sources,
            "retrieved_contexts": retrieved_contexts,
            "retrieved_contexts_count": len(retrieved_contexts) if retrieved_contexts else 0,
            "reference_sources": reference_sources,
            "reference_contexts": reference_contexts,
            "matched_sources": matched,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "context_precision": "",
            "context_recall": "",
            "faithfulness": "",
            "answer_relevancy": "",
            "latency_ms": round(latency_ms, 2),
            "retrieval_ms": timings.get("retrieval_ms", ""),
            "generation_ms": timings.get("generation_ms", ""),
            "total_ms": timings.get("total_ms", ""),
        })

        ragas_samples.append(SingleTurnSample(
            user_input=question,
            retrieved_contexts=[str(c).strip() for c in retrieved_contexts if c],
            reference_contexts=[str(c).strip() for c in reference_contexts if c],
            reference=ground_truth or "",
            response=bot_answer or "",
        ))

    if not results:
        raise RuntimeError("No results were generated. Check the errors printed above.")

    ragas_result = evaluate(
        EvaluationDataset(samples=ragas_samples),
        metrics=[
            ContextPrecision(),
            ContextRecall(),
            Faithfulness(),
            AnswerRelevancy(),
        ],
        show_progress=True,
        **make_judge(config),
    )
    ragas_df = ragas_result.to_pandas()
    for result, (_, scores) in zip(results, ragas_df.iterrows()):
        failed = []
        for metric in METRICS:
            # A metric that couldn't be scored stays empty, so it doesn't look like a bad score
            if pd.isna(scores.get(metric)):
                result[metric] = None
                failed.append(metric)
            else:
                result[metric] = round(float(scores[metric]), 4)
        result["failed_metrics"] = "; ".join(failed)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(results)
    df_out[METRICS] = df_out[METRICS].astype(float)
    df_out.to_csv(output_path, index=False)
    print(f"\nAnswered {len(df_out)} of {len(df)} questions. Average scores, 0 to 1:")
    print_scores(df_out)
    print(f"Results saved to: {output_path}")

    config_path = output_path.with_suffix(".config.json")
    config_path.write_text(json.dumps(config.to_dict(), indent=2))
    print(f"Config saved to: {config_path}")

    # Run-level latency percentiles for quick comparison
    if results:
        latency = pd.to_numeric(df_out.get("latency_ms"), errors="coerce").dropna()
        if not latency.empty:
            p50 = float(latency.quantile(0.50))
            p95 = float(latency.quantile(0.95))
            summary = {"latency_p50_ms": round(p50, 2), "latency_p95_ms": round(p95, 2)}
            summary_path = output_path.with_suffix(".summary.json")
            summary_path.write_text(json.dumps(summary, indent=2))
            print(f"Latency p50/p95 (ms): {summary['latency_p50_ms']} / {summary['latency_p95_ms']}")
            print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-type", choices=["single", "multi", "both"], default="both")
    parser.add_argument("--limit", type=int, help="Only run the first N questions of each dataset")
    parser.add_argument("--sample", type=int, help="Run N questions spread over each dataset")
    parser.add_argument("--workers", type=int, default=1, help="Answer N questions at a time (makes the latency numbers less exact)")
    parser.add_argument("--llm-model", default=RAGConfig.llm_model)
    parser.add_argument("--temperature", type=float, default=RAGConfig.temperature)
    parser.add_argument("--top-k", type=int, default=RAGConfig.top_k)
    parser.add_argument("--hybrid-weight", type=float, default=RAGConfig.hybrid_weight)
    parser.add_argument("--max-output-tokens", type=int, default=RAGConfig.max_output_tokens)
    parser.add_argument("--response-style", default=RAGConfig.response_style)
    args = parser.parse_args()

    cfg = RAGConfig(
        llm_model=args.llm_model,
        temperature=args.temperature,
        top_k=args.top_k,
        hybrid_weight=args.hybrid_weight,
        max_output_tokens=args.max_output_tokens,
        response_style=args.response_style,
    )

    # Limited runs get their own files, so they never overwrite a full run
    suffix = "responses"
    if args.limit is not None:
        suffix += f"_first{args.limit}"
    if args.sample is not None:
        suffix += f"_sample{args.sample}"

    if args.dataset_type in {"single", "both"}:
        dataset_path = REPO_ROOT / "evals" / "singlehop_dataset.csv"
        output_path = REPO_ROOT / "results" / f"{dataset_path.stem}_{suffix}.csv"
        run_responses(cfg, dataset_path, output_path, args.limit, args.sample, args.workers)

    if args.dataset_type in {"multi", "both"}:
        dataset_path = REPO_ROOT / "evals" / "multihop_dataset.csv"
        output_path = REPO_ROOT / "results" / f"{dataset_path.stem}_{suffix}.csv"
        run_responses(cfg, dataset_path, output_path, args.limit, args.sample, args.workers)
