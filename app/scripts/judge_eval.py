import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Load .env relative to repo root so the script works from any CWD
load_dotenv(REPO_ROOT / ".env")

from ragas.evaluation import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics._answer_relevance import AnswerRelevancy
from ragas.metrics._context_precision import ContextPrecision
from ragas.metrics._context_recall import ContextRecall
from ragas.metrics._faithfulness import Faithfulness

from app.config.rag_config import RAGConfig
from app.scripts.router_eval import score_line
from app.scripts.run_responses import make_judge

DATASET_PATH = REPO_ROOT / "evals" / "judge_dataset.csv"
OUTPUT_PATH = REPO_ROOT / "results" / "judge_results.csv"

METRICS = {
    "faithfulness": Faithfulness,
    "answer_relevancy": AnswerRelevancy,
    "context_precision": ContextPrecision,
    "context_recall": ContextRecall,
}


def score_cases(metric, rows, judge):
    samples = [
        SingleTurnSample(
            user_input=row["question"],
            retrieved_contexts=[row["context"]],
            response=row["answer"],
            reference=row["reference"],
        )
        for _, row in rows.iterrows()
    ]
    scores = evaluate(
        EvaluationDataset(samples=samples), metrics=[METRICS[metric]()], show_progress=False, **judge
    )
    return scores.to_pandas()[metric].tolist()


def run_judge_eval():
    """Give the judge answers we already know are good or bad, and see if its scores agree."""
    df = pd.read_csv(DATASET_PATH, keep_default_na=False)
    judge = make_judge(RAGConfig())

    print(f"Checking the judge on {len(df)} answers with known scores...")

    df["score"] = None
    for metric, rows in df.groupby("metric", sort=False):
        df.loc[rows.index, "score"] = score_cases(metric, rows, judge)
    df["score"] = df["score"].astype(float).round(2)

    in_range = df["score"].between(df["lowest"], df["highest"])
    df["result"] = in_range.map({True: "right", False: "wrong"})
    df.loc[df["score"].isna(), "result"] = "error"

    print(score_line("\nAll cases", df))
    for metric, rows in df.groupby("metric", sort=False):
        print(score_line(f"  {metric}", rows))

    for _, row in df[df["result"] != "right"].iterrows():
        print(f"\n{row['result'].upper()}: {row['metric']}, {row['case']}")
        print(f"  expected {row['lowest']} to {row['highest']}, got {row['score']}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_judge_eval()
