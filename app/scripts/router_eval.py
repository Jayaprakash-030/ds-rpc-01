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

from app.utils.query_router import QueryRouter

DATASET_PATH = REPO_ROOT / "evals" / "router_dataset.csv"
OUTPUT_PATH = REPO_ROOT / "results" / "router_results.csv"


def score_line(name, rows):
    answered = rows[rows["result"] != "error"]
    right = (answered["result"] == "right").sum()
    errors = len(rows) - len(answered)
    line = f"{name}: {right} of {len(answered)} right"
    return f"{line}, {errors} failed" if errors else line


def run_router_eval():
    df = pd.read_csv(DATASET_PATH)
    router = QueryRouter()
    results = []

    print(f"Routing {len(df)} questions...")

    for _, row in df.iterrows():
        try:
            decision = router.getroute(row["question"])
            route, reasoning = decision["route"], decision.get("reasoning", "")
            result = "right" if route == row["expected_route"] else "wrong"
        except Exception as exc:
            # A failed call says nothing about the router, so it isn't scored
            route, reasoning, result = "", str(exc), "error"

        results.append({**row, "route": route, "result": result, "reasoning": reasoning})

    df_out = pd.DataFrame(results)

    print(score_line("\nAll questions", df_out))
    for kind, rows in df_out.groupby("kind", sort=False):
        print(score_line(f"  {kind}", rows))

    for _, row in df_out[df_out["result"] == "wrong"].iterrows():
        print(f"\nMISS: {row['question']}")
        print(f"  expected {row['expected_route']}, got {row['route']}")
        print(f"  reason: {row['reasoning']}")

    for _, row in df_out[df_out["result"] == "error"].iterrows():
        print(f"\nFAILED CALL: {row['question']}")
        print(f"  {row['reasoning']}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUTPUT_PATH, index=False)
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_router_eval()
