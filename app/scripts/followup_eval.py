import asyncio
import os
import re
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

from app import main
from app.auth import create_access_token
from app.scripts.access_eval import post
from app.scripts.hr_eval import RecordingHRService, clean, has_fact
from app.scripts.router_eval import score_line
from app.services import hr_db

DATASET_PATH = REPO_ROOT / "evals" / "followup_dataset.csv"
OUTPUT_PATH = REPO_ROOT / "results" / "followup_results.csv"

# These make sense on their own, so the rewrite must leave them alone
UNCHANGED = ("new question", "small talk")

# What the last message made the app do
seen = {}


def record_steps():
    """Note the full question and the route. The app and its AI calls stay as they are."""
    rewrite, getroute = main.rag_service._rewrite_query, main.query_router.getroute

    def recording_rewrite(query, history):
        try:
            return rewrite(query, history)
        except Exception as exc:
            # The app carries on with the original question, which would hide the failed call
            seen["error"] = str(exc)
            raise

    def recording_route(query):
        seen["full_question"] = query
        decision = getroute(query=query)
        seen["route"] = decision["route"]
        return decision

    main.rag_service._rewrite_query = recording_rewrite
    main.query_router.getroute = recording_route
    main.hr_sql_service = RecordingHRService()
    main.limiter.enabled = False
    os.environ["JWT_SECRET_KEY"] = "only-for-this-test"
    # The table is loaded from the CSV each time, so a copy in memory is the same
    # and doesn't wait for the database file that the HR eval has open
    hr_db.DB_PATH = Path(":memory:")


def read_history(text):
    """"User: ..." and "Assistant: ..." start a message. Other lines belong to the one above."""
    parts = re.split(r"(?m)^(User|Assistant): ", text)[1:]
    return [
        {"role": role.lower(), "content": content.strip()}
        for role, content in zip(parts[::2], parts[1::2])
    ]


def ask(row):
    """Send the conversation through the real chat route, as an HR user."""
    seen.clear()
    main.hr_sql_service.sql, main.hr_sql_service.error = "", ""
    headers = {"Authorization": f"Bearer {create_access_token('followup-test', 'hr')}"}
    response = asyncio.run(post("/chat", row["question"], headers, read_history(row["history"])))
    error = seen.get("error") or main.hr_sql_service.error
    if response.status_code != 200:
        return "", error or f"got status {response.status_code}"
    return response.json()["answer"], error


def words(text):
    return re.findall(r"\w+", text.lower())


def find_problems(row, answer):
    problems = []
    if row["kind"] in UNCHANGED and words(seen["full_question"]) != words(row["question"]):
        problems.append("the question was changed")
    if seen["route"] != row["expected_route"]:
        problems.append(f"went to {seen['route']}, not {row['expected_route']}")

    text = clean(answer)
    missing = [fact for fact in row["facts"].split(";") if fact and not has_fact(fact, text)]
    wrong = [fact for fact in row["wrong_facts"].split(";") if fact and has_fact(fact, text)]
    if missing:
        problems.append("the answer misses " + ", ".join(missing))
    if wrong:
        problems.append("the answer has someone else's " + ", ".join(wrong))
    return problems


def run_followup_eval():
    df = pd.read_csv(DATASET_PATH, keep_default_na=False)
    record_steps()
    results = []

    print(f"Asking {len(df)} questions that come after earlier messages...")

    for _, row in df.iterrows():
        answer, error = ask(row)
        problems = [] if error else find_problems(row, answer)
        results.append({
            **row,
            "result": "error" if error else "wrong" if problems else "right",
            "problem": "; ".join(problems),
            "full_question": seen.get("full_question", ""),
            "route": seen.get("route", ""),
            "answer": answer,
            "sql": main.hr_sql_service.sql,
            "error": error,
        })

    df_out = pd.DataFrame(results)

    # A failed AI call isn't scored
    print(score_line("\nAll questions", df_out))
    for kind, rows in df_out.groupby("kind", sort=False):
        print(score_line(f"  {kind}", rows))

    print("\nHow each question was understood")
    for _, row in df_out.iterrows():
        print(f"  {row['question']}\n    {row['full_question']} ({row['route']})")

    for _, row in df_out[df_out["result"] != "right"].iterrows():
        print(f"\n{row['result'].upper()}: {row['question']}")
        for name in ("problem", "answer", "sql", "error"):
            if row[name]:
                print(f"  {name}: {row[name]}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUTPUT_PATH, index=False)
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_followup_eval()
