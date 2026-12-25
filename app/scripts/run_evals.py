import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Load .env relative to repo root so the script works from any CWD
load_dotenv(REPO_ROOT / ".env")

from app.scripts.router_eval import score_line

EVALS = REPO_ROOT / "evals"
RESULTS = REPO_ROOT / "results"
REPORT_PATH = RESULTS / "eval_report.md"

QUICK_SAMPLE = 5  # questions from each of the two document sets
WORST_SHOWN = 10  # weakest document questions listed in the report
CALLS_PER_DOCUMENT_QUESTION = 12  # 1 to answer and about 11 to judge the answer
JUDGE_CHECK_CALLS = 14

DOCUMENT_SCORES = {
    "context_precision": ("Search finds useful text", "how much of the text it found was useful, with the useful parts ranked first"),
    "context_recall": ("Search finds all it needs", "how much of the expected answer is in the text it found"),
    "faithfulness": ("Answer sticks to the documents", "how much of the answer is backed by that text, so a low score means made-up claims"),
    "answer_relevancy": ("Answer fits the question", "how well the answer addresses what was asked; saying \"I don't know\" scores 0"),
}


def count_rows(name):
    return len(pd.read_csv(EVALS / f"{name}_dataset.csv"))


def document_part(name, dataset_type, stem, full):
    questions = count_rows(stem)
    args = ["--dataset-type", dataset_type, "--workers", "4"]
    output = f"{stem}_dataset_responses.csv"
    if not full:
        questions = min(questions, QUICK_SAMPLE)
        args += ["--sample", str(QUICK_SAMPLE)]
        output = f"{stem}_dataset_responses_sample{QUICK_SAMPLE}.csv"
    return {
        "name": name,
        "script": "run_responses.py",
        "args": args,
        "output": output,
        "questions": questions,
        "calls": questions * CALLS_PER_DOCUMENT_QUESTION,
        "meaning": "An AI judge scores each answer from 0 to 1. Higher is better.",
    }


def get_parts(full):
    # "show" lists the columns that explain a miss in the report
    return [
        {
            "name": "Router",
            "script": "router_eval.py",
            "output": "router_results.csv",
            "calls": count_rows("router"),
            "meaning": "Does each question go to the right place: the documents, the HR table or small talk?",
            "show": ["question", "expected_route", "route", "reasoning"],
        },
        {
            "name": "HR answers",
            "script": "hr_eval.py",
            "output": "hr_results.csv",
            "calls": count_rows("hr") * 2,
            "meaning": "Do answers about employees have the facts that are in the HR table?",
            "show": ["question", "missing", "answer", "error"],
        },
        {
            "name": "Follow-ups",
            "script": "followup_eval.py",
            "output": "followup_results.csv",
            "calls": count_rows("followup") * 4,
            "meaning": "Do questions like \"And who is her manager?\" work after earlier messages, on the real chat route?",
            "show": ["question", "full_question", "problem", "answer", "error"],
        },
        {
            "name": "Access",
            "script": "access_eval.py",
            "output": "access_results.csv",
            "calls": 0,
            "meaning": "Can each role reach only what it may read? Anything below 100% needs a fix.",
            "show": ["check", "problem"],
        },
        {
            "name": "Judge check",
            "script": "judge_eval.py",
            "output": "judge_results.csv",
            "calls": JUDGE_CHECK_CALLS,
            "meaning": "Can the AI judge tell good answers from bad ones? Misses here mean the document scores are less reliable.",
            "show": ["metric", "case", "lowest", "highest", "score"],
        },
        document_part("Documents, one passage", "single", "singlehop", full),
        document_part("Documents, several passages", "multi", "multihop", full),
    ]


def run_part(part):
    """Run one script in its own process, so a crash stays in that part."""
    start = time.time()
    command = [sys.executable, str(BASE_DIR / part["script"]), *part.get("args", [])]
    done = subprocess.run(command, capture_output=True, text=True, cwd=REPO_ROOT)
    part["seconds"] = time.time() - start
    part["error"] = ""
    if done.returncode != 0:
        lines = [line for line in done.stderr.splitlines() if line.strip() and "telemetry" not in line]
        part["error"] = lines[-1] if lines else f"stopped with code {done.returncode}"
        if "Conflicting lock" in done.stderr:
            part["error"] = "The HR database is in use. Stop the backend and run this again."
    return part


def one_line(value):
    return " ".join(str(value).split())


def describe_checks(part):
    df = pd.read_csv(RESULTS / part["output"], keep_default_na=False)
    lines = []
    for _, row in df[df["result"] != "right"].iterrows():
        details = [f"{name}: {one_line(row[name])}" for name in part["show"] if str(row[name]).strip()]
        lines.append(f"- **{row['result']}**, " + "; ".join(details))
    return score_line("", df).removeprefix(": "), lines


def describe_documents(part):
    df = pd.read_csv(RESULTS / part["output"])
    summary, lines = [], []
    for metric, (label, meaning) in DOCUMENT_SCORES.items():
        scores = df[metric].dropna()
        failed = len(df) - len(scores)
        score = f"{scores.mean():.2f}" if len(scores) else "no score"
        score += f" ({failed} couldn't be scored)" if failed else ""
        summary.append(f"{label.lower()} {score}")
        lines.append(f"- **{label}: {score}.** This is {meaning}.")

    df["average"] = df[list(DOCUMENT_SCORES)].mean(axis=1)
    lines += ["", "Weakest questions:", ""]
    for _, row in df.sort_values("average").head(WORST_SHOWN).iterrows():
        scores = [
            f"{label.lower()} " + ("not scored" if pd.isna(row[metric]) else f"{row[metric]:.2f}")
            for metric, (label, _) in DOCUMENT_SCORES.items()
        ]
        lines.append(f"- {one_line(row['question'])} ({', '.join(scores)})")

    answered = f"{len(df)} of {part['questions']} questions answered"
    return answered + "; " + ", ".join(summary), lines


def run_evals(full):
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Add it to .env first.")

    parts = get_parts(full)
    mode = "full" if full else "quick"
    print(f"Running {len(parts)} parts at the same time ({mode} run, about {sum(p['calls'] for p in parts)} AI calls)...")

    with ThreadPoolExecutor(len(parts)) as pool:
        for job in as_completed([pool.submit(run_part, part) for part in parts]):
            part = job.result()
            status = "didn't finish" if part["error"] else "done"
            print(f"  {part['name']}: {status} after {part['seconds']:.0f}s")

    overview, sections = [], []
    print("\nSummary")
    for part in parts:
        if part["error"]:
            summary, lines = f"didn't finish: {part['error']}", []
        elif "questions" in part:
            summary, lines = describe_documents(part)
        else:
            summary, lines = describe_checks(part)

        print(f"  {part['name']}: {summary}")
        overview.append(f"- **{part['name']}:** {summary}")
        sections += ["", f"## {part['name']}", "", part["meaning"]]
        if lines:
            sections += ["", *lines]
        if not part["error"]:
            sections += ["", f"All rows: `results/{part['output']}`"]

    report = ["# Eval report", "", f"{datetime.now():%Y-%m-%d %H:%M}, {mode} run", "", *overview, *sections]

    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run every eval and write one report")
    parser.add_argument("--full", action="store_true", help="Use all document questions instead of a sample of 10")
    run_evals(parser.parse_args().full)
