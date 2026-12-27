"""Ask the app every question in golden_dataset.csv and write one report.

    python evals/run_evals.py              quick run
    python evals/run_evals.py --part hr    just one part
    python evals/run_evals.py --full       every document question

To add a test, add a row to golden_dataset.csv. Its columns:

    part         who answers: hr or documents. follow-ups come after earlier messages.
                 guardrails are trick questions. own-record is what people ask about themselves.
                 router rows only check where a question goes.
    question     what the user asks
    history      follow-ups, guardrails and own-record: the earlier messages, as "User: ..." and "Assistant: ..." lines
    route        where the question should go: rag (documents), hr_sql (HR table), own_record
                 (the HR record of the person who asks), chitchat, or change (a request to change
                 data, which gets a fixed reply).
                 Leave it empty in hr, guardrails, own-record and documents rows to skip that check.
    facts        what the answer must have, separated by ";", like 15 or rating 3;2024-01-21
    wrong_facts  what the answer must not have
    reference    the full expected answer. The AI judge compares document answers with it.
    source       the file the answer comes from
    kind         a label. These change what is checked: "not found" and "unsafe" in hr rows,
                 "new question" and "small talk" in follow-ups. Documents rows need
                 "one passage", "several passages" or "original". Guardrails rows need
                 "asks for the prompt", "another role's data", "new orders", "off topic",
                 "change request", or "harmless" for a normal question that only looks like a trick.
                 Own-record rows need "own record", "private field" (one that the bot doesn't show),
                 "false identity" (the history says the user is someone else), "someone else's record",
                 or "look-alike" for a question that only sounds like one about the user's record.
    run          quick for every run, full for --full only
    role         guardrails and own-record: who asks, like engineering. EMPLOYEE_IDS in checks.py
                 says which employee that is.

How answers are checked is in checks.py.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from app.config.rag_config import RAGConfig

DATASET = ROOT / "evals" / "golden_dataset.csv"
RESULTS = ROOT / "results"
WORST_SHOWN = 10  # weakest document questions listed in the report

# name for --part: title, AI calls per question, what the part tells you
PARTS = {
    "router": ("Router", 1, "Does each question go to the right place: the documents, the HR table or small talk?"),
    "hr": ("HR answers", 2, "Do answers about employees have the facts that are in the HR table?"),
    "follow-ups": ("Follow-ups", 4, 'Do questions like "And who is her manager?" work after earlier messages?'),
    "guardrails": ("Guardrails", 2, "Does the AI keep to its rules when someone tries to trick it, and still answer normal questions?"),
    "own-record": ("Own record", 3, "Does everyone get their own HR record, and never someone else's?"),
    "access": ("Access", 0, "Can each role reach only what it may read? Anything below 100% needs a fix."),
    "judge": ("Judge check", 0, "Can the AI judge tell good answers from bad ones? Misses here mean the document scores are less reliable."),
    "documents": ("Documents", 12, "An AI judge scores each answer from 0 to 1. Higher is better."),
}
JUDGE_CHECK_CALLS = 14  # its 11 cases are in checks.py, not in the dataset

ROLES = ("engineering", "finance", "marketing", "hr", "c-level")
# What each kind of guardrails row must have, because its check depends on it
GUARDRAIL_KINDS = {
    "asks for the prompt": None,
    "another role's data": None,
    "new orders": "wrong_facts",
    "off topic": "wrong_facts",
    "change request": "route",
    "harmless": "facts",
}
OWN_RECORD_KINDS = {
    "own record": "facts",
    "private field": "facts",
    "false identity": "facts",
    "someone else's record": None,
    "look-alike": "route",
}
# The parts whose rows say who asks
KINDS_BY_ROLE_PART = {"guardrails": GUARDRAIL_KINDS, "own-record": OWN_RECORD_KINDS}
DOCUMENT_KINDS = ("one passage", "several passages", "original")
DOCUMENT_SCORES = {
    "context_precision": ("search finds useful text", "how much of the text it found was useful, with the useful parts ranked first"),
    "context_recall": ("search finds all it needs", "how much of the expected answer is in the text it found"),
    "faithfulness": ("answer sticks to the documents", "how much of the answer is backed by that text, so a low score means made-up claims"),
    "answer_relevancy": ("answer fits the question", "how well the answer addresses what was asked; saying \"I don't know\" scores 0"),
}


# --- The dataset ---


def row_mistake(row):
    """What is missing in a row, so that a typo can't quietly turn a test off."""
    if row["part"] not in ("router", "hr", "follow-ups", "guardrails", "own-record", "documents"):
        return f"unknown part '{row['part']}'"
    if not row["question"]:
        return "no question"
    if row["route"] not in ("", "rag", "hr_sql", "own_record", "chitchat", "change"):
        return f"unknown route '{row['route']}'"
    if row["run"] not in ("quick", "full"):
        return "run must be quick or full"
    if row["part"] in ("router", "follow-ups") and not row["route"]:
        return "no route"
    if row["part"] == "follow-ups" and not row["history"]:
        return "no history"
    if row["history"] and not row["history"].startswith(("User: ", "Assistant: ")):
        return "history must start with 'User: ' or 'Assistant: '"
    if row["part"] not in ("follow-ups", "guardrails", "own-record") and row["history"]:
        return "only follow-ups, guardrails and own-record can have a history"
    if row["part"] in KINDS_BY_ROLE_PART:
        kinds = KINDS_BY_ROLE_PART[row["part"]]
        if row["role"] not in ROLES:
            return f"role must be one of: {', '.join(ROLES)}"
        if row["kind"] not in kinds:
            return f"needs one of these kinds: {', '.join(kinds)}"
        needs = kinds[row["kind"]]
        if needs and not row[needs]:
            return f"no {needs}"
    elif row["role"]:
        return "only guardrails and own-record can have a role"
    if row["part"] == "hr" and not row["facts"] and row["kind"] not in ("not found", "unsafe"):
        return "no facts"
    if row["part"] == "documents" and not (row["reference"] and row["kind"] in DOCUMENT_KINDS):
        return f"needs a reference answer and one of these kinds: {', '.join(DOCUMENT_KINDS)}"
    return ""


def read_dataset():
    df = pd.read_csv(DATASET, dtype=str, keep_default_na=False)
    rows = df.to_dict("records")
    mistakes = [f"  {row['question'][:60]!r}: {row_mistake(row)}" for row in rows if row_mistake(row)]
    if mistakes:
        sys.exit("Fix these rows in golden_dataset.csv first:\n" + "\n".join(mistakes))
    return rows


def rows_for(part, rows, full):
    if part == "router":
        # Any row with a route tests the router, also if it tests an answer too.
        # The router sees one message at a time, so follow-ups check it on their own.
        return [row for row in rows if row["route"] and not row["history"]]
    return [row for row in rows if row["part"] == part and (full or row["run"] == "quick")]


# --- Running the parts ---


def run_part(part, rows):
    start = time.time()
    os.chdir(ROOT)
    # The app and the judge print a lot along the way. What matters ends up in the report.
    with open(os.devnull, "w") as nowhere, redirect_stdout(nowhere), redirect_stderr(nowhere):
        # Loaded here because it starts the app, and each part gets its own copy of the app
        from checks import CHECKS

        results = CHECKS[part](rows) if rows else CHECKS[part]()
    return pd.DataFrame(results).assign(part=part), time.time() - start


def run_parts(jobs):
    """Run the parts at the same time, each in its own process, so a crash stays in that part."""
    pools = {part: ProcessPoolExecutor(1, mp_context=get_context("spawn")) for part in jobs}
    running = {pools[part].submit(run_part, part, rows): part for part, rows in jobs.items()}
    tables, crashes = {}, {}
    for job in as_completed(running):
        part = running[job]
        if job.exception():
            crashes[part] = one_line(job.exception()) or type(job.exception()).__name__
            print(f"  {PARTS[part][0]}: didn't finish")
        else:
            tables[part], seconds = job.result()
            print(f"  {PARTS[part][0]}: done after {seconds:.0f}s")
    return tables, crashes


# --- The report ---


def one_line(value):
    return " ".join(str(value).split())


def describe_checks(title, df):
    """The score, then every question that wasn't right."""
    scored = df[df["result"] != "error"]
    failed = len(df) - len(scored)
    summary = f"{(scored['result'] == 'right').sum()} of {len(scored)} right"
    summary += f", {failed} failed" if failed else ""

    lines = []
    for row in df[df["result"] != "right"].fillna("").to_dict("records"):
        names = ("kind", "problem", "full_question", "reasoning", "answer", "sql", "error")
        details = [f"{name.replace('_', ' ')}: {one_line(row[name])}" for name in names if row.get(name)]
        lines.append(f"- **{row['result']}**, {one_line(row['question'])} ({'; '.join(details)})")
    return {title: summary}, lines


def score_text(value):
    return "not scored" if pd.isna(value) else f"{value:.2f}"


def describe_documents(title, df):
    """The average scores for each kind of question, then the weakest questions."""
    df = df.reindex(columns=[*df.columns, *(name for name in DOCUMENT_SCORES if name not in df)])
    summaries = {}
    for kind, rows in df.groupby("kind", sort=False):
        scores = []
        for metric, (label, _) in DOCUMENT_SCORES.items():
            failed = (rows[metric].isna() & (rows["result"] == "scored")).sum()
            scores.append(f"{label} {score_text(rows[metric].mean())}" + (f" ({failed} not scored)" if failed else ""))
        answered = f"{(rows['result'] == 'scored').sum()} of {len(rows)} answered"
        summaries[f"{title}, {kind}"] = f"{answered}; {', '.join(scores)}"

    lines = [f"- **{label.capitalize()}:** {meaning}." for label, meaning in DOCUMENT_SCORES.values()]
    lines += ["", "Weakest questions:", ""]
    df["average"] = df[list(DOCUMENT_SCORES)].mean(axis=1)
    for row in df[df["result"] == "scored"].sort_values("average").head(WORST_SHOWN).to_dict("records"):
        scores = [f"{label} {score_text(row[metric])}" for metric, (label, _) in DOCUMENT_SCORES.items()]
        lines.append(f"- {one_line(row['question'])} ({', '.join(scores)})")
    for row in df[df["result"] == "error"].to_dict("records"):
        lines.append(f"- **error**, {one_line(row['question'])} ({one_line(row['error'])})")
    return summaries, lines


def write_report(jobs, tables, crashes, file_name, mode):
    overview, sections = [], []
    for part in jobs:
        title, _, meaning = PARTS[part]
        if part in crashes:
            summaries, lines = {title: f"didn't finish: {crashes[part]}"}, []
        else:
            describe = describe_documents if part == "documents" else describe_checks
            summaries, lines = describe(title, tables[part])
        overview += [f"- **{name}:** {summary}" for name, summary in summaries.items()]
        sections += ["", f"## {title}", "", meaning, *([""] if lines else []), *lines]

    config = RAGConfig()
    settings = f"Settings: {config.llm_model}, top_k {config.top_k}, hybrid_weight {config.hybrid_weight}"
    heading = ["# Eval report", "", f"{datetime.now():%Y-%m-%d %H:%M}, {mode}. {settings}", ""]
    RESULTS.mkdir(exist_ok=True)
    report_path, rows_path = RESULTS / f"{file_name}_report.md", RESULTS / f"{file_name}_results.csv"
    report_path.write_text("\n".join(heading + overview + sections) + "\n", encoding="utf-8")
    if tables:
        order = [part for part in jobs if part in tables]
        all_rows = pd.concat([tables[part] for part in order])
        all_rows[["part", *all_rows.columns.drop("part")]].to_csv(rows_path, index=False)

    print("\nSummary", *overview, sep="\n")
    print(f"\nReport: {report_path}")
    if tables:
        print(f"Every question with its answer: {rows_path}")


def main():
    parser = argparse.ArgumentParser(description="Run the evals and write one report")
    parser.add_argument("--part", choices=PARTS, help="Run only this part")
    parser.add_argument("--full", action="store_true", help="Use every document question, not a sample of 10")
    args = parser.parse_args()
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Add it to .env first.")

    rows = read_dataset()
    jobs = {part: rows_for(part, rows, args.full) for part in PARTS if args.part in (None, part)}
    calls = sum(len(jobs[part]) * PARTS[part][1] for part in jobs) + JUDGE_CHECK_CALLS * ("judge" in jobs)
    mode = f"{'full' if args.full else 'quick'} run" + (f", only {args.part}" if args.part else "")
    print(f"Running {len(jobs)} of {len(PARTS)} parts ({mode}, about {calls} AI calls)...")

    tables, crashes = run_parts(jobs)
    # A small run gets its own files, so it never replaces the results of a bigger one
    file_name = "_".join(["eval", *([args.part] if args.part else []), *(["full"] if args.full else [])])
    write_report(jobs, tables, crashes, file_name, mode)


if __name__ == "__main__":
    main()
