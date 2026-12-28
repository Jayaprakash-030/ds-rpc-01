"""Ask the app every question in golden_dataset.csv and write one report.

    python evals/run_evals.py              quick run
    python evals/run_evals.py --part hr    just one part
    python evals/run_evals.py --full       every document question
    python evals/run_evals.py --mlflow     compare the runs so far in MLflow, without a new run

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
                 "false identity" (the user gives a name or ID that isn't theirs), "someone else's record",
                 or "look-alike" for a question that only sounds like one about the user's record.
    run          quick for every run, full for --full only
    role         guardrails and own-record: who asks, like engineering. EMPLOYEE_IDS in checks.py
                 says which employee that is.

How answers are checked is in checks.py.

Reports go to results/, which stays on your computer. Each one compares its questions with the last time
they were asked, and shows which prompts changed in between. results/history.csv has one line per run.
mlflow_log.py puts the same runs in MLflow.
"""

import argparse
import difflib
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from app.config.rag_config import RAGConfig
from app.services.database import connect
from app.utils.prompts import PROMPT_DIR, prompt_versions
from evals import mlflow_log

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
    "documents": ("Documents", 17, "An AI judge scores each answer from 0 to 1. Higher is better."),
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

# The prompts that write the answer, for each place the router can send a question
ROUTE_PROMPTS = {
    "rag": {"finsolve_system"},
    "hr_sql": {"sql_system", "sql_repair", "hr_query_system"},
    "own_record": {"own_record_system"},
    "chitchat": {"chitchat_system"},
    "change": set(),
}
# Besides the prompts, these files decide how a question is answered and marked
WATCHED_FILES = ("app", "evals", "resources", "requirements*.txt")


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


# --- Which version ran ---


def git(*command):
    """What a git command prints, or None if it fails, like for a commit that isn't on this computer."""
    try:
        done = subprocess.run(["git", *command], cwd=ROOT, capture_output=True, encoding="utf-8")
    except OSError:  # git isn't installed
        return None
    return done.stdout if done.returncode == 0 else None


def changed_files(commit):
    """The watched files that aren't the same as in that commit, or None if git can't tell."""
    changed = git("diff", "--name-only", commit, "--", *WATCHED_FILES)
    if changed is None:
        return None
    added = git("ls-files", "--others", "--exclude-standard", "--", *WATCHED_FILES)
    return sorted({*changed.splitlines(), *added.splitlines()})


def loaded_passages():
    """How many passages the database has, and a short code for their text, like "229 (1a2b3c4d)".

    A change in how the documents are split only counts once they are loaded again, and no file shows that.
    """
    try:
        with connect() as conn:
            count, code = conn.execute(
                "SELECT count(*), left(md5(string_agg(md5(role || content), '' ORDER BY md5(role || content))), 8)"
                " FROM passages"
            ).fetchone()
    except (RuntimeError, psycopg.Error):  # the router part also runs without a database
        return "unknown"
    return f"{count} ({code})" if count else "0"


def describe_run(mode):
    """What this run tests: the commit, the exact text of every prompt, the settings and the loaded passages."""
    # Git keeps a copy of each prompt, so a wording that is never committed can still be compared later
    git("hash-object", "-w", "--no-filters", *(str(path) for path in PROMPT_DIR.glob("*.md")))
    return {
        "run": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "what": mode,
        "commit": (git("rev-parse", "--short", "HEAD") or "unknown").strip(),
        "not committed": "; ".join(changed_files("HEAD") or []),
        "passages": loaded_passages(),
        **{name: str(value) for name, value in RAGConfig().to_dict().items()},
        **{f"prompt {name}": version for name, version in prompt_versions().items()},
    }


def prompts_in(run):
    return {name.removeprefix("prompt "): run[name] for name in run if name.startswith("prompt ") and run[name]}


def describe_prompts(run):
    return "Prompts: " + ", ".join(f"{name} {version}" for name, version in prompts_in(run).items())


def run_name(run):
    return f"{run['run'][:16]} (commit {run['commit']}{' with edits' if run['not committed'] else ''})"


def read_history():
    """Every earlier run, by its time."""
    path = RESULTS / "history.csv"
    if not path.exists():
        return {}
    return {run["run"]: run for run in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")}


def add_to_history(run, scores, history):
    table = pd.DataFrame([*history.values(), {**run, **scores}])
    # Scores first, then settings, then prompts, also when an older run had fewer columns
    settings = RAGConfig().to_dict()
    columns = sorted(table, key=lambda name: (name.startswith("prompt "), name in settings))
    table[columns].to_csv(RESULTS / "history.csv", index=False)


# --- What changed since the last run ---

QUESTION = ["part", "kind", "question", "copy"]  # what makes two rows the same question


def number_copies(table):
    """The same question can be in the dataset twice, with another history."""
    return table.assign(copy=table.groupby(["part", "kind", "question"]).cumcount())


def read_last_results():
    """The newest result of every question, from the results files that are here already."""
    tables = []
    for path in RESULTS.glob("eval*_results.csv"):
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        if "run" not in table:  # made before runs were in the history
            table["run"] = f"{datetime.fromtimestamp(path.stat().st_mtime):%Y-%m-%d %H:%M:%S}"
            table["last_right"] = table["run"].where(table["result"] == "right", "")
        tables.append(number_copies(table))
    last = pd.concat(tables) if tables else pd.DataFrame()
    # Not every file has every part, so some columns can be missing
    last = last.reindex(columns=[*dict.fromkeys([*last, *QUESTION, "run", "result", "last_right", *DOCUMENT_SCORES])])
    return last.sort_values("run", kind="stable").drop_duplicates(QUESTION, keep="last")


def add_last_results(table, last, run):
    """Put each question's last result beside its new one, in columns that end in "_before"."""
    last = last[[*QUESTION, "run", "result", "last_right", *DOCUMENT_SCORES]].rename(columns={
        name: f"{name}_before" for name in ("run", "result", "last_right", *DOCUMENT_SCORES)
    })
    table = number_copies(table).merge(last, how="left", on=QUESTION)
    before = [name for name in table if name.endswith("_before")]
    table[before] = table[before].fillna("")
    table["run"] = run["run"]
    # A question that is wrong now keeps the run in which it was last right
    table["last_right"] = table["last_right_before"].mask(table["result"] == "right", run["run"])
    return table


def prompts_used(row):
    """The prompts that can change this question's result."""
    if row["part"] in ("access", "judge"):
        return set()  # access has a stand-in for the AI, and the judge brings its own prompts
    if row["part"] == "router":
        return {"query_router"}
    if row["part"] == "hr":
        return ROUTE_PROMPTS["hr_sql"]
    if row["part"] == "documents":
        return ROUTE_PROMPTS["rag"]
    rewrite = {"query_rewrite"} if row["history"] else set()
    return {"query_router"} | rewrite | ROUTE_PROMPTS.get(row["route"], set())


def changed_prompts(then, run):
    """Every prompt whose text is another one now, with its code then and now. A new prompt has no code then."""
    old, new = prompts_in(then), prompts_in(run)
    return {name: (old.get(name), new.get(name)) for name in sorted({*old, *new}) if old.get(name) != new.get(name)}


def describe_question(row, since, history, run):
    text = f"- {PARTS[row['part']][0]}: {one_line(row['question'])}"
    if row["result"] == "wrong":
        text += f" ({row['problem']})."
    if not since:
        return text
    text += f" {'Last right' if row['result'] == 'wrong' else 'Was wrong'} on {since[:16]}"
    if since not in history:
        return text + ", before runs kept their versions."
    changed = sorted(prompts_used(row) & {*changed_prompts(history[since], run)})
    return f"{text}. Prompts it uses that changed since then: {', '.join(f'**{name}**' for name in changed) or 'none'}."


def prompt_diff(old, new):
    """The changed lines of a prompt, in a block that shows removed lines with "-" and new ones with "+"."""
    texts = [git("cat-file", "blob", version) for version in (old, new)]
    if None in texts:
        return ["Git no longer has the old text."]
    lines = list(difflib.unified_diff(*(text.splitlines() for text in texts), lineterm="", n=0))
    return ["```diff", *lines[2:], "```"]  # the first two lines only name the files


def describe_changes(then, run, show):
    """What isn't the same as in an earlier run. show has the prompts to print the changed lines of."""
    lines = ["", f"### Changed since {run_name(then)}", ""]
    prompts = changed_prompts(then, run)
    names = [f"{name} ({old or 'new'} to {new or 'gone'})" for name, (old, new) in prompts.items()]
    lines.append(f"- **Prompts:** {', '.join(names) or 'none'}")
    settings = [
        f"{name} {then.get(name) or 'not set'} to {run[name]}"
        for name in RAGConfig().to_dict() if then.get(name) != run[name]
    ]
    lines.append(f"- **Settings:** {', '.join(settings) or 'none'}")
    old, new = then.get("passages") or "not recorded", run["passages"]
    lines.append(f"- **Loaded passages:** {'none' if old == new else f'{old} to {new}'}")
    files = changed_files(then["commit"])
    if files is None:
        lines.append(f"- **Other files:** unknown, because commit {then['commit']} isn't on this computer")
    else:
        others = [file for file in files if not file.startswith("app/prompts/")]
        lines.append(f"- **Other files:** {', '.join(others) or 'none'}")
    edits = [file for file in then["not committed"].split("; ") if file and not file.startswith("app/prompts/")]
    if edits:
        lines.append(f"- That run also had edits that were never committed, so they can't be compared: {', '.join(edits)}")

    for name in sorted(show & {*prompts}):
        if all(prompts[name]):  # a new prompt has no earlier text to compare with
            lines += ["", f"**{name}.md**, lines that changed:", "", *prompt_diff(*prompts[name])]
    return lines


def compare_documents(rows):
    """Averages before and after. Single scores move too much between runs to call them better or worse."""
    lines = []
    for kind, group in rows.groupby("kind", sort=False):
        scores = []
        for metric, (label, _) in DOCUMENT_SCORES.items():
            both = pd.DataFrame({"before": pd.to_numeric(group[f"{metric}_before"]), "now": group[metric]}).dropna()
            scores.append(f"{label} {score_text(both['before'].mean())} to {score_text(both['now'].mean())}")
        lines.append(f"- {kind}, {len(group)} questions: {', '.join(scores)}")
    return lines


def compare(table, run, history):
    """The questions that went from right to wrong or back, and what changed in between."""
    asked = table[table["run_before"] != ""]
    if asked.empty:
        return "No earlier run here to compare with.", []

    wrong, was_wrong = table["result"] == "wrong", table["result_before"] == "wrong"
    known = table["last_right_before"] != ""
    groups = [
        ("Right before, wrong now", table[wrong & ~was_wrong & known], "last_right_before"),
        ("Wrong before, right now", table[(table["result"] == "right") & was_wrong], "run_before"),
        ("Still wrong", table[wrong & was_wrong], "last_right_before"),
        ("Wrong the first time it was asked", table[wrong & ~was_wrong & ~known], None),
    ]
    counts = [f"{title.lower()}: {len(rows)}" for title, rows, _ in groups if len(rows)]
    summary = f"{len(asked)} of {len(table)} questions were asked before. "
    summary += f"{'; '.join(counts).capitalize()}." if counts else "None went from right to wrong or back."
    lines = ["A change listed here is a place to look, not proof: the AI's answers also vary a little between runs."]
    show = {}  # earlier run: the prompts to print the changed lines of
    for title, rows, since_column in groups:
        if rows.empty:
            continue
        lines += ["", f"### {title}: {len(rows)}", ""]
        for row in rows.to_dict("records"):
            since = row[since_column] if since_column else ""
            lines.append(describe_question(row, since, history, run))
            if since in history:
                show.setdefault(since, set()).update(prompts_used(row))

    documents = asked[(asked["part"] == "documents") & (asked["result"] == "scored") & (asked["result_before"] == "scored")]
    if len(documents):
        lines += ["", "### Document scores, before and now", ""]
        lines += ["Only questions that both runs asked. Small moves happen even when nothing has changed.", ""]
        lines += compare_documents(documents)
    for since in {*documents["run_before"]} & {*history}:
        show.setdefault(since, set()).update(ROUTE_PROMPTS["rag"])
    if not show and asked["run_before"].max() in history:
        show[asked["run_before"].max()] = set()

    for since in sorted(show, reverse=True):
        lines += describe_changes(history[since], run, show[since])
    if not show:
        lines += ["", "The last run was made before runs kept their versions, so what changed since then isn't known."]
    return summary, lines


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
        names = ("kind", "problem", "full_question", "answer", "sql", "error")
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


def write_report(run, jobs, tables, crashes, file_name):
    scores, sections = {}, []
    for part in jobs:
        title, _, meaning = PARTS[part]
        if part in crashes:
            summaries, lines = {title: f"didn't finish: {crashes[part]}"}, []
        else:
            describe = describe_documents if part == "documents" else describe_checks
            summaries, lines = describe(title, tables[part])
        scores.update(summaries)
        sections += ["", f"## {title}", "", meaning, *([""] if lines else []), *lines]
    overview = [f"- **{name}:** {summary}" for name, summary in scores.items()]

    RESULTS.mkdir(exist_ok=True)
    report_path, rows_path = RESULTS / f"{file_name}_report.md", RESULTS / f"{file_name}_results.csv"
    history, compared, changes = read_history(), "Nothing finished, so there is nothing to compare.", []
    if tables:
        last = read_last_results()
        all_rows = pd.concat([tables[part] for part in jobs if part in tables])
        for name in ("history", "route", *DOCUMENT_SCORES):  # columns that only some parts have
            all_rows[name] = all_rows[name] if name in all_rows else None
        all_rows = add_last_results(all_rows.fillna({"history": "", "route": ""}), last, run)
        compared, changes = compare(all_rows, run, history)
        # A part that crashed keeps its last results, so the next run still has something to compare with
        kept = [name for name in all_rows if not name.endswith("_before") and name != "copy"]
        crashed = last[last["part"].isin(crashes)]
        all_rows = (pd.concat([all_rows, crashed]) if len(crashed) else all_rows)[kept]
        all_rows[["run", "part", *all_rows.columns.drop(["run", "part"])]].to_csv(rows_path, index=False)
    add_to_history(run, scores, history)

    config = RAGConfig()
    heading = [
        "# Eval report",
        "",
        f"{run_name(run)}, {run['what']}",
        "",
        f"- Settings: {config.llm_model}, top_k {config.top_k}, hybrid_weight {config.hybrid_weight}",
        f"- Loaded passages: {run['passages']}",
        f"- {describe_prompts(run)}",
        *([f"- Not committed: {run['not committed']}"] if run["not committed"] else []),
        "",
    ]
    comparison = ["", "## Compared with the last run", "", compared, *([""] if changes else []), *changes]
    report_path.write_text("\n".join(heading + overview + comparison + sections) + "\n", encoding="utf-8")

    print("\nSummary", *overview, sep="\n")
    print(f"\nCompared with the last run: {compared}")
    print(f"\nReport: {report_path}")
    if tables:
        print(f"Every question with its answer: {rows_path}")


def log_to_mlflow():
    """Returns True if it worked. MLflow is an extra, so a problem with it never stops the evals."""
    if os.getenv("GITHUB_ACTIONS"):  # that machine is gone after the run, and the scores are on the run's page
        return False
    try:
        titles = {title for title, _, _ in PARTS.values()}
        labels = {label: metric for metric, (label, _) in DOCUMENT_SCORES.items()}
        added = mlflow_log.log_runs(read_history(), RESULTS, titles, labels)
        print(f"MLflow: {added} new run{'' if added == 1 else 's'}. To compare: python evals/run_evals.py --mlflow")
        return True
    except Exception as error:
        print(f"MLflow: skipped ({one_line(error)})")
        return False


def main():
    parser = argparse.ArgumentParser(description="Run the evals and write one report")
    parser.add_argument("--part", choices=PARTS, help="Run only this part")
    parser.add_argument("--full", action="store_true", help="Use every document question, not a sample of 10")
    parser.add_argument("--mlflow", action="store_true", help="Only open the runs so far in MLflow, no AI calls")
    args = parser.parse_args()
    if args.mlflow:
        if log_to_mlflow():
            mlflow_log.open_page(RESULTS)
        return
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Add it to .env first.")

    rows = read_dataset()
    jobs = {part: rows_for(part, rows, args.full) for part in PARTS if args.part in (None, part)}
    calls = sum(len(jobs[part]) * PARTS[part][1] for part in jobs) + JUDGE_CHECK_CALLS * ("judge" in jobs)
    mode = f"{'full' if args.full else 'quick'} run" + (f", only {args.part}" if args.part else "")
    print(f"Running {len(jobs)} of {len(PARTS)} parts ({mode}, about {calls} AI calls)...")
    run = describe_run(mode)
    print(describe_prompts(run))

    tables, crashes = run_parts(jobs)
    # A small run gets its own files, so it never replaces the results of a bigger one
    file_name = "_".join(["eval", *([args.part] if args.part else []), *(["full"] if args.full else [])])
    write_report(run, jobs, tables, crashes, file_name)
    log_to_mlflow()


if __name__ == "__main__":
    main()
