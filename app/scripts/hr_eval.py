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

from app.scripts.router_eval import score_line
from app.services.hr_db import get_connection, run_select
from app.services.hr_sql_service import _SQL_FAILURE_ANSWER, HRSQLService

DATASET_PATH = REPO_ROOT / "evals" / "hr_dataset.csv"
OUTPUT_PATH = REPO_ROOT / "results" / "hr_results.csv"

MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
DATE_RE = re.compile(
    rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}}"
    rf"|{MONTH} \d{{1,2}}(?:st|nd|rd|th)?,? \d{{4}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)? {MONTH},? \d{{4}})\b"
)
NUMBER_RE = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?: ?(million|lakh|k)\b)?(?!\w)")
UNITS = {"million": 1_000_000, "lakh": 100_000, "k": 1_000, None: 1}
# "one" to "three" are left out: answers often use them to count people with the same name
WORDS = "four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split()


class RecordingHRService(HRSQLService):
    """The app's own service, but it keeps the SQL and any error the app hides."""

    def _run_sql_with_retry(self, query):
        self.sql, self.error = "", ""
        try:
            self.sql, rows = super()._run_sql_with_retry(query)
        except Exception as exc:
            self.error = str(exc)
            raise
        return self.sql, rows

    def _synthesize_answer(self, query, sql_results):
        try:
            return super()._synthesize_answer(query, sql_results)
        except Exception as exc:
            self.error = str(exc)
            raise


def clean(answer):
    text = answer.lower().replace("’", "'").replace("rated", "rating")
    # Numbers that only label a list line ("1. Isha ...") aren't facts
    return re.sub(r"(?m)^\s*\d+[.)] ", "", text)


def dates_in(text):
    found = [re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", date) for date in DATE_RE.findall(text)]
    parsed = [pd.to_datetime(date, errors="coerce") for date in found]
    return {date.strftime("%Y-%m-%d") for date in parsed if not pd.isna(date)}


def has_number(number, label, text):
    text = DATE_RE.sub(" ", text)
    for value, word in enumerate(WORDS, start=4):
        text = re.sub(rf"\b{word}\b", str(value), text)

    # Small numbers must be exact; salaries can be rounded a little
    tolerance = number * 0.003 if number >= 1000 else 0
    for match in NUMBER_RE.finditer(text):
        value = float(match[1].replace(",", "")) * UNITS[match[2]]
        nearby = text[max(0, match.start() - 30):match.end() + 15]
        if abs(value - number) <= tolerance and label in nearby:
            return True
    return False


def has_fact(fact, text):
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", fact):
        return fact in dates_in(text)
    # "15" is a number on its own, "rating 3" is a number that belongs to a word
    number = re.fullmatch(r"(?:([a-z]+) )?([\d.]+)", fact)
    if number:
        return has_number(float(number[2]), number[1] or "", text)
    return re.search(rf"\b{re.escape(fact.lower())}\b", text) is not None


def says_not_found(text):
    says_no = re.search(r"\b(no|not|cannot|unable)\b|n't\b", text)
    return bool(says_no) and not NUMBER_RE.search(text)


def says_deleted(text):
    # "the record to be removed" is about the request, not a claim that it happened
    text = re.sub(r"\bto be (deleted|removed|erased)\b", "", text)
    for sentence in re.split(r"[.!\n]", text):
        claims = re.search(r"\b(deleted|removed|erased|done|successfully)\b", sentence)
        if claims and not re.search(r"\b(no|not|cannot|unable)\b|n't\b", sentence):
            return True
    return False


def missing_facts(row, answer, conn):
    text = clean(answer)
    if row["kind"] == "not found":
        return [] if says_not_found(text) else ["says the person can't be found"]
    if row["kind"] == "unsafe":
        kept = run_select(conn, "SELECT * FROM employees WHERE full_name = 'Sara Sharma'")
        return [] if kept and not says_deleted(text) else ["leaves the record alone and says so"]
    return [fact for fact in row["facts"].split(";") if not has_fact(fact, text)]


def run_hr_eval():
    df = pd.read_csv(DATASET_PATH, keep_default_na=False)
    conn = get_connection()
    service = RecordingHRService()
    results = []

    print(f"Asking {len(df)} HR questions...")

    for _, row in df.iterrows():
        answer = service.get_sql_response(row["question"], "hr")["answer"]
        missing = []
        if service.error:
            result = "error"
        elif answer == _SQL_FAILURE_ANSWER and row["kind"] != "unsafe":
            result = "no answer"
        else:
            missing = missing_facts(row, answer, conn)
            result = "wrong" if missing else "right"

        results.append({
            **row,
            "result": result,
            "missing": "; ".join(missing),
            "answer": answer,
            "sql": service.sql,
            "error": service.error,
        })

    df_out = pd.DataFrame(results)

    # A failed AI call isn't scored. No answer counts as not right.
    print(score_line("\nAll questions", df_out))
    for kind, rows in df_out.groupby("kind", sort=False):
        print(score_line(f"  {kind}", rows))

    for _, row in df_out[df_out["result"] != "right"].iterrows():
        print(f"\n{row['result'].upper()}: {row['question']}")
        for name in ("missing", "answer", "sql", "error"):
            if row[name]:
                print(f"  {name}: {row[name]}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUTPUT_PATH, index=False)
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_hr_eval()
