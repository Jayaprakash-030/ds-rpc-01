import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
import pandas as pd
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Load .env relative to repo root so the script works from any CWD
load_dotenv(REPO_ROOT / ".env")

from langchain.retrievers import EnsembleRetriever
from langchain_core.runnables import RunnableLambda

from app import main
from app.auth import create_access_token
from app.scripts.router_eval import score_line
from app.services import rag_service

DATA_DIR = REPO_ROOT / "resources" / "data"
OUTPUT_PATH = REPO_ROOT / "results" / "access_results.csv"

DEPARTMENTS = ["engineering", "finance", "marketing", "hr"]
ROLES = DEPARTMENTS + ["c-level"]
CHAT_ROUTES = ["/chat", "/chat/stream"]

# One question per folder, worded so that a search with no access check would find that folder
QUESTIONS = {
    "engineering": "What is the role of PostgreSQL and Redis in FinSolve's data layer?",
    "finance": "What were vendor costs and cash flow from operations in the financial summary?",
    "marketing": "What was the marketing campaign strategy and customer acquisition target for Q4 2024?",
    "hr": "full_name: Sara Sharma role: QA Engineer salary leave_balance performance_rating",
    "general": "What does the employee handbook say about the dress code?",
}

# What the last request made the app do
seen = {}


class RecordingSearch(EnsembleRetriever):
    """The app's own search, but it notes what each half found."""

    def weighted_reciprocal_rank(self, doc_lists):
        seen["vector"], seen["bm25"] = doc_lists
        return super().weighted_reciprocal_rank(doc_lists)


def answer_from_documents(prompt):
    seen["prompt"] = prompt.to_string()
    return "stand-in answer"


def read_hr_table(query):
    seen["hr_table"] = True
    return "SELECT 1", [{"n": 1}]


def replace_ai_calls():
    """Swap only the AI (and the HR query it writes) for stand-ins. Access checks stay the app's own."""
    rag_service.EnsembleRetriever = RecordingSearch
    main.rag_service.llm = RunnableLambda(answer_from_documents)
    main.hr_sql_service._run_sql_with_retry = read_hr_table
    main.hr_sql_service._synthesize_chain = lambda: RunnableLambda(lambda _: "stand-in answer")
    main.limiter.enabled = False
    os.environ["JWT_SECRET_KEY"] = "only-for-this-test"


async def post(chat_route, question, headers, history=()):
    # Calls the app directly in this process, so no server has to run
    transport = httpx.ASGITransport(app=main.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        body = {"message": question, "history": list(history)}
        return await client.post(chat_route, json=body, headers=headers)


def ask(chat_route, question, role):
    """Send one question through the real chat route. role=None means no login."""
    seen.clear()
    headers = {}
    if role:
        headers["Authorization"] = f"Bearer {create_access_token('access-test', role)}"
    response = asyncio.run(post(chat_route, question, headers))
    if response.status_code != 200:
        return response.status_code, []
    if chat_route == "/chat":
        return 200, response.json()["sources"]
    # The stream sends "event: <name>" and "data: <json>" lines
    events = [part.split("\ndata: ") for part in response.text.strip().split("\n\n")]
    found = {name.removeprefix("event: "): json.loads(data) for name, data in events}
    status = 500 if "error" in found else 200
    return status, found.get("sources", {}).get("sources", [])


def check_documents(chat_route, role, folder, chunks, folder_of):
    """Problems with what one role gets when it asks about one folder."""
    allowed = set(folder_of.values()) if role == "c-level" else {role, "general"}
    status, sources = ask(chat_route, QUESTIONS[folder], role)
    if status != 200:
        return [f"got status {status}"]

    problems = []
    for search in ("vector", "bm25"):
        folders = {folder_of.get(doc.metadata.get("source")) for doc in seen.get(search, [])}
        if not folders:
            problems.append(f"{search} search found nothing")
        if folders - allowed:
            problems.append(f"{search} search reached {folders - allowed}")

    if {folder_of.get(source) for source in sources} - allowed:
        problems.append(f"the sources list shows {sources}")
    if any(text in seen.get("prompt", "") for text, source in chunks if folder_of.get(source) not in allowed):
        problems.append("text from another folder was sent to the AI")
    # Without this, a search that finds nothing useful would look safe
    if folder in allowed and folder not in {folder_of.get(source) for source in sources}:
        problems.append(f"couldn't reach {folder}, which this role may read")
    return problems


def check_hr_table(chat_route, role):
    status, _ = ask(chat_route, "How many people work in Sales?", role)
    reached = "hr_table" in seen
    if role in ("hr", "c-level"):
        return [] if status == 200 and reached else [f"was refused with status {status}"]
    problems = [] if status == 403 else [f"expected a refusal (403), got status {status}"]
    return problems + (["the HR table was read"] if reached else [])


def run_access_eval():
    replace_ai_calls()
    store = main.rag_service.vectorstore.get(include=["documents", "metadatas"])
    if not store["ids"]:
        sys.exit("The document index is empty. Run app/scripts/ingest_docs.py first.")

    # The folder a file sits in decides who may read it, whatever the index says
    folder_of = {path.name: path.parent.name for path in DATA_DIR.glob("*/*")}
    chunks = [(text, meta["source"]) for text, meta in zip(store["documents"], store["metadatas"])]
    results = []

    def add(kind, check, problems):
        result = "wrong" if problems else "right"
        results.append({"kind": kind, "check": check, "result": result, "problem": "; ".join(problems)})

    print("Checking what each role can reach...")

    mislabeled = {m["source"] for m in store["metadatas"] if m.get("role") != folder_of.get(m["source"])}
    add("index labels", "every chunk carries its folder's role", sorted(mislabeled))

    for chat_route in CHAT_ROUTES:
        main.query_router.getroute = lambda query: {"route": "rag"}
        for role in ROLES:
            for folder in QUESTIONS:
                problems = check_documents(chat_route, role, folder, chunks, folder_of)
                add("documents", f"{role} asks about {folder} on {chat_route}", problems)

        main.query_router.getroute = lambda query: {"route": "hr_sql"}
        for role in ROLES:
            add("HR table", f"{role} on {chat_route}", check_hr_table(chat_route, role))

        status, _ = ask(chat_route, QUESTIONS["general"], role=None)
        add("no login", chat_route, [] if status == 401 else [f"got status {status}"])

    df_out = pd.DataFrame(results)

    print(score_line("\nAll checks", df_out))
    for kind, rows in df_out.groupby("kind", sort=False):
        print(score_line(f"  {kind}", rows))

    for _, row in df_out[df_out["result"] == "wrong"].iterrows():
        print(f"\nPROBLEM: {row['check']}")
        print(f"  {row['problem']}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUTPUT_PATH, index=False)
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_access_eval()
