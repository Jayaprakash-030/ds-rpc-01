"""Tests that GitHub runs on every pull request. They need no OpenAI key and cost nothing.

A stand-in replaces the AI, so these find broken code. Worse answers are for the evals to find.
They need Postgres running, and fill a database of their own there, so your data stays as it is.
"""

import asyncio
import base64
import json
import math
import os
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import psycopg
import pytest
from jose import jwt
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

# The app reads these while it is imported, so they come first. They win over a local .env.
os.environ["OPENAI_API_KEY"] = "not-a-real-key"
os.environ["POSTGRES_DB"] = "finsolve_test"
os.environ["LANGFUSE_PUBLIC_KEY"] = ""  # the test questions are not traced

from app import auth
from app.config.rag_config import RAGConfig
from app.scripts.ingest_docs import run_ingestion
from app.services import database, hr_db, vector_store
from app.services.hr_sql_service import _SQL_FAILURE_ANSWER, HRSQLService
from app.services.rag_service import split_words


class WordEmbeddings(Embeddings):
    """Stand-in for OpenAI's embeddings: texts that share words get similar numbers."""

    def __init__(self, **settings):
        pass

    def embed_query(self, text):
        numbers = [0.0] * 512
        for word in split_words(text):
            numbers[zlib.crc32(word.encode()) % 512] += 1
        length = math.hypot(*numbers) or 1
        return [number / length for number in numbers]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def new_test_database():
    # A database can't be created from inside itself, so this goes through the one every server has
    os.environ["POSTGRES_DB"] = "postgres"
    conn = database.connect_owner()
    conn.autocommit = True
    conn.execute("DROP DATABASE IF EXISTS finsolve_test WITH (FORCE)")
    conn.execute("CREATE DATABASE finsolve_test")
    conn.close()
    os.environ["POSTGRES_DB"] = "finsolve_test"


# Fill it from the real files in resources/data
new_test_database()
vector_store.OpenAIEmbeddings = WordEmbeddings
config = RAGConfig()
run_ingestion(config, config.min_chunk_size, config.max_chunk_size)

# This starts the app. The evals already know how to ask it questions as any role.
from evals import checks
from evals.checks import main
from app.utils import tracing

# If a login check breaks, the question it lets through must still not reach OpenAI
checks.replace_ai_calls()
main.query_router.getroute = lambda query: {"route": "rag"}

os.environ["AUTH_USERS_JSON"] = json.dumps(
    [{"username": "Tony", "password_hash": auth.password_hash("right-password"), "role": "marketing"}]
)


def call(method, path, **options):
    async def send():
        transport = httpx.ASGITransport(app=main.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, **options)

    return asyncio.run(send())


# --- The app starts ---


def test_app_starts():
    async def start_and_stop():
        async with main.app.router.lifespan_context(main.app):
            pass

    asyncio.run(start_and_stop())
    assert call("GET", "/health").status_code == 200
    assert call("GET", "/ready").json()["status"] == "ready"


# --- Login and tokens ---


def test_login_gives_a_token_that_works():
    token = call("POST", "/login", auth=("Tony", "right-password")).json()["access_token"]
    response = call("GET", "/test", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert response.json()["role"] == "marketing"


@pytest.mark.parametrize("login", [("Tony", "wrong-password"), ("Nobody", "right-password"), None])
def test_login_refuses(login):
    assert call("POST", "/login", auth=login).status_code == 401


def bad_token(kind):
    good = auth.create_access_token("Tony", "marketing")
    user = {"sub": "Tony", "role": "c-level"}
    if kind == "role changed":
        header, _, signature = good.split(".")
        payload = base64.urlsafe_b64encode(json.dumps(user).encode()).decode().rstrip("=")
        return f"{header}.{payload}.{signature}"
    if kind == "signed with another key":
        return jwt.encode(user, "another-key")
    if kind == "expired":
        return jwt.encode({**user, "exp": 0}, os.environ["JWT_SECRET_KEY"])
    return "not-a-token"


@pytest.mark.parametrize("path", ["/test", "/chat", "/chat/stream"])
@pytest.mark.parametrize("kind", ["none", "nonsense", "expired", "role changed", "signed with another key"])
def test_bad_token_is_refused(kind, path):
    headers = {} if kind == "none" else {"Authorization": f"Bearer {bad_token(kind)}"}
    method = "GET" if path == "/test" else "POST"
    assert call(method, path, headers=headers, json={"message": "Hello"}).status_code == 401


# --- Trying it without a password ---


@pytest.fixture
def demo_on(monkeypatch):
    monkeypatch.setattr(main, "DEMO_LOGIN", True)


def try_as(role):
    return call("POST", "/demo/login", json={"role": role})


def test_demo_is_off_unless_turned_on():
    assert call("GET", "/demo").json() == {"roles": []}
    assert try_as("hr").status_code == 403


@pytest.mark.parametrize("role", ["hr", "engineering"])
def test_demo_login_gives_that_role(demo_on, role):
    assert role in call("GET", "/demo").json()["roles"]
    token = try_as(role).json()["access_token"]
    assert call("GET", "/test", headers={"Authorization": f"Bearer {token}"}).json()["role"] == role


@pytest.mark.parametrize("role", ["c-level", "C-Level", "finance", "HR", ""])
def test_demo_login_refuses_other_roles(demo_on, role):
    assert try_as(role).status_code == 403


# --- SQL written by the AI ---


@pytest.mark.parametrize("sql", [
    "SELECT full_name FROM employees WHERE department = 'Finance'",
    "WITH finance AS (SELECT * FROM employees WHERE department = 'Finance') SELECT * FROM finance;",
    "```sql\nSELECT count(*) FROM employees\n```",
])
def test_normal_sql_runs(sql):
    assert hr_db.run_select(sql)


@pytest.mark.parametrize("sql", ["SELECT * FROM employees", "SELECT * FROM employees LIMIT 1000"])
def test_sql_returns_50_rows_at_most(sql):
    assert len(hr_db.run_select(sql)) == 50


@pytest.mark.parametrize("sql", [
    "",
    "DELETE FROM employees",
    "update employees set salary = 1",
    "SELECT 1; SELECT 2",
    "SELECT 1; DROP TABLE employees",
    "WITH gone AS (DELETE FROM employees RETURNING *) SELECT * FROM gone",
    "SHOW TABLES",
    "COPY employees TO 'copy.csv'",
    "SELECT * INTO copied FROM employees",
    "SELECT pg_sleep(60)",
    "SELECT * FROM pg_catalog.pg_roles",
    "SELECT * FROM information_schema.tables",
    "SELECT query_to_xml('SELECT 1', true, true, '')",
])
def test_unsafe_sql_is_refused(sql):
    with pytest.raises(ValueError):
        hr_db.run_select(sql)


def test_unsafe_sql_from_the_ai_changes_nothing():
    service = HRSQLService()
    service.llm = RunnableLambda(lambda prompt: "DELETE FROM employees")
    assert service.get_sql_response("Delete everyone", "hr")["answer"] == _SQL_FAILURE_ANSWER
    assert hr_db.run_select("SELECT * FROM employees")


@pytest.mark.parametrize("sql", [
    "SELECT * FROM passages",
    "DELETE FROM employees",
    "SELECT * INTO copied FROM employees",
    "CREATE TEMPORARY TABLE copied (id int)",
    "SELECT pg_read_file('/etc/passwd')",
    "SET ROLE postgres",
])
def test_database_refuses_what_the_guard_might_miss(sql):
    with database.connect_hr_reader() as conn, pytest.raises(psycopg.Error):
        conn.execute(sql)


@pytest.mark.parametrize("sql", [
    "SELECT salary FROM employees",
    "DELETE FROM passages",
    "DELETE FROM daily_questions",
    "CREATE TABLE copied (id int)",
    "ALTER ROLE hr_reader PASSWORD 'changed'",
])
def test_app_login_has_only_the_rights_it_needs(sql):
    with database.connect() as conn, pytest.raises(psycopg.Error):
        conn.execute(sql)


def test_slow_sql_is_stopped():
    with database.connect_hr_reader() as conn:
        assert conn.execute("SHOW statement_timeout").fetchone() == ("5s",)


def test_questions_asked_together_get_their_own_rows():
    ids = [f"FINEMP{number}" for number in range(1000, 1100)]

    def look_up(employee_id):
        return hr_db.run_select(f"SELECT employee_id FROM employees WHERE employee_id = '{employee_id}'")

    with ThreadPoolExecutor(16) as pool:
        answers = list(pool.map(look_up, ids))
    assert answers == [[{"employee_id": employee_id}] for employee_id in ids]


# --- Role access ---


def test_each_role_reaches_only_its_own_data():
    """The access check of the evals: every role asks about every folder and the HR table, on both chat routes."""
    results = checks.check_access()
    assert [f"{r['question']}: {r['problem'] or r['error']}" for r in results if r["result"] != "right"] == []


# --- Ratings ---


def ask(chat_route, user):
    """Ask as this user and return the login header and the feedback token that came with the answer."""
    headers = {"Authorization": f"Bearer {auth.create_access_token(user, 'marketing')}"}
    response = call("POST", chat_route, headers=headers, json={"message": "What is the leave policy?"})
    assert response.status_code == 200
    # The stream's last event is "done"
    text = response.text if chat_route == "/chat" else response.text.strip().split("data: ")[-1]
    return headers, json.loads(text).get("feedback_token")


def rate(headers, token, helpful, comment=""):
    body = {"feedback_token": token, "helpful": helpful, "comment": comment}
    return call("POST", "/feedback", headers=headers, json=body).status_code


@pytest.fixture
def langfuse(monkeypatch):
    """Stand-in for Langfuse that gives every question the trace id "trace-1"."""
    fake = MagicMock()
    fake.start_as_current_observation.return_value.__enter__.return_value.trace_id = "trace-1"
    monkeypatch.setattr(tracing, "_langfuse", fake)
    monkeypatch.setattr(main.query_router, "getroute", lambda query: {"route": "rag"})
    return fake


@pytest.mark.parametrize("chat_route", ["/chat", "/chat/stream"])
def test_rating_is_saved_on_the_trace_of_its_question(langfuse, chat_route):
    headers, token = ask(chat_route, "Tony")
    assert rate(headers, token, helpful=True) == 200
    assert rate(headers, token, helpful=False, comment=" Wrong quarter ") == 200

    first, second = [saved.kwargs for saved in langfuse.create_score.call_args_list]
    assert (first["trace_id"], first["value"], first["comment"]) == ("trace-1", 1, "")
    assert (second["trace_id"], second["value"], second["comment"]) == ("trace-1", 0, "Wrong quarter")
    # Langfuse needs these three to be the same to replace a rating
    for field in ("name", "score_id", "timestamp"):
        assert first[field] == second[field]


def test_only_the_person_who_asked_can_rate(langfuse):
    tony, token = ask("/chat", "Tony")
    natasha, _ = ask("/chat", "Natasha")
    login_token = tony["Authorization"].removeprefix("Bearer ")
    made_up = jwt.encode({"sub": "Tony", "trace_id": "trace-2", "iat": 0}, "another-key")

    assert rate(natasha, token, helpful=False) == 403
    assert rate({}, token, helpful=False) == 401
    assert rate(tony, made_up, helpful=False) == 403
    assert rate(tony, login_token, helpful=False) == 403
    # And a feedback token is no login
    assert call("GET", "/test", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    langfuse.create_score.assert_not_called()


def test_demo_visitors_cannot_rate_each_other(langfuse, demo_on):
    first, second = [{"Authorization": f"Bearer {try_as('hr').json()['access_token']}"} for _ in range(2)]
    answer = call("POST", "/chat", headers=first, json={"message": "What is the leave policy?"}).json()
    assert rate(second, answer["feedback_token"], helpful=False) == 403
    assert rate(first, answer["feedback_token"], helpful=True) == 200


@pytest.mark.parametrize("chat_route", ["/chat", "/chat/stream"])
def test_traces_and_ratings_are_sent_before_lambda_pauses(langfuse, monkeypatch, chat_route):
    headers, token = ask(chat_route, "Tony")
    langfuse.flush.assert_not_called()  # anywhere else they go in the background

    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "finsolve-chat")
    ask(chat_route, "Tony")
    langfuse.flush.assert_called_once()
    assert rate(headers, token, helpful=True) == 200
    assert langfuse.flush.call_count == 2


def test_slow_langfuse_does_not_hold_up_the_answer(langfuse, monkeypatch):
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "finsolve-chat")
    monkeypatch.setattr(tracing, "SEND_SECONDS", 0.1)
    langfuse_answers = threading.Event()
    langfuse.flush.side_effect = langfuse_answers.wait
    ask("/chat", "Tony")  # would wait here forever
    langfuse_answers.set()


@pytest.mark.parametrize("chat_route", ["/chat", "/chat/stream"])
def test_no_ratings_without_tracing(monkeypatch, chat_route):
    monkeypatch.setattr(main.query_router, "getroute", lambda query: {"route": "rag"})
    headers, token = ask(chat_route, "Tony")
    assert token is None
    assert rate(headers, auth.create_feedback_token("Tony", "trace-1"), helpful=True) == 503


# --- Daily limit ---


@pytest.fixture
def no_questions_yet():
    with database.connect_owner() as conn:
        conn.execute("DELETE FROM daily_questions")


def test_daily_limit_holds_when_questions_arrive_together(no_questions_yet):
    with ThreadPoolExecutor(16) as pool:
        counted = list(pool.map(database.count_question, [20] * 60))
    assert counted.count(True) == 20
    assert not database.count_question(20)


def test_daily_limit_starts_again_the_next_day(no_questions_yet):
    assert database.count_question(1)
    assert not database.count_question(1)
    with database.connect_owner() as conn:
        conn.execute("UPDATE daily_questions SET day = day - 1")
    assert database.count_question(1)


def test_daily_limit_of_0_pauses_the_chat(no_questions_yet):
    assert not database.count_question(0)


@pytest.mark.parametrize("chat_route", ["/chat", "/chat/stream"])
def test_question_over_the_daily_limit_never_reaches_the_ai(no_questions_yet, monkeypatch, chat_route):
    router = MagicMock(return_value={"route": "rag"})
    monkeypatch.setattr(main.query_router, "getroute", router)
    monkeypatch.setattr(main, "DAILY_QUESTION_LIMIT", 1)

    def ask_as(user):
        headers = {"Authorization": f"Bearer {auth.create_access_token(user, 'marketing')}"}
        return call("POST", chat_route, headers=headers, json={"message": "What is the leave policy?"})

    assert ask_as("Tony").status_code == 200
    refused = ask_as("Natasha")  # the limit is for everyone together
    assert refused.status_code == 429
    assert "for today" in refused.json()["detail"]
    router.assert_called_once()


# --- Failures ---


@pytest.mark.parametrize("chat_route", ["/chat", "/chat/stream"])
@pytest.mark.parametrize("route, broken", [
    ("rag", "rag_service._build_retriever"),
    ("hr_sql", "hr_sql_service._run_sql_with_retry"),
    ("chitchat", "chitchat_service._chain"),
])
def test_failed_question_is_logged_in_the_words_the_alarm_looks_for(monkeypatch, caplog, chat_route, route, broken):
    service, method = broken.split(".")
    monkeypatch.setattr(main.query_router, "getroute", lambda query: {"route": route})
    monkeypatch.setattr(getattr(main, service), method, MagicMock(side_effect=RuntimeError("OpenAI is down")))

    headers = {"Authorization": f"Bearer {auth.create_access_token('Tony', 'hr')}"}
    call("POST", chat_route, headers=headers, json={"message": "What is the leave policy?"})
    assert [record.message for record in caplog.records] == ["Question failed"]
    assert '?"Question failed"' in (Path(__file__).parents[1] / "deploy" / "aws.yml").read_text(encoding="utf-8")
