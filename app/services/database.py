"""The Postgres database that holds the document passages and the employees table.

Postgres runs on its own, beside the app or at a provider like Neon. The settings and passwords come from .env.
There are three logins:
- the owner makes the tables and loads the data. Only the ingestion script and the tests use it.
- chat_app is the app's own. It reads the passages and counts the questions of the day.
- hr_reader runs the SQL written by the AI. It reads the employees table.
"""

import os
from pathlib import Path

import certifi
import psycopg
from dotenv import load_dotenv
from psycopg import sql
from psycopg.types.numeric import FloatLoader

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

# "vector" is the pgvector type: the list of numbers that captures the meaning of a text.
# Search compares the question with every passage, which is quick for a few hundred of them.
TABLES = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS passages (
    id        integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    role      text   NOT NULL,  -- the folder the file is in, which decides who may read it
    content   text   NOT NULL,
    metadata  jsonb  NOT NULL,  -- the file name and the headings above the passage
    embedding vector NOT NULL
);

CREATE TABLE IF NOT EXISTS employees (
    employee_id        text PRIMARY KEY,
    full_name          text,
    role               text,
    department         text,
    email              text,
    location           text,
    date_of_birth      date,
    date_of_joining    date,
    manager_id         text,
    salary             numeric,
    leave_balance      integer,
    leaves_taken       integer,
    attendance_pct     numeric,
    performance_rating integer,
    last_review_date   date
);

CREATE TABLE IF NOT EXISTS daily_questions (
    day   date    PRIMARY KEY,
    asked integer NOT NULL
);
"""

# What each login may do. Everything that isn't listed is refused.
LOGINS = {
    "chat_app": """
        GRANT SELECT ON passages TO chat_app;
        GRANT SELECT (employee_id) ON employees TO chat_app;  -- enough to count them for /ready
        GRANT SELECT, INSERT, UPDATE ON daily_questions TO chat_app;
    """,
    "hr_reader": """
        ALTER ROLE hr_reader SET statement_timeout = '5s';
        GRANT SELECT ON employees TO hr_reader;
    """,
}


def _setting(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Add it to .env.")
    return value


def _open(user, password):
    sslmode = os.getenv("POSTGRES_SSLMODE", "prefer")
    # verify-full also checks that the server is who it says it is, against the usual list of authorities
    authorities = {"sslrootcert": certifi.where()} if sslmode == "verify-full" else {}
    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB", "finsolve"),
        user=user,
        password=password,
        connect_timeout=10,  # a sleeping Neon database needs a moment to wake up
        sslmode=sslmode,
        **authorities,
    )


def connect_owner():
    """The login that owns the tables. "with connect_owner() as conn:" saves the changes and closes at the end."""
    return _open(os.getenv("POSTGRES_USER", "postgres"), _setting("POSTGRES_PASSWORD"))


def connect():
    """The app's own login."""
    return _open("chat_app", _setting("CHAT_APP_PASSWORD"))


def connect_hr_reader():
    """The login for SQL written by the AI. It can read the employees table and nothing else."""
    conn = _open("hr_reader", _setting("HR_READER_PASSWORD"))
    conn.read_only = True
    # Averages arrive as plain numbers like 3.5, not as Decimal objects
    conn.adapters.register_loader("numeric", FloatLoader)
    return conn


def create_tables(conn):
    """Create whatever is missing: the tables, the two logins and their rights."""
    conn.execute(TABLES)
    for login, rights in LOGINS.items():
        name = sql.Identifier(login)
        if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", [login]).fetchone():
            conn.execute(sql.SQL("CREATE ROLE {}").format(name))
        password = sql.Literal(_setting(f"{login.upper()}_PASSWORD"))
        conn.execute(sql.SQL("ALTER ROLE {} LOGIN PASSWORD {}").format(name, password))
        conn.execute(rights)
    # Without these, any login could make tables of its own
    conn.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
    conn.execute(sql.SQL("REVOKE TEMPORARY ON DATABASE {} FROM PUBLIC").format(sql.Identifier(conn.info.dbname)))


def count_rows():
    """How much is stored, for the readiness check."""
    with connect() as conn:
        passages, employees = conn.execute(
            "SELECT (SELECT count(*) FROM passages), (SELECT count(*) FROM employees)"
        ).fetchone()
    return passages, employees


def count_question(limit):
    """Add one to today's questions. Returns False, and adds nothing, once the limit is reached.

    It is one statement, so questions that arrive at the same moment are counted one after the other.
    """
    with connect() as conn:
        counted = conn.execute(
            """
            INSERT INTO daily_questions AS today (day, asked)
            SELECT (now() AT TIME ZONE 'UTC')::date, 1 WHERE %(limit)s > 0
            ON CONFLICT (day) DO UPDATE SET asked = today.asked + 1 WHERE today.asked < %(limit)s
            RETURNING asked
            """,
            {"limit": limit},
        ).fetchone()
    return counted is not None
