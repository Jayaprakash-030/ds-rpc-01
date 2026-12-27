"""The Postgres database that holds the document passages and the employees table.

Postgres runs on its own, beside the app. The settings and the two passwords come from .env.
"""

import os
from pathlib import Path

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
"""


def _setting(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Add it to .env.")
    return value


def _open(user, password):
    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB", "finsolve"),
        user=user,
        password=password,
        connect_timeout=5,
    )


def connect():
    """The app's own login. "with connect() as conn:" saves the changes and closes at the end."""
    return _open(os.getenv("POSTGRES_USER", "postgres"), _setting("POSTGRES_PASSWORD"))


def connect_hr_reader():
    """The login for SQL written by the AI. It can read the employees table and nothing else."""
    conn = _open("hr_reader", _setting("HR_READER_PASSWORD"))
    conn.read_only = True
    # Averages arrive as plain numbers like 3.5, not as Decimal objects
    conn.adapters.register_loader("numeric", FloatLoader)
    return conn


def create_tables(conn):
    """Create whatever is missing: the tables, the hr_reader login and its rights."""
    conn.execute(TABLES)
    if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname = 'hr_reader'").fetchone():
        conn.execute("CREATE ROLE hr_reader")
    password = sql.Literal(_setting("HR_READER_PASSWORD"))
    conn.execute(sql.SQL("ALTER ROLE hr_reader LOGIN PASSWORD {}").format(password))
    conn.execute("ALTER ROLE hr_reader SET statement_timeout = '5s'")
    conn.execute("GRANT SELECT ON employees TO hr_reader")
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
