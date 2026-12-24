import duckdb

from pathlib import Path

from app.services.sql_guard import validate_select_sql

REPO_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = REPO_ROOT / "resources" / "data" / "hr" / "hr_data.csv"
DB_PATH = REPO_ROOT / "hr_db" / "employees.duckdb"

def _ensure_employees_table(_conn):

    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"HR CSV not found: {CSV_PATH}")

    _conn.sql(
    f'''
    CREATE OR REPLACE TABLE employees AS
    SELECT * FROM read_csv_auto('{str(CSV_PATH)}', header=true)
    '''
)

_conn=None

def get_connection():
    global _conn
    
    if _conn is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)   
        conn = duckdb.connect(str(DB_PATH))
        _ensure_employees_table(conn)
        # The CSV is loaded, so the database needs no other files from here on.
        conn.execute("SET enable_external_access = false")
        conn.execute("SET lock_configuration = true")
        _conn = conn
    return _conn

def _list_values(conn, column: str) -> str:
    """Every value in a column, quoted for SQL: 'Finance', 'HR', ..."""
    rows = conn.execute(
        f"SELECT DISTINCT {column} FROM employees WHERE {column} IS NOT NULL ORDER BY 1"
    ).fetchall()
    values = ", ".join("'" + str(value).replace("'", "''") + "'" for (value,) in rows)
    # The text goes into a prompt template, where single braces mark a placeholder
    return values.replace("{", "{{").replace("}", "}}")

def get_schema_description() -> str:
    """Return a prompt-ready description of the employees table."""
    conn = get_connection()
    rows = conn.execute("DESCRIBE employees").fetchall()
    # DESCRIBE columns: column_name, column_type, null, key, default, extra

    lines = [
        "Table: employees",
        "Columns:",
    ]
    for row in rows:
        col_name, col_type = row[0], row[1]
        lines.append(f"- {col_name} ({col_type})")

    lines.extend(
        [
            "",
            "Notes:",
            "- manager_id references employees.employee_id (org hierarchy).",
            "- Use ILIKE or lower() for name matching.",
            f"- department is one of: {_list_values(conn, 'department')}.",
            f"- location is one of: {_list_values(conn, 'location')}.",
            "- If the user words a department or location differently, use the value from these lists that means the same.",
            "- For manager chains, use a recursive CTE joining manager_id → employee_id.",
            "- Only query the employees table. SELECT / WITH only.",
        ]
    )
    return "\n".join(lines)


def run_select(conn, query: str, row_limit: int = 50):
    safe_sql = validate_select_sql(query, row_limit=row_limit)
    rel = conn.execute(safe_sql)
    cols = [col[0] for col in rel.description]
    rows = rel.fetchall()
    return [dict(zip(cols, row)) for row in rows[:row_limit]]


if __name__ == "__main__":
    conn = get_connection()
    print(
        run_select(
            conn,
            "SELECT employee_id, full_name FROM employees WHERE manager_id = 'FINEMP1006'",
        )
    )

    # Connection smoke checks (DuckDB itself should refuse these)
    for bad in (
        f"SELECT * FROM read_csv('{CSV_PATH}')",
        "SET lock_configuration = false",
    ):
        try:
            conn.execute(bad)
            print(f"UNEXPECTED PASS: {bad}")
        except duckdb.Error as exc:
            print(f"refused ok: {bad!r} -> {exc}")

    # Guard smoke checks (should raise ValueError)
    for bad in (
        "DELETE FROM employees",
        "SELECT 1; DROP TABLE employees",
        "SELECT * FROM read_csv_auto('x.csv')",
        "SELECT * FROM enable_profiling()",
        "SELECT * FROM enable_logging()",
    ):
        try:
            validate_select_sql(bad)
            print(f"UNEXPECTED PASS: {bad}")
        except ValueError as exc:
            print(f"rejected ok: {bad!r} -> {exc}")