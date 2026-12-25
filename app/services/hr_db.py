"""The employees table: loading it, describing it to the AI, and running the SQL the AI writes."""

from pathlib import Path

from app.services.database import connect_hr_reader
from app.services.sql_guard import validate_select_sql

CSV_PATH = Path(__file__).resolve().parents[2] / "resources" / "data" / "hr" / "hr_data.csv"


def load_employees(conn):
    """Replace the table with what the CSV has now. A changed column or a bad value stops the load."""
    conn.execute("SET LOCAL datestyle = 'ISO, MDY'")  # the CSV has dates like 4/3/91, month first
    conn.execute("DELETE FROM employees")
    with conn.cursor().copy("COPY employees FROM STDIN (FORMAT csv, HEADER match)") as copy:
        copy.write(CSV_PATH.read_bytes())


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
    with connect_hr_reader() as conn:
        columns = conn.execute(
            """
            SELECT column_name, data_type FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'employees'
            ORDER BY ordinal_position
            """
        ).fetchall()
        departments = _list_values(conn, "department")
        locations = _list_values(conn, "location")

    lines = [
        "Table: employees",
        "Columns:",
        *(f"- {name} ({data_type})" for name, data_type in columns),
        "",
        "Notes:",
        "- manager_id references employees.employee_id (org hierarchy).",
        "- Use ILIKE or lower() for name matching.",
        f"- department is one of: {departments}.",
        f"- location is one of: {locations}.",
        "- If the user words a department or location differently, use the value from these lists that means the same.",
        "- For manager chains, use a recursive CTE joining manager_id → employee_id.",
        "- Only query the employees table. SELECT / WITH only.",
    ]
    return "\n".join(lines)


def run_select(query: str, row_limit: int = 50):
    """Run SQL written by the AI. Every call opens a connection of its own, as the read-only hr_reader."""
    safe_sql = validate_select_sql(query, row_limit=row_limit)
    with connect_hr_reader() as conn:
        result = conn.execute(safe_sql)
        columns = [column.name for column in result.description]
        return [dict(zip(columns, row)) for row in result.fetchmany(row_limit)]
