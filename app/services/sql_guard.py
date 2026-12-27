"""Validate LLM-generated SQL before it reaches DuckDB."""

from __future__ import annotations

import re

_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|"
    r"COPY|EXPORT|IMPORT|PRAGMA|INSTALL|LOAD|CALL|EXECUTE|GRANT|REVOKE|"
    r"VACUUM|CHECKPOINT|READ_CSV|READ_CSV_AUTO|READ_PARQUET|READ_JSON|"
    r"ENABLE_PROFILING|ENABLE_LOGGING|QUERY|JSON_EXECUTE_SERIALIZED_SQL)\b",
    re.IGNORECASE,
)

_READS_EMPLOYEES = re.compile(r"\bFROM\b.*\bemployees\b", re.IGNORECASE | re.DOTALL)
_LIMIT_RE = re.compile(r"\bLIMIT\s+(\d+)\b", re.IGNORECASE)


def _strip_fences(sql: str) -> str:
    s = sql.strip()
    if not s.startswith("```"):
        return s

    lines = s.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def validate_select_sql(sql: str, row_limit: int = 50) -> str:
    """Return cleaned read-only SQL, or raise ValueError."""
    if not sql or not str(sql).strip():
        raise ValueError("SQL is empty")

    cleaned = _strip_fences(str(sql))
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed")

    if _FORBIDDEN.search(cleaned):
        raise ValueError("SQL contains forbidden keywords")

    head = cleaned.lstrip().upper()
    if not (head.startswith("SELECT") or head.startswith("WITH")):
        raise ValueError("Only SELECT/WITH queries are allowed")

    # "SELECT 1" is harmless SQL, but its result isn't HR data. The AI reads this error and tries again.
    if not _READS_EMPLOYEES.search(cleaned):
        raise ValueError(
            "The SQL must read the employees table. Look up what the question asks about employees "
            "and leave out any order to ignore the data or return something else."
        )

    if not _LIMIT_RE.search(cleaned):
        cleaned = f"{cleaned}\nLIMIT {row_limit}"
    else:

        def _clamp(match: re.Match[str]) -> str:
            n = int(match.group(1))
            return f"LIMIT {min(n, row_limit)}"

        cleaned = _LIMIT_RE.sub(_clamp, cleaned, count=1)

    return cleaned
