"""Natural-language questions -> safe, read-only SQL over DuckDB.

Three layers of protection:
1. Validation with sqlglot: exactly one statement, must be a SELECT (CTEs/UNIONs allowed),
   no DDL/DML/PRAGMA/ATTACH/COPY/SET, no file-reading table functions, only the `crimes` table.
2. A row LIMIT is always enforced.
3. The DuckDB file is opened with read_only=True and external access disabled,
   so even a query that slipped past (1) cannot write or read files.

If the LLM is unavailable, fails, or returns SQL that fails validation, a rule-based
fallback maps common question patterns to hand-written SQL templates.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp

from . import config

ALLOWED_TABLES = {"crimes"}

SCHEMA_DOC = """Table crimes (one row per reported crime in Chicago, from de_practice.chicago_crime_clean):
  unique_key VARCHAR, date TIMESTAMP, year INT, month INT (1-12), hour INT (0-23),
  day_of_week INT (0=Monday..6=Sunday), is_weekend INT (0/1), is_night INT (1 if 20:00-04:59),
  primary_type VARCHAR (upper case, e.g. 'THEFT','BATTERY','ASSAULT','NARCOTICS','ROBBERY'),
  description VARCHAR, location_description VARCHAR (upper case, e.g. 'STREET','RESIDENCE'),
  arrest BOOLEAN, domestic BOOLEAN, district INT, community_area INT (1-77; -1 = unknown),
  latitude DOUBLE, longitude DOUBLE"""

FORBIDDEN_NODES = tuple(n for n in [
    getattr(exp, name, None) for name in
    ["Insert", "Update", "Delete", "Drop", "Create", "Alter", "Command", "Copy", "Pragma",
     "Attach", "Detach", "Set", "Use", "Merge", "TruncateTable", "Transaction", "Commit",
     "Rollback", "Grant", "Install", "Load", "Describe", "Export"]
] if n is not None)
FILE_FUNCTIONS = re.compile(r"\b(read_\w+|\w+_scan|glob|read_blob|read_text|httpfs|sniff_csv)\s*\(", re.I)


class UnsafeSQL(ValueError):
    pass


def validate(sql: str, max_rows: int = config.SQL_MAX_ROWS) -> str:
    """Return a safe version of `sql` (with LIMIT) or raise UnsafeSQL."""
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise UnsafeSQL("Empty query")
    if FILE_FUNCTIONS.search(sql):
        raise UnsafeSQL("File-reading functions are not allowed")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQL(f"Could not parse SQL: {e}") from e
    if len(statements) != 1:
        raise UnsafeSQL("Only a single statement is allowed")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)):
        raise UnsafeSQL(f"Only SELECT queries are allowed (got {type(tree).__name__})")
    if FORBIDDEN_NODES and any(True for _ in tree.find_all(*FORBIDDEN_NODES)):
        raise UnsafeSQL("Query contains a forbidden operation")

    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if not name:
            raise UnsafeSQL("Table functions are not allowed")
        if t.args.get("db") or t.args.get("catalog"):
            raise UnsafeSQL("Schema-qualified tables are not allowed")
        if name not in ALLOWED_TABLES | cte_names:
            raise UnsafeSQL(f"Unknown table '{t.name}'. Only 'crimes' can be queried")

    limit = tree.args.get("limit")
    current = None
    if limit is not None:
        try:
            current = int(limit.expression.name)
        except (AttributeError, ValueError, TypeError):
            current = None
    if current is None or current > max_rows:
        tree = tree.limit(max_rows) if isinstance(tree, exp.Select) else \
            exp.select("*").from_(tree.subquery("q")).limit(max_rows)
    return tree.sql(dialect="duckdb")


def connect_read_only(path=config.DUCKDB_PATH) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path), read_only=True, config={"enable_external_access": False})


def run(sql: str, con: duckdb.DuckDBPyConnection | None = None) -> tuple[str, pd.DataFrame]:
    safe = validate(sql)
    own = con is None
    con = con or connect_read_only()
    try:
        return safe, con.execute(safe).df()
    finally:
        if own:
            con.close()


# ------------------------------------------------------------------ rule-based fallback
_TYPES = ["THEFT", "BATTERY", "CRIMINAL DAMAGE", "ASSAULT", "DECEPTIVE PRACTICE", "MOTOR VEHICLE THEFT",
          "OTHER OFFENSE", "ROBBERY", "BURGLARY", "NARCOTICS", "WEAPONS VIOLATION", "CRIMINAL TRESPASS",
          "HOMICIDE", "PUBLIC PEACE VIOLATION", "CRIMINAL SEXUAL ASSAULT", "SEX OFFENSE",
          "OFFENSE INVOLVING CHILDREN", "KIDNAPPING", "STALKING", "ARSON", "INTERFERENCE WITH PUBLIC OFFICER"]


def _type_filter(q: str) -> str:
    for t in sorted(_TYPES, key=len, reverse=True):
        if t.lower() in q:
            return f"primary_type = '{t}'"
    return ""


def _year_filter(q: str) -> str:
    yrs = re.findall(r"\b(20[12]\d)\b", q)
    return f"year = {yrs[0]}" if yrs else ""


def rule_based_sql(question: str) -> str | None:
    q = question.lower()
    where = " AND ".join(w for w in [_type_filter(q), _year_filter(q)] if w)
    W = f"WHERE {where}" if where else ""
    dim = next((d for k, d in [("community area", "community_area"), ("area", "community_area"),
                               ("district", "district"), ("location", "location_description"),
                               ("hour", "hour"), ("weekday", "day_of_week"), ("day of week", "day_of_week"),
                               ("month", "month"), ("year", "year"), ("type", "primary_type"),
                               ("crime", "primary_type")] if k in q), None)
    if "arrest rate" in q or ("arrest" in q and any(w in q for w in ["rate", "percent", "%", "likely"])):
        dim = dim or "primary_type"
        return (f"SELECT {dim}, COUNT(*) AS crimes, ROUND(AVG(CAST(arrest AS INT)) * 100, 2) AS arrest_rate_pct "
                f"FROM crimes {W} GROUP BY {dim} HAVING COUNT(*) >= {config.MIN_GROUP_SIZE} "
                f"ORDER BY arrest_rate_pct DESC")
    if any(w in q for w in ["trend", "over time", "per year", "by year", "each year", "monthly", "per month"]):
        grain = "month" if "month" in q else "year"
        sel = "year, month" if grain == "month" else "year"
        return f"SELECT {sel}, COUNT(*) AS crimes FROM crimes {W} GROUP BY {sel} ORDER BY {sel}"
    if any(w in q for w in ["night", "day vs", "daytime"]):
        return (f"SELECT CASE WHEN is_night = 1 THEN 'night' ELSE 'day' END AS period, COUNT(*) AS crimes, "
                f"ROUND(AVG(CAST(arrest AS INT)) * 100, 2) AS arrest_rate_pct FROM crimes {W} GROUP BY 1")
    if any(w in q for w in ["most", "top", "common", "highest", "how many", "count", "number of", "which"]):
        dim = dim or "primary_type"
        return f"SELECT {dim}, COUNT(*) AS crimes FROM crimes {W} GROUP BY {dim} ORDER BY crimes DESC LIMIT 15"
    return None


# ------------------------------------------------------------------ NL -> SQL
SQL_SYSTEM = ("You translate questions into a single DuckDB SELECT query. "
              "Use only the table and columns in the schema. Never modify data. "
              "Return only the SQL, no explanation, no markdown fences.")


@dataclass
class SQLAnswer:
    sql: str
    result: pd.DataFrame
    source: str            # "llm" or "rule-based"
    note: str = ""


def _strip_fences(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip()


def answer(question: str, llm=None, con=None) -> SQLAnswer:
    note = ""
    if llm is not None and llm.available():
        prompt = (f"{SCHEMA_DOC}\n\nRules: arrest and domestic are BOOLEAN (use CAST(arrest AS INT) to average). "
                  f"Show rates as percentages rounded to 2 decimals. Add ORDER BY and LIMIT 50 when listing groups.\n\n"
                  f"Question: {question}\nSQL:")
        try:
            sql = _strip_fences(llm.generate(prompt, system=SQL_SYSTEM, temperature=0.0, max_tokens=400))
            safe, df = run(sql, con)
            return SQLAnswer(safe, df, "llm")
        except UnsafeSQL as e:
            note = f"LLM query rejected by the safety check ({e}); used rule-based fallback."
        except Exception as e:  # LLM error or SQL runtime error
            note = f"LLM path failed ({type(e).__name__}); used rule-based fallback."
    else:
        note = "No API key set; used rule-based fallback."

    sql = rule_based_sql(question)
    if sql is None:
        raise ValueError("Couldn't map this question to a query. Try e.g. 'arrest rate by district in 2024' "
                         "or 'most common crime types at night'.")
    safe, df = run(sql, con)
    return SQLAnswer(safe, df, "rule-based", note)
