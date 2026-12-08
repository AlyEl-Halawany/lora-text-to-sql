"""Prompt template and execution-based scoring for text to SQL.

The metric is execution accuracy: run the predicted query and the gold query
against the same in-memory SQLite database built from the schema in the
example, then compare the result sets.
"""
import re
import sqlite3

PROMPT = (
    "### Task\n"
    "Write one SQL query that answers the question using the schema. "
    "Output only the SQL, no explanation.\n\n"
    "### Schema\n{context}\n\n"
    "### Question\n{question}\n\n"
    "### SQL\n"
)


def build_prompt(question, context):
    return PROMPT.format(context=context.strip(), question=question.strip())


def extract_sql(text):
    """Return the first SQL statement in a generation, without prose or fences."""
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = t.split("```")[0]
    t = re.split(r"\n\s*\n", t)[0]
    m = re.search(r"(?is)\b(select|with)\b.*", t)
    if not m:
        return ""
    stmt = m.group(0).strip()
    stmt = stmt.split(";")[0].strip()
    if not stmt:
        return ""
    return stmt + ";"


def run_sql(context, sql):
    """Execute sql against a fresh database built from context.

    Returns (rows, None) on success and (None, error) on failure.
    """
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(context)
        rows = con.execute(sql).fetchall()
        return rows, None
    except Exception as exc:
        return None, str(exc)
    finally:
        con.close()


def _norm_row(row):
    out = []
    for v in row:
        if isinstance(v, float):
            out.append(round(v, 6))
        elif isinstance(v, bytes):
            out.append(v.decode("utf-8", "replace"))
        else:
            out.append(v)
    return tuple(out)


def execution_match(context, pred_sql, gold_sql):
    """Score one prediction. Returns (matched, reason).

    reason is "ok" when the prediction ran, otherwise "empty" or
    "invalid_sql" so the invalid query rate can be reported separately.
    Rows compare as a multiset. When the gold query has ORDER BY the order is
    part of the answer, so rows compare as a sequence.
    """
    if not pred_sql:
        return False, "empty"
    gold_rows, gold_err = run_sql(context, gold_sql)
    if gold_err is not None:
        return False, "gold_error"
    pred_rows, pred_err = run_sql(context, pred_sql)
    if pred_err is not None:
        return False, "invalid_sql"
    g = [_norm_row(r) for r in gold_rows]
    p = [_norm_row(r) for r in pred_rows]
    if "order by" in gold_sql.lower():
        return (g == p), "ok"
    return (sorted(map(repr, g)) == sorted(map(repr, p))), "ok"


def normalize_sql(sql):
    """Loose text form used for the exact match secondary metric."""
    s = sql.lower()
    s = re.sub(r"[`\"']", "", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*([(),;=<>])\s*", r"\1", s)
    return s.strip().rstrip(";")
