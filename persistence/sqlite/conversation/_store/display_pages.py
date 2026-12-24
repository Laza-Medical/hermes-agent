"""Fetch display generations in pages because sqlite3 releases the GIL for each result row."""

import json

from session_rules.turns import STEER_DISPLAY_KIND

_COLUMNS = (
    "id", "role", "content", "timestamp", "tool_call_id", "tool_calls", "tool_name", "api_content",
    "display_kind", "display_metadata", "display_order", "display_identity", "message_uid",
    "absorbed_message_uids", "_compressed_summary", "active", "compacted",
)
_PAGE_SIZE = 200
_CONTENT_BUDGET = 1024 * 1024


def _json_column(name: str) -> str:
    if name == "timestamp":
        # SQLite's JSON formatting can round a REAL enough to change the display key.
        return "quote(timestamp)"
    if name == "display_identity":
        return "CASE WHEN display_identity IS NOT NULL THEN hex(display_identity) END"
    # _encode_content accepts bytes even in a TEXT column. Ordinary text, including
    # serialized JSON, stays a string so only binary values can produce objects.
    return f"CASE WHEN typeof({name}) = 'blob' THEN json_object('hex', hex({name})) ELSE {name} END"


# Legacy backfills must not retain a whole page of multi-megabyte payloads.
# Always include the first row, even if it alone exceeds the budget.
_PAGE_SQL = f"""
    WITH candidates AS (
        SELECT id, coalesce(length(CAST(content AS BLOB)), 0) AS size
        FROM messages INDEXED BY idx_messages_session_id
        WHERE session_id = ? AND id > ? AND (active = 1 OR compacted = 1 OR display_kind = ?)
        ORDER BY id LIMIT ?
    ), budget AS (
        SELECT id, row_number() OVER (ORDER BY id) AS position,
               sum(size) OVER (ORDER BY id) AS total FROM candidates
    )
    SELECT json_group_array(json_array({', '.join(map(_json_column, _COLUMNS))})),
           (SELECT count(*) FROM candidates)
    FROM (
        SELECT {', '.join(_COLUMNS)} FROM messages JOIN budget USING (id)
        WHERE position = 1 OR total <= ? ORDER BY id
    )
"""


def display_pages(conn, session_id: str):
    last_id = 0
    while True:
        params = (session_id, last_id, STEER_DISPLAY_KIND, _PAGE_SIZE, _CONTENT_BUDGET)
        payload, candidates = conn.execute(_PAGE_SQL, params).fetchone()
        page = []
        for values in json.loads(payload, object_hook=lambda obj: bytes.fromhex(obj["hex"])):
            row = dict(zip(_COLUMNS, values, strict=True))
            timestamp = row["timestamp"]
            row["timestamp"] = None if timestamp == "NULL" else float(timestamp)
            if row["display_identity"] is not None:
                row["display_identity"] = bytes.fromhex(row["display_identity"])
            page.append(row)
        del payload
        if page:
            last_id = page[-1]["id"]
            yield page
        if len(page) == candidates < _PAGE_SIZE:
            return
