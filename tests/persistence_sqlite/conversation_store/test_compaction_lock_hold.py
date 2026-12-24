"""Keep display reconciliation bounded in SQLite results without changing the rows."""

import sqlite3
import sys
from contextlib import closing

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import messages
from persistence.sqlite.conversation._store.sessions import create_session
from session_rules.turns import STEER_DISPLAY_KIND


@pytest.fixture
def conn():
    # Allow NULL timestamps as in older transcripts.
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY, session_id TEXT DEFAULT 'chat', role TEXT DEFAULT 'assistant',
                content TEXT, timestamp REAL, tool_call_id TEXT, tool_calls TEXT, tool_name TEXT,
                api_content TEXT, display_kind TEXT, display_metadata TEXT, display_order INTEGER,
                display_identity BLOB, message_uid TEXT, absorbed_message_uids TEXT,
                _compressed_summary INTEGER DEFAULT 0, active INTEGER DEFAULT 1, compacted INTEGER DEFAULT 0
            );
            CREATE INDEX idx_messages_session_id ON messages(session_id, id);
        """)
        yield db


@pytest.mark.parametrize('count, results', [(0, 1), (400, 3), (421, 3)])
def test_reconcile_fetches_one_result_per_page(conn, count, results, tmp_path):
    conn.executemany('INSERT INTO messages(content) VALUES (?)', ((str(i),) for i in range(count)))

    class CountingConnection:
        fetched = 0
        executemany = conn.executemany

        def execute(self, *args):
            cursor = conn.execute(*args)

            def counted(cur, row):
                self.fetched += 1
                return sqlite3.Row(cur, row)

            cursor.row_factory = counted
            return cursor

    wrapped = CountingConnection()
    with StoreHolder(tmp_path / 'state.db') as holder:
        messages._reconcile_display_orders(holder, wrapped, 'chat')
    assert wrapped.fetched == results
    assert conn.execute('SELECT count(display_identity) FROM messages').fetchone()[0] == count


def test_pages_preserve_sqlite_values_and_types(conn):
    conn.executemany('INSERT INTO messages(content) VALUES (?)', ((str(i),) for i in range(401)))
    conn.execute("INSERT INTO messages(session_id) VALUES ('other')")
    conn.execute('INSERT INTO messages(active) VALUES (0)')
    conn.execute('INSERT INTO messages(active, display_kind, api_content) VALUES (0, ?, ?)',
                 (STEER_DISPLAY_KIND, 'steer text'))
    conn.execute('''INSERT INTO messages(content, timestamp, tool_call_id, tool_calls, tool_name,
                 display_metadata, display_order, display_identity, message_uid, absorbed_message_uids,
                 _compressed_summary, active, compacted) VALUES (?, ?, '', ?, NULL, '{}', 7, ?, 'uid', '[]', 1, 0, 1)''',
                 ('a\x00"\\😀', 1727000000.1234567, '[{"id":"x"}]', b'\x00\xff'))
    conn.execute('INSERT INTO messages(content, display_identity) VALUES (?, ?)', (b'\xff', b''))
    expected = [dict(row) for row in conn.execute('''
        SELECT id, role, content, timestamp, tool_call_id, tool_calls, tool_name, api_content,
               display_kind, display_metadata, display_order, display_identity, message_uid,
               absorbed_message_uids, _compressed_summary, active, compacted
        FROM messages WHERE session_id = 'chat' AND id > 0
        AND (active = 1 OR compacted = 1 OR display_kind = ?) ORDER BY id
    ''', (STEER_DISPLAY_KIND,))]
    pages = list(messages.display_pages(conn, 'chat'))
    assert [len(page) for page in pages] == [200, 200, 4]
    for actual, plain in zip((r for page in pages for r in page), expected, strict=True):
        assert actual == plain
        assert all(type(actual[k]) is type(v) for k, v in plain.items())


def test_compaction_heals_generations_on_opposite_pages(tmp_path):
    with StoreHolder(tmp_path / 'state.db') as db:
        create_session(db, 'chat', source='desktop')
        messages.append_message(db, 'chat', 'assistant', 'reply', timestamp=1727000000.1234567)

        def split(conn):
            conn.execute('UPDATE messages SET active = 0, compacted = 1')
            # Missing identities would trigger read-side backfill before the compaction.
            conn.executemany('''INSERT INTO messages(session_id, role, content, timestamp, display_identity)
                                VALUES ('chat', 'user', ?, ?, randomblob(32))''',
                             ((str(i), i) for i in range(199)))
            # The copy keeps the uid: a row without one is its own occurrence and is never folded.
            conn.execute('''INSERT INTO messages(session_id, role, content, timestamp, message_uid, display_order,
                                                 display_identity)
                            SELECT session_id, role, content, timestamp, message_uid, 201, zeroblob(32)
                            FROM messages WHERE id = 1''')

        db._execute_write(split)

        def replies():
            return [m for m in messages.get_messages(db, 'chat', include_compacted=True) if m['content'] == 'reply']

        with db._read_ctx() as reader:
            assert [r[0] for r in reader.execute(
                "SELECT display_order FROM messages WHERE content = 'reply' ORDER BY id")] == [1, 201]
        messages.archive_and_compact(db, 'chat', [{'role': 'user', 'content': '[summary]'}], tail_count=0)
        assert len(replies()) == 1
        with db._read_ctx() as reader:
            rows = reader.execute("SELECT display_order, display_identity FROM messages WHERE content = 'reply'").fetchall()
            assert len(rows) == 2 and rows[0] == rows[1]
            assert rows[0][0] == 1 and rows[0][1] is not None


@pytest.mark.parametrize('fail', [False, True])
def test_interval_covers_only_the_locked_attempt(tmp_path, monkeypatch, fail):
    previous = sys.getswitchinterval()
    observed = []
    with StoreHolder(tmp_path / 'state.db') as db:
        execute = db._execute_write

        def before_lock(fn):
            observed.append(sys.getswitchinterval())
            return execute(fn)

        def write(conn):
            assert conn.in_transaction
            observed.append(sys.getswitchinterval())
            if fail:
                raise ValueError('abort write')

        monkeypatch.setattr(db, '_execute_write', before_lock)
        try:
            if fail:
                with pytest.raises(ValueError, match='abort write'):
                    messages._execute_transcript_write(db, write, [])
            else:
                messages._execute_transcript_write(db, write, [])
            assert observed == [previous, 0.0005]
            assert sys.getswitchinterval() == previous
        finally:
            sys.setswitchinterval(previous)


def test_interval_covers_reconciles_outside_a_transcript_write(tmp_path, monkeypatch):
    """A worker receipt and the display backfill open their own write transaction."""
    pages, observed = messages.display_pages, []

    def recorded(*args):
        observed.append(sys.getswitchinterval())
        return pages(*args)

    monkeypatch.setattr(messages, 'display_pages', recorded)
    with StoreHolder(tmp_path / 'state.db') as db:
        create_session(db, 'chat', source='desktop')
        row_id = messages.append_message(db, 'chat', 'user', 'typed')
        messages.set_user_message_content(db, 'chat', row_id, 'expanded')
        messages.get_messages(db, 'chat', include_compacted=True)
        db._execute_write(lambda conn: messages._archive_and_compact_on_conn(
            db, conn, 'chat', [{'role': 'user', 'content': '[summary]'}]))
    assert observed == [0.0005, 0.0005]


@pytest.mark.parametrize('column', ['content', 'tool_calls', 'api_content', 'display_metadata'])
def test_budget_cut_resumes_after_last_emitted_id(conn, column):
    conn.executemany(f'INSERT INTO messages({column}) VALUES (?)',
                     [('a' * 600_000,), ('b' * 600_000,), ('c' * 1_100_000,), ('tail',)])
    assert [[r['id'] for r in page] for page in messages.display_pages(conn, 'chat')] == [[1], [2], [3], [4]]
