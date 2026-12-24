"""Discovery and transcript writes share the interpreter's switch interval."""

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from hermes_cli.mcp_startup import _discovery_gil_budget
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _execute_transcript_write


@pytest.fixture
def previous():
    original = sys.getswitchinterval()
    try:
        sys.setswitchinterval(0.012)
        yield sys.getswitchinterval()
    finally:
        sys.setswitchinterval(original)


def test_nested_discovery_restores_only_on_outer_exit(previous):
    with _discovery_gil_budget():
        with _discovery_gil_budget():
            assert sys.getswitchinterval() == 0.0005
        assert sys.getswitchinterval() == 0.0005
    assert sys.getswitchinterval() == previous


@pytest.mark.parametrize('first_entry', ['write', 'discovery'])
@pytest.mark.parametrize('first_exit', ['write', 'discovery'])
def test_overlapping_write_and_discovery(tmp_path, previous, first_entry, first_exit):
    entered = {name: Event() for name in ('write', 'discovery')}
    leave = {name: Event() for name in entered}

    def hold(name):
        entered[name].set()
        assert leave[name].wait(10)

    def discover():
        with _discovery_gil_budget():
            hold('discovery')

    with StoreHolder(tmp_path / 'state.db') as db, ThreadPoolExecutor(max_workers=2) as pool:
        def write():
            _execute_transcript_write(db, lambda conn: hold('write'), [])

        jobs = {'write': write, 'discovery': discover}
        futures = {}
        try:
            for name in (first_entry, 'write' if first_entry == 'discovery' else 'discovery'):
                futures[name] = pool.submit(jobs[name])
                assert entered[name].wait(5)
                assert sys.getswitchinterval() == 0.0005
            leave[first_exit].set()
            futures[first_exit].result(timeout=5)
            assert sys.getswitchinterval() == 0.0005
        finally:
            for event in leave.values():
                event.set()
        for future in futures.values():
            future.result(timeout=5)
        assert sys.getswitchinterval() == previous


def test_discovery_runs_with_the_short_interval(previous, monkeypatch):
    from hermes_cli import mcp_startup
    from tools.mcp import manager
    observed = []
    monkeypatch.setattr(mcp_startup, '_mcp_server_filter', None)
    monkeypatch.setattr(manager, 'discover_mcp_tools', lambda: observed.append(sys.getswitchinterval()))
    mcp_startup._discover_mcp_tools_without_interactive_oauth()
    assert observed == [0.0005] and sys.getswitchinterval() == previous
