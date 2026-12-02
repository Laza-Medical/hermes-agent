"""The hand-resolved eager-fallback condition in ``route_classified_error`` (merge 3e037df949)
keeps upstream's hook opt-out term next to the carried overload budget: a classifier hook that
returned ``should_fallback=False`` must stop the eager switch at the budget too.

Reuses the harness of ``test_overloaded_retry_budget.py``.
"""
import dataclasses

from agent.error_classifier import classify_api_error
from tests.agent import test_overloaded_retry_budget as base


def _route_with_context(agent, err, *, retry_count, max_retries, extra):
    classified = classify_api_error(err, provider="openai")
    ctx = {**(getattr(classified, "error_context", None) or {}), **extra}
    if dataclasses.is_dataclass(classified) and not isinstance(classified, type):
        try:
            classified = dataclasses.replace(classified, error_context=ctx)
        except TypeError:
            classified.error_context = ctx
    else:
        classified.error_context = ctx
    real = base.classify_api_error
    base.classify_api_error = lambda *a, **k: classified
    try:
        return base._route(agent, err, retry_count=retry_count, max_retries=max_retries)
    finally:
        base.classify_api_error = real


def test_overload_at_the_budget_respects_a_hook_opt_out():
    agent = base._Agent()
    _route_with_context(agent, base._overload(), retry_count=3, max_retries=3,
                        extra={"hook_declines_fallback": True})
    assert agent.activated == [], "a hook opt-out (should_fallback=False) must stop the eager switch"


def test_timeout_after_one_retry_respects_a_hook_opt_out():
    agent = base._Agent()
    _route_with_context(agent, base._timeout(), retry_count=2, max_retries=3,
                        extra={"hook_declines_fallback": True})
    assert agent.activated == []


def test_overload_at_the_budget_respects_a_usage_window():
    agent = base._Agent()
    _route_with_context(agent, base._overload(), retry_count=3, max_retries=3,
                        extra={"usage_window": "weekly"})
    assert agent.activated == []


def test_control_overload_at_the_budget_still_switches():
    agent = base._Agent()
    _route_with_context(agent, base._overload(), retry_count=3, max_retries=3, extra={})
    assert agent.activated, "control: with no opt-out the overload switches at the budget"
