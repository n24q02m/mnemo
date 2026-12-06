"""Tests for W13 residuals: deterministic eval DB clock and fail-closed multi-user guard."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest

from evals._common import create_template_db, make_eval_clock, open_cloned_db
from evals.run_mn1 import run_eval as run_mn1_eval
from mnemo import server as srv
from mnemo.db import MemoryDB


def test_memory_db_clock_produces_deterministic_timestamps_and_scores(tmp_path) -> None:
    tick = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)

    def _clock() -> datetime:
        nonlocal tick
        tick = tick + timedelta(seconds=10)
        return tick

    db_a = MemoryDB(tmp_path / "a.db", embedding_dims=0, clock=_clock)
    id_a1 = db_a.add("alpha project note", tags=["alpha"], subject="alice")
    id_a2 = db_a.add("alpha follow up", tags=["alpha"], subject="alice")
    row_a1 = db_a.get(id_a1, subject="alice")
    row_a2 = db_a.get(id_a2, subject="alice")
    assert row_a1 is not None
    assert row_a2 is not None
    assert row_a1["created_at"] == "2026-01-01T00:00:10+00:00"
    assert row_a2["created_at"] == "2026-01-01T00:00:20+00:00"
    scored_a = db_a._compute_hybrid_scores(
        {
            id_a1: {
                "id": id_a1,
                "fts_score": 1.0,
                "updated_at": row_a1["updated_at"],
                "access_count": 0,
            },
            id_a2: {
                "id": id_a2,
                "fts_score": 1.0,
                "updated_at": row_a2["updated_at"],
                "access_count": 0,
            },
        }
    )
    db_a.close()

    tick = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    db_b = MemoryDB(tmp_path / "b.db", embedding_dims=0, clock=_clock)
    id_b1 = db_b.add("alpha project note", tags=["alpha"], subject="alice")
    id_b2 = db_b.add("alpha follow up", tags=["alpha"], subject="alice")
    row_b1 = db_b.get(id_b1, subject="alice")
    row_b2 = db_b.get(id_b2, subject="alice")
    assert row_b1 is not None and row_b2 is not None
    scored_b = db_b._compute_hybrid_scores(
        {
            id_b1: {
                "id": id_b1,
                "fts_score": 1.0,
                "updated_at": row_b1["updated_at"],
                "access_count": 0,
            },
            id_b2: {
                "id": id_b2,
                "fts_score": 1.0,
                "updated_at": row_b2["updated_at"],
                "access_count": 0,
            },
        }
    )
    db_b.close()

    assert [r["score"] for r in scored_a] == [r["score"] for r in scored_b]


def test_eval_common_and_mn1_produce_byte_identical_results(tmp_path) -> None:
    tpl = create_template_db(tmp_path / "tpl.db")
    db1 = open_cloned_db(tpl, tmp_path / "c1.db")
    db2 = open_cloned_db(tpl, tmp_path / "c2.db")
    try:
        mid1 = db1.add("deterministic clone check", subject="s1")
        mid2 = db2.add("deterministic clone check", subject="s1")
        r1 = db1.get(mid1, subject="s1")
        r2 = db2.get(mid2, subject="s1")
        assert r1 is not None and r2 is not None
        assert r1["created_at"] == r2["created_at"]
    finally:
        db1.close()
        db2.close()

    c = make_eval_clock()
    assert c().isoformat() == "2026-01-01T00:00:00+00:00"
    assert c().isoformat() == "2026-01-01T00:00:01+00:00"

    rep1 = run_mn1_eval(tmp_path / "run1")
    rep2 = run_mn1_eval(tmp_path / "run2")
    assert rep1["passed"] == rep2["passed"]
    assert rep1["total_cases"] == rep2["total_cases"]
    assert json.dumps(rep1["categories"], sort_keys=True) == json.dumps(
        rep2["categories"], sort_keys=True
    )


@pytest.mark.asyncio
async def test_config_set_fails_closed_when_served_auth_mode_is_multi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved = srv._served_auth_mode
    try:
        mock_settings = MagicMock()
        mock_settings.server.auth = "multi"
        monkeypatch.setattr(srv, "build_authenticator", lambda _s: MagicMock())
        srv.build_http_app(mock_settings)
        assert srv._served_auth_mode == "multi"
        assert srv._multi_user_caller() is True

        res = await srv._handle_config_set("log_level", "DEBUG")
        assert "error" in res
        assert "operator-only" in res["error"]
    finally:
        srv._served_auth_mode = saved
