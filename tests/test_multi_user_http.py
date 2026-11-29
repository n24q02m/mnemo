"""mnemo over Streamable HTTP with ``auth = "multi"``: one store per user.

A tool runs either inside the HTTP request that calls it (a plain call) or,
for the tools that accept MCP background tasks, on the tasks worker, outside
the request that submitted it. Both paths must open the caller's own
``subs/<namespace>/memories.db`` and never the shared default store. These
tests serve the app :func:`mnemo.server.build_http_app` builds on a loopback
port and call tools as two users, plain and through
``fastmcp_tasks.client.call_tool_task``, the way a remote client does. Stores
are read back with read-only SQLite, not through mnemo, so no check depends on
the identity lookup under test.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, closing, contextmanager
from pathlib import Path
from typing import Any

import httpx2
import pytest
import uvicorn
from fastmcp import Client
from fastmcp_tasks.client import call_tool_task
from hull_core.auth.tokens import hash_token
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import TextContent, TextResourceContents

from mnemo.config import settings
from mnemo.db import MemoryDB
from mnemo.runtime import (
    DEFAULT_EMBEDDING_DIMS,
    db_path_for_namespace,
    hull_settings,
    mnemo_config_dir,
)
from mnemo.server import _sub_db_cache, build_http_app, config, memory_stats

# Each test boots a uvicorn server and the tasks worker and makes several
# round trips; the 30 s default leaves too little room on a slow runner.
pytestmark = pytest.mark.timeout(120)

ALICE_TOKEN = "alice-placeholder-token"
BOB_TOKEN = "bob-placeholder-token"
SHARED_TOKEN = "shared-placeholder-token"

HOST_NOTE = "Host note kept in the shared default store."
ALICE_NOTE = "Alice note: the project codename is heron."
BOB_NOTE = "Bob note: the release train leaves on Thursday."
ALICE_TASK_NOTE = "Alice note imported through a background task."
BOB_TASK_NOTE = "Bob note imported through a background task."


def _contents(db: Path) -> set[str]:
    """Memory contents in ``db``, read with read-only SQLite."""
    if not db.is_file():
        return set()
    uri = f"file:{db.as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        return {row[0] for row in conn.execute("SELECT content FROM memories")}


def _user_store(root: Path, namespace: str) -> Path:
    return root / "subs" / namespace / "memories.db"


@contextmanager
def _serve(app: Any) -> Generator[str]:
    """Serve ``app`` with uvicorn (lifespan on) on a free port; yield the URL."""
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=0, log_level="warning", lifespan="on"
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 60
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        server.should_exit = True
        thread.join(timeout=30)


@contextmanager
def _mnemo_http(
    monkeypatch: pytest.MonkeyPatch, server_toml: str
) -> Generator[tuple[str, Path]]:
    """Serve mnemo over HTTP with ``[server]`` settings ``server_toml``.

    Yields the MCP URL and the data root. The root store already holds
    :data:`HOST_NOTE`, written the way a host-side tool writes it, so a caller
    that can see that note is reading the shared default store.
    """
    # The lifespan loads no local model and no provider cell has a key, so
    # nothing is downloaded or called: search is FTS-only.
    monkeypatch.setattr(settings, "disable_local_embed", True)
    monkeypatch.setattr(settings, "disable_local_rerank", True)
    # The data root exists before mnemo resolves it, so the one-time copy of
    # a legacy ~/.mnemo never runs.
    (Path.home() / ".n24q02m" / "mnemo").mkdir(parents=True, exist_ok=True)
    root = mnemo_config_dir()
    assert root.is_relative_to(Path.home()), root
    (root / "config.toml").write_text(
        f'[server]\nhost = "127.0.0.1"\n{server_toml}', encoding="utf-8"
    )
    host_db = MemoryDB(
        db_path_for_namespace("default"),
        embedding_dims=DEFAULT_EMBEDDING_DIMS,
        embedding_model=settings.resolve_local_embedding_model(),
    )
    host_db.add(HOST_NOTE)
    host_db.close()
    try:
        with _serve(build_http_app(hull_settings())) as url:
            yield url, root
    finally:
        for db in _sub_db_cache.values():
            db.close()
        _sub_db_cache.clear()


@pytest.fixture
def multi_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[str, Path]]:
    """A running ``auth = "multi"`` server with users alice and bob."""
    users = tmp_path / "users.toml"
    users.write_text(
        f'[users.alice]\ntoken_hash = "{hash_token(ALICE_TOKEN)}"\n'
        'namespace = "alice"\n\n'
        f'[users.bob]\ntoken_hash = "{hash_token(BOB_TOKEN)}"\n'
        'namespace = "bob"\n',
        encoding="utf-8",
    )
    server_toml = f'auth = "multi"\nusers_file = "{users.as_posix()}"\n'
    with _mnemo_http(monkeypatch, server_toml) as served:
        yield served


@asynccontextmanager
async def _session(url: str, token: str) -> AsyncGenerator[ClientSession]:
    """A bare MCP session: it never asks for a background task.

    A FastMCP client with the tasks extension loaded runs task-optional tools
    as tasks even from ``call_tool``, so it cannot serve as the plain control.
    """
    async with (
        httpx2.AsyncClient(
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx2.Timeout(60.0),
        ) as http,
        streamable_http_client(url, http_client=http) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        yield session


def _payload(result: Any) -> dict[str, Any]:
    assert not result.is_error, result
    text = "\n".join(b.text for b in result.content if isinstance(b, TextContent))
    return json.loads(text)


async def _plain(url: str, token: str, tool: str, args: dict[str, Any]) -> dict:
    """Call ``tool`` inside the HTTP request."""
    async with _session(url, token) as session:
        return _payload(await session.call_tool(tool, args))


async def _task(url: str, token: str, tool: str, args: dict[str, Any]) -> dict:
    """Run ``tool`` as a background task (``call_tool_task`` refuses a sync run)."""
    async with Client(url, auth=token, timeout=60) as client:
        handle = await call_tool_task(client, tool, args, raise_on_error=False)
        return _payload(await handle.result())


async def test_writes_land_in_the_callers_store_on_both_paths(
    multi_server: tuple[str, Path],
) -> None:
    url, root = multi_server

    await asyncio.gather(
        _plain(url, ALICE_TOKEN, "add_memory", {"content": ALICE_NOTE}),
        _plain(url, BOB_TOKEN, "add_memory", {"content": BOB_NOTE}),
    )
    alice, bob = await asyncio.gather(
        _task(
            url,
            ALICE_TOKEN,
            "import_memories",
            {"data": [{"content": ALICE_TASK_NOTE}], "mode": "merge"},
        ),
        _task(
            url,
            BOB_TOKEN,
            "import_memories",
            {"data": [{"content": BOB_TASK_NOTE}], "mode": "merge"},
        ),
    )

    assert alice["imported"] == 1 and bob["imported"] == 1, (alice, bob)
    assert _contents(_user_store(root, "alice")) == {ALICE_NOTE, ALICE_TASK_NOTE}
    assert _contents(_user_store(root, "bob")) == {BOB_NOTE, BOB_TASK_NOTE}
    assert _contents(root / "memories.db") == {HOST_NOTE}


@pytest.mark.parametrize("as_task", [False, True], ids=["plain", "task"])
async def test_reads_see_only_the_callers_store(
    multi_server: tuple[str, Path], as_task: bool
) -> None:
    url, _ = multi_server
    await _plain(url, ALICE_TOKEN, "add_memory", {"content": ALICE_NOTE})
    await _plain(url, BOB_TOKEN, "add_memory", {"content": BOB_NOTE})
    call = _task if as_task else _plain

    for token, own, other in (
        (ALICE_TOKEN, ALICE_NOTE, BOB_NOTE),
        (BOB_TOKEN, BOB_NOTE, ALICE_NOTE),
    ):
        exported = await call(url, token, "export_memories", {})
        assert exported["count"] == 1, exported
        assert own in exported["data"]
        assert other not in exported["data"]
        assert HOST_NOTE not in exported["data"]

        status = await call(url, token, "config", {"action": "status"})
        assert status["database"]["total_memories"] == 1, status


def _strings(value: Any) -> Generator[str]:
    """Every string anywhere in a decoded JSON payload."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


async def test_multi_user_stats_leave_out_the_store_path(
    multi_server: tuple[str, Path],
) -> None:
    url, _ = multi_server
    await _plain(url, ALICE_TOKEN, "add_memory", {"content": ALICE_NOTE})
    async with _session(url, ALICE_TOKEN) as session:
        stats = _payload(await session.call_tool("memory_stats", {}))
        dispatched = _payload(await session.call_tool("memory", {"action": "stats"}))
        status = _payload(await session.call_tool("config", {"action": "status"}))
        resource = await session.read_resource("mnemo://stats")
    contents = resource.contents[0]
    assert isinstance(contents, TextResourceContents), contents
    from_resource = json.loads(contents.text)
    task_status = await _task(url, ALICE_TOKEN, "config", {"action": "status"})

    for payload in (stats, dispatched, from_resource):
        assert "db_path" not in payload, payload
        assert payload["total_memories"] == 1, payload
    for payload in (status, task_status):
        assert "path" not in payload["database"], payload
        assert payload["database"]["total_memories"] == 1, payload
    home = (str(Path.home()), Path.home().as_posix())
    for payload in (stats, dispatched, from_resource, status, task_status):
        assert not [s for s in _strings(payload) if any(h in s for h in home)]


async def test_multi_user_config_set_is_operator_only(
    multi_server: tuple[str, Path],
) -> None:
    url, _ = multi_server
    args = {"action": "set", "key": "log_level", "value": "DEBUG"}

    for call in (_plain, _task):
        result = await call(url, ALICE_TOKEN, "config", args)
        assert "operator" in result.get("error", ""), result
        assert "status" not in result, result

    assert settings.log_level == "INFO"


@pytest.fixture
def token_server(monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[str, Path]]:
    """A running ``auth = "token"`` server: one shared token, no namespaces."""
    server_toml = f'auth = "token"\ntoken_hash = "{hash_token(SHARED_TOKEN)}"\n'
    with _mnemo_http(monkeypatch, server_toml) as served:
        yield served


async def test_shared_token_caller_keeps_store_path_and_config_set(
    token_server: tuple[str, Path],
) -> None:
    url, root = token_server
    async with _session(url, SHARED_TOKEN) as session:
        stats = _payload(await session.call_tool("memory_stats", {}))
        status = _payload(await session.call_tool("config", {"action": "status"}))
        updated = _payload(
            await session.call_tool(
                "config", {"action": "set", "key": "log_level", "value": "INFO"}
            )
        )

    assert Path(stats["db_path"]) == root / "memories.db"
    assert Path(status["database"]["path"]) == root / "memories.db"
    assert updated["status"] == "updated", updated


async def test_local_caller_keeps_the_store_path(mock_ctx) -> None:
    ctx, db = mock_ctx

    stats = await memory_stats(ctx=ctx)
    status = await config(action="status", ctx=ctx)

    assert stats["db_path"] == db.stats()["db_path"]
    assert status["database"]["path"] == db.stats()["db_path"]
