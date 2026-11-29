"""Full/real live MCP protocol tests for mnemo.

Spawns the real mnemo HTTP MCP server (``python -m mnemo``; stdio is covered by
``test_stdio_and_profile.py``) on an ephemeral loopback port and tests ALL tool actions
with real data over streamable HTTP. Uses tmp_path for the instance home --
local ONNX mode (no API keys needed).

Usage:
    uv run pytest tests/test_full_live.py -m full -v --tb=short
"""

import asyncio
import json
import os
import time
import warnings

import pytest
from live_http import mcp_client_session, mnemo_http_server
from mcp.client.session import ClientSession

pytestmark = [pytest.mark.full, pytest.mark.timeout(60)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def parse(r) -> str:
    """Extract text from MCP tool result."""
    if hasattr(r, "is_error") and r.is_error:
        raise RuntimeError(r.content[0].text)
    return r.content[0].text


def parse_allow_error(r) -> str:
    """Extract text from MCP tool result, including error responses."""
    return r.content[0].text


def parse_json(r) -> dict:
    """Extract and parse JSON from MCP tool result."""
    text = parse(r)
    return json.loads(text)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Host-only provider keys for the hull [models.*] cells (env wins over the
# instance config.toml).
_CELL_KEY_ENV = (
    "HULL_EMBED_API_KEY",
    "HULL_RERANK_API_KEY",
    "HULL_CHAT_API_KEY",
    "HULL_JEV_SCORE_API_KEY",
)


@pytest.fixture
async def mcp_session(tmp_path):
    """Start the real mnemo HTTP server with a tmp home, yield ClientSession."""
    # The de-hosted store derives from ~/.n24q02m/mnemo/ — HOME/USERPROFILE isolate it.
    # Exporting DB_PATH would split alembic's target and crash the lifespan.
    home = tmp_path / "home"
    env = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "LOG_LEVEL": "WARNING",
        "SYNC_ENABLED": "false",
    }
    # Local ONNX mode: a host-exported cell key would switch the suite to the
    # cloud cells (env wins over the tmp home's config.toml).
    for key in _CELL_KEY_ENV:
        env.pop(key, None)
    try:
        async with mnemo_http_server(env, tmp_path / "server.log") as port:
            async with mcp_client_session(port) as session:
                yield session
    except (RuntimeError, ExceptionGroup) as exc:
        msg = str(exc).lower()
        if "cancel scope" in msg or "different task" in msg:
            warnings.warn(
                f"Suppressed teardown error: {exc}",
                RuntimeWarning,
                stacklevel=1,
            )
        else:
            raise


# ---------------------------------------------------------------------------
# Memory lifecycle (add -> search -> update -> list -> export -> import -> stats)
# ---------------------------------------------------------------------------


class TestFullMemoryLifecycle:
    async def test_memory_add(self, mcp_session: ClientSession):
        """memory.add -- add a single memory."""
        r = await mcp_session.call_tool(
            "memory",
            {
                "action": "add",
                "content": "Python testing frameworks include pytest and unittest.",
                "category": "tech",
                "tags": ["python", "testing"],
            },
        )
        data = parse_json(r)
        assert data.get("status") == "saved", f"Expected saved, got: {data}"
        assert data.get("id"), "Missing memory id"

    async def test_memory_search(self, mcp_session: ClientSession):
        """memory.search -- add then search for it."""
        # Add first
        await mcp_session.call_tool(
            "memory",
            {
                "action": "add",
                "content": "pytest is the most popular Python testing framework.",
                "category": "tech",
                "tags": ["python", "testing"],
            },
        )

        # Search
        r = await mcp_session.call_tool(
            "memory", {"action": "search", "query": "pytest testing"}
        )
        data = parse_json(r)
        memories = data.get("memories", data.get("results", []))
        assert len(memories) >= 1, f"No search results: {data}"

    async def test_memory_update(self, mcp_session: ClientSession):
        """memory.update -- add then update content."""
        # Add
        r = await mcp_session.call_tool(
            "memory",
            {"action": "add", "content": "Original content here.", "category": "test"},
        )
        data = parse_json(r)
        mem_id = data["id"]

        # Update
        r = await mcp_session.call_tool(
            "memory",
            {
                "action": "update",
                "memory_id": mem_id,
                "content": "Updated content here.",
            },
        )
        text = parse(r)
        assert "updated" in text.lower(), text[:120]

    async def test_memory_list(self, mcp_session: ClientSession):
        """memory.list -- add multiple then list all."""
        for content in [
            "Python is great for data science.",
            "Rust prevents data races at compile time.",
        ]:
            await mcp_session.call_tool(
                "memory",
                {"action": "add", "content": content, "category": "tech"},
            )

        r = await mcp_session.call_tool("memory", {"action": "list"})
        data = parse_json(r)
        memories = data.get("results", data.get("memories", []))
        assert len(memories) >= 2, f"Expected >=2 memories, got {len(memories)}"

    async def test_memory_export(self, mcp_session: ClientSession):
        """memory.export -- add then export to JSONL."""
        await mcp_session.call_tool(
            "memory",
            {"action": "add", "content": "Export test entry.", "category": "test"},
        )

        r = await mcp_session.call_tool("memory", {"action": "export"})
        text = parse(r)
        assert len(text) > 10, f"Export too short: {len(text)} chars"

    async def test_memory_import(self, mcp_session: ClientSession):
        """memory.import -- import from data list."""
        r = await mcp_session.call_tool(
            "memory",
            {
                "action": "import",
                "data": [
                    {
                        "content": "Imported memory for testing.",
                        "category": "test",
                        "tags": ["import"],
                    }
                ],
                "mode": "merge",
            },
        )
        text = parse(r)
        assert any(
            w in text.lower() for w in ("import", "merge", "success", "saved")
        ), text[:120]

    async def test_memory_stats(self, mcp_session: ClientSession):
        """memory.stats -- add then get statistics."""
        await mcp_session.call_tool(
            "memory",
            {"action": "add", "content": "Stats test entry.", "category": "test"},
        )

        r = await mcp_session.call_tool("memory", {"action": "stats"})
        data = parse_json(r)
        total = data.get("total_memories", data.get("total", data.get("count", 0)))
        assert total >= 1, f"Expected >=1 total, got: {data}"


# ---------------------------------------------------------------------------
# Archive lifecycle (add -> delete -> archived -> restore)
# ---------------------------------------------------------------------------


class TestFullMemoryArchive:
    async def test_delete(self, mcp_session: ClientSession):
        """memory.add -> delete -- verify hard delete works."""
        # Add
        r = await mcp_session.call_tool(
            "memory",
            {"action": "add", "content": "To be deleted.", "category": "test"},
        )
        data = parse_json(r)
        mem_id = data["id"]

        # Delete (hard delete, not soft/archive)
        r = await mcp_session.call_tool(
            "memory", {"action": "delete", "memory_id": mem_id}
        )
        text = parse(r)
        assert "deleted" in text.lower(), text[:120]

    async def test_archived_empty(self, mcp_session: ClientSession):
        """memory.archived -- returns empty list on fresh DB."""
        r = await mcp_session.call_tool("memory", {"action": "archived"})
        data = parse_json(r)
        assert "count" in data or "results" in data, (
            f"Unexpected archived response: {data}"
        )

    async def test_restore_not_found(self, mcp_session: ClientSession):
        """memory.restore -- error when no archived memory exists."""
        r = await mcp_session.call_tool(
            "memory", {"action": "restore", "memory_id": "nonexistent-id"}
        )
        text = parse_allow_error(r)
        assert any(w in text.lower() for w in ("error", "not found", "archived")), text[
            :120
        ]


# ---------------------------------------------------------------------------
# Consolidate
# ---------------------------------------------------------------------------


class TestFullMemoryConsolidate:
    @pytest.mark.timeout(120)
    async def test_consolidate_similar(self, mcp_session: ClientSession):
        """Add 3 similar memories -> consolidate -> verify."""
        for content in [
            "Python pytest is a testing framework for Python applications.",
            "pytest provides fixtures and plugins for Python testing.",
            "The pytest framework is used for unit testing Python code.",
        ]:
            await mcp_session.call_tool(
                "memory",
                {"action": "add", "content": content, "category": "tech"},
            )

        r = await mcp_session.call_tool(
            "memory", {"action": "consolidate", "category": "tech"}
        )
        text = parse_allow_error(r)
        # Consolidate may merge or report nothing to consolidate
        assert len(text) > 10, f"Consolidate result too short: {len(text)} chars"


# ---------------------------------------------------------------------------
# Config tool
# ---------------------------------------------------------------------------


class TestFullConfig:
    async def test_config_status(self, mcp_session: ClientSession):
        """config.status -- verify mode info."""
        r = await mcp_session.call_tool("config", {"action": "status"})
        data = parse_json(r)
        all_keys = str(data.keys()).lower()
        assert "database" in all_keys or "db" in all_keys, (
            f"Missing db info: {list(data.keys())}"
        )

    async def test_config_set_log_level(self, mcp_session: ClientSession):
        """config.set -- change log_level."""
        r = await mcp_session.call_tool(
            "config", {"action": "set", "key": "log_level", "value": "DEBUG"}
        )
        text = parse(r)
        assert any(w in text.lower() for w in ("updated", "set", "log_level")), text[
            :120
        ]

    async def test_config_sync_status(self, mcp_session: ClientSession):
        """config.sync -- show sync status."""
        r = await mcp_session.call_tool("config", {"action": "sync"})
        text = parse_allow_error(r)
        # Should return status or error about sync not enabled
        assert len(text) > 5, f"Sync result too short: {len(text)} chars"


# ---------------------------------------------------------------------------
# Config tool -- warmup/setup_sync actions
# ---------------------------------------------------------------------------


class TestFullConfigSetup:
    @pytest.mark.timeout(120)
    async def test_config_warmup(self, mcp_session: ClientSession):
        """config.warmup -- download/verify embedding models."""
        r = await mcp_session.call_tool("config", {"action": "warmup"})
        data = parse_json(r)
        assert "status" in data or "embedding" in data, (
            f"Unexpected warmup result: {data}"
        )


# ---------------------------------------------------------------------------
# Security boundary
# ---------------------------------------------------------------------------


class TestFullSecurity:
    async def test_sql_injection_in_search(self, mcp_session: ClientSession):
        """SQL injection in search query should be handled safely."""
        r = await mcp_session.call_tool(
            "memory",
            {"action": "search", "query": "'; DROP TABLE memories; --"},
        )
        text = parse_allow_error(r)
        assert text, "Server crashed on SQL injection attempt"

    async def test_xss_in_content(self, mcp_session: ClientSession):
        """XSS content should be stored as plain text, not executed."""
        r = await mcp_session.call_tool(
            "memory",
            {
                "action": "add",
                "content": '<script>alert("xss")</script>',
                "category": "test",
            },
        )
        data = parse_json(r)
        assert data.get("status") == "saved", f"XSS content not saved: {data}"

    async def test_large_content(self, mcp_session: ClientSession):
        """Very large content should be handled gracefully."""
        r = await mcp_session.call_tool(
            "memory",
            {"action": "add", "content": "A" * 100_000, "category": "test"},
        )
        text = parse_allow_error(r)
        assert text, "Server crashed on large content"

    async def test_special_characters(self, mcp_session: ClientSession):
        """Special characters should not break the server."""
        r = await mcp_session.call_tool(
            "memory",
            {
                "action": "add",
                "content": "Test with special chars: \t\n\r and emoji \U0001f600 and CJK \u4e16\u754c",
                "category": "test",
            },
        )
        text = parse_allow_error(r)
        assert text, "Server crashed on special characters"


# ---------------------------------------------------------------------------
# Cloud embedding mode ([models.embed] cell keyed via HULL_EMBED_API_KEY)
# ---------------------------------------------------------------------------

# The server takes the cloud embed backend when the [models.embed] cell has a
# key; the host passes it as HULL_EMBED_API_KEY (default cell: OpenRouter).
CLOUD_EMBED_KEY = os.environ.get("HULL_EMBED_API_KEY", "")

_LOCAL_EMBED_MODELS = {
    "n24q02m/Qwen3-Embedding-0.6B-ONNX",
    "n24q02m/Qwen3-Embedding-0.6B-GGUF",
}


async def _wait_embedding_ready(session: ClientSession, timeout: float = 60.0) -> dict:
    """Poll config.status until the background embed init has finished."""
    deadline = time.monotonic() + timeout
    while True:
        status = parse_json(await session.call_tool("config", {"action": "status"}))
        if status.get("embedding", {}).get("available") is True:
            return status
        if time.monotonic() >= deadline:
            raise AssertionError(f"Embedding backend not ready: {status}")
        await asyncio.sleep(0.5)


@pytest.mark.skipif(not CLOUD_EMBED_KEY, reason="HULL_EMBED_API_KEY not set")
@pytest.mark.timeout(120)
class TestFullCloudMode:
    """Tests with cloud embedding through the [models.embed] cell."""

    @pytest.fixture
    async def cloud_session(self, tmp_path):
        """MCP session whose embed cell is keyed from the host env."""
        home = tmp_path / "cloud-home"
        env = {
            **os.environ,
            "HOME": str(home),
            "USERPROFILE": str(home),
            "LOG_LEVEL": "WARNING",
            "SYNC_ENABLED": "false",
            "HULL_EMBED_API_KEY": CLOUD_EMBED_KEY,
        }
        try:
            async with mnemo_http_server(env, tmp_path / "server-cloud.log") as port:
                async with mcp_client_session(port) as session:
                    yield session
        except (RuntimeError, ExceptionGroup) as exc:
            msg = str(exc).lower()
            if "cancel scope" in msg or "different task" in msg:
                warnings.warn(
                    f"Suppressed teardown error: {exc}",
                    RuntimeWarning,
                    stacklevel=1,
                )
            else:
                raise

    async def test_search_cloud_embed(self, cloud_session: ClientSession):
        """Add memory then search with cloud embedding."""
        await _wait_embedding_ready(cloud_session)

        # Add a memory
        r = await cloud_session.call_tool(
            "memory",
            {
                "action": "add",
                "content": "Cloud embedding test: Rust ownership model prevents data races.",
                "category": "tech",
                "tags": ["rust", "cloud"],
            },
        )
        data = parse_json(r)
        assert data.get("status") == "saved", f"Expected saved, got: {data}"
        assert data.get("semantic") is True, f"Memory stored without a vector: {data}"

        # Search for it
        r = await cloud_session.call_tool(
            "memory", {"action": "search", "query": "Rust ownership data races"}
        )
        data = parse_json(r)
        memories = data.get("memories", data.get("results", []))
        assert len(memories) >= 1, f"No search results with cloud embedding: {data}"
        assert data.get("semantic") is True, f"Search ran without a vector: {data}"

    async def test_config_status_shows_cloud(self, cloud_session: ClientSession):
        """config.status reports the keyed embed cell as the live backend."""
        status = await _wait_embedding_ready(cloud_session)
        assert status["provider_cells"]["embed"] is True, status
        embedding = status["embedding"]
        assert embedding["model"] not in _LOCAL_EMBED_MODELS, status
        assert embedding["dims"] > 0, status

        # warmup probes the same cell and names the mode it served.
        warmup = parse_json(
            await cloud_session.call_tool("config", {"action": "warmup"})
        )
        assert warmup.get("status") == "ok", warmup
        assert warmup.get("mode") == "cloud", warmup
        assert warmup["embedding"]["model"] == embedding["model"], warmup
