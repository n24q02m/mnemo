# Mnemo MCP Server

mcp-name: io.github.n24q02m/mnemo

**Persistent AI memory with hybrid search. Open, free, unlimited.**

> **Distribution & CLI:** the repo is `mnemo`; the PyPI distribution is **`n24q02m-mnemo`** (install `pip install n24q02m-mnemo` / `uvx --python 3.14 n24q02m-mnemo`). Two console scripts ship: **`n24q02m-mnemo`** (legacy alias `mnemo-mcp`) runs the MCP server (`mcp` subcommand for stdio default or `--http`; bare invocation starts the HTTP server), and **`mnemo`** is the CLI-first memory surface that never serves. See [CLI](#cli).

<!-- Badge Row 1: Status -->
[![CI](https://github.com/n24q02m/mnemo/actions/workflows/ci.yml/badge.svg)](https://github.com/n24q02m/mnemo/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/n24q02m/mnemo/graph/badge.svg?token=GELGVQNMUZ)](https://codecov.io/gh/n24q02m/mnemo)
[![PyPI](https://img.shields.io/pypi/v/n24q02m-mnemo?logo=pypi&logoColor=white)](https://pypi.org/project/n24q02m-mnemo/)
[![License: Apache-2.0](https://img.shields.io/github/license/n24q02m/mnemo)](LICENSE)

<!-- Badge Row 2: Tech -->
[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](#)
[![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)](#)
[![MCP](https://img.shields.io/badge/MCP-000000?logo=anthropic&logoColor=white)](#)
[![semantic-release](https://img.shields.io/badge/semantic--release-e10079?logo=semantic-release&logoColor=white)](https://github.com/python-semantic-release/python-semantic-release)
[![Renovate](https://img.shields.io/badge/renovate-enabled-1A1F6C?logo=renovatebot&logoColor=white)](https://developer.mend.io/)

<!-- BEGIN: AUTO-GENERATED-CROSS-PROMO -->
<details>
  <summary><strong>Sister projects from n24q02m</strong> (click to expand)</summary>

| Project                                                                       | Tagline                                                                          | Tag         |
| ----------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ----------- |
| [better-semantic-release](https://github.com/n24q02m/better-semantic-release) | Drop-in python-semantic-release fork with built-in release-safety guards (orp... | Tooling     |
| [claude-plugins](https://github.com/n24q02m/claude-plugins)                   | Claude Code plugin marketplace for the n24q02m MCP servers -- install web sea... | Marketplace |
| [crg](https://github.com/n24q02m/crg)                                         | Knowledge graph for token-efficient code reviews -- semantic search and call-... | MCP         |
| [email](https://github.com/n24q02m/email)                                     | IMAP/SMTP email for AI agents -- read, send, organize folders, and manage att... | MCP         |
| [fastretrieval](https://github.com/n24q02m/fastretrieval)                     | Fast multi-model retrieval runtime: ONNX and GGUF embeddings, reranking, and ... | Tooling     |
| [hull](https://github.com/n24q02m/hull)                                       | hull is the shared monorepo core for the wet, crg and mnemo self-hosted stack    | MCP         |
| [mnemo](https://github.com/n24q02m/mnemo)                                     | Persistent AI memory with hybrid search. Open, free, unlimited.                  | MCP         |
| [notion](https://github.com/n24q02m/notion)                                   | Markdown-first Notion for AI agents -- pages, databases, blocks, and comments... | MCP         |
| [skret](https://github.com/n24q02m/skret)                                     | Secrets without the server.                                                      | CLI         |
| [tacet](https://github.com/n24q02m/tacet)                                     | A self-distilling neuro-symbolic cascade that amortises LLM cost across knowl... | Tooling     |
| [telegram](https://github.com/n24q02m/telegram)                               | Telegram for AI agents -- messages, chats, media, and contacts across both bo... | MCP         |
| [tools-docs](https://github.com/n24q02m/tools-docs)                           | Docs portal for the n24q02m open-source tool stack (skret, MCP plugins, hull,... | Tooling     |
| [wet](https://github.com/n24q02m/wet)                                         | Open-source MCP server for AI agents: web search, content extraction, and lib... | MCP         |
| [workspace](https://github.com/n24q02m/workspace)                             | Google Workspace MCP server (Docs/Drive/Calendar/Gmail/Sheets/Slides/Tasks/Ch... | MCP         |

</details>
<!-- END: AUTO-GENERATED-CROSS-PROMO -->

## Table of contents

- [Features](#features)
- [Quick install](#quick-install)
- [Status](#status)
- [Documentation](#documentation)
- [Smithery](#smithery)
- [Tools](#tools)
- [Security](#security)
- [Encryption at rest](#encryption-at-rest)
- [Build from Source](#build-from-source)
- [CLI](#cli)
- [Self-hosting (local HTTP instance)](#self-hosting-local-http-instance)
- [Remote (HTTP mode)](#remote-http-mode)
- [Trust Model](#trust-model)
- [Sponsors & Commercial Support](#sponsors--commercial-support)
- [License](#license)

<a href="https://glama.ai/mcp/servers/n24q02m/mnemo">
  <img width="380" height="200" src="https://glama.ai/mcp/servers/n24q02m/mnemo/badge" alt="Mnemo MCP server" />
</a>

![mnemo CLI demo](assets/demo.gif)

## Roadmap (current = Phase 3 / v2.x)

> Phase rows below describe the pre-de-host design history (v1.x / early v2):
> multi-provider LLM dispatch, GDrive/S3 passport sync, and Cloudflare
> deployment were **removed in the 2026-09 de-host**. Current architecture:
> one local SQLite store (WAL), per-task `[models.*]` provider cells
> (OpenRouter pre-wired default), no embedded sync (backup = rclone).

| Phase | Version | Status | Highlights |
|---|---|---|---|
| **Phase 1** | **v1.x** | **Shipped** | Typed `memory(action="capture")` (6 context_types + dedup) -- RRF (k=60) hybrid fusion + cross-encoder rerank + temporal decay -- importance x recency archive policy + restore -- Alembic migrations -- multi-provider LLM dispatch (pre-de-host) -- plugin trinity (recall-context + memory-commit skills, SessionStart + opt-in PostToolUse hooks) |
| **Phase 2** | v1.x+1 | **Shipped, partially removed** | LLM-driven compression of older memories (kept, now via `[models.chat]` cell) + Passport sync (encrypted import/export bundle; **removed 2026-09**) |
| **Phase 3** | **v2.0.0** | **Shipped (BREAKING)** | Temporal knowledge graph -- bitemporal `valid_from` / `valid_to` columns -- entity resolution via embedding KNN -- `entity_search` / `entity_graph` / `history` actions -- `KG_AUTO_ENABLED` opt-in auto-extract on capture |

## Features

- **Hybrid retrieval** -- FTS5 + vector search (sqlite-vec), fused via Reciprocal Rank Fusion (k=60), then re-ranked via the `[models.rerank]` provider cell (OpenRouter pre-wired default) with the local Fastretrieval Qwen3 cross-encoder as fallback, plus temporal decay and importance boost
- **Typed capture** -- `memory(action="capture")` with 6 context_types (`conversation`/`fact`/`preference`/`skill`/`task`/`decision`), embedding-based dedup, and optional `[models.chat]`-cell compression + importance scoring
- **Knowledge graph** -- Automatic entity extraction and relation tracking; top results boosted by graph proximity
- **Importance scoring + archive policy** -- LLM-scored 0.0-1.0 importance; soft-archive when `recency_factor * (1 - importance) > 1.0`; restore action available
- **Auto-archive trigger** -- Background sweep every Nth capture (default 100) -- no cron required
- **STM-to-LTM consolidation** -- LLM summarization of related memories in a category
- **Duplicate detection** -- Warns before adding semantically similar memories
- **Zero config** -- Fastretrieval's built-in local registry resolves Qwen3 ONNX embedding + reranking, no API keys needed. Optional cloud calls go through per-task `[models.<task>]` provider cells (OpenAI-spec; OpenRouter pre-wired default)
- **Local-first storage** -- one SQLite file (WAL) under `~/.n24q02m/mnemo/`; backup and cross-machine migration = `rclone` outside the server (no embedded sync). An existing `~/.mnemo/` from an older release is copied once into the data root (`~/.n24q02m/mnemo/`, or `$N24Q02M_HOME/mnemo/`) by the first server start or CLI command that resolves the root and finds it missing; the old directory is left untouched. Under `docker compose` the `mnemo-migrate` step does this before the server starts (see [Upgrading a volume from before v2.25.0](#upgrading-a-volume-from-before-v2250))
- **Encryption at rest (opt-in)** -- with `MNEMO_ENCRYPTION_KEY` set, memory text, tags, source and subject are stored AES-256-GCM encrypted; `n24q02m-mnemo encrypt` / `decrypt` convert an existing store (see [Encryption at rest](#encryption-at-rest))
- **Plugin trinity** -- Ships `/recall-context` + `/memory-commit` skills and SessionStart + opt-in PostToolUse hooks (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md))
- **Proactive memory** -- Tool descriptions and skills guide AI to save preferences, decisions, facts at the right moment
- **LLM compression** -- Per-turn compression through the `[models.chat]` provider cell targets ~3x token reduction at >=0.9 fact retention; graceful skip when the cell is unconfigured (see [docs/compression.md](docs/compression.md))
- **Temporal knowledge graph** -- Bitemporal columns (`valid_from` / `valid_to` / `superseded_by`) on every memory + entity-resolution dedup (embedding KNN at default 0.85 cosine threshold) + audit trail (`memory_audit` table with prev/new state hashes) + new actions (`entity_search` / `entity_graph` / `history` / `as_of`) + opt-in `KG_AUTO_ENABLED` auto-extract on capture. **BREAKING** for clients that called `memory.get` expecting historical-inclusive results: pass `as_of` for time-travel; default now filters to current-state (`valid_to IS NULL`).

## Quick install

```bash
# Method 1: Claude Code plugin (skills + hooks; connects to a running
# mnemo HTTP instance -- start one per "Self-hosting" below)
/plugin marketplace add n24q02m/claude-plugins
/plugin install mnemo@n24q02m-plugins

# Method 2 (stdio default): register mnemo over stdio
claude mcp add mnemo -- uvx --python 3.14 n24q02m-mnemo mcp

# Method 2b (HTTP server): run locally and register endpoint
uvx --python 3.14 n24q02m-mnemo        # serves http://127.0.0.1:8000/mcp by default
claude mcp add --transport http mnemo http://127.0.0.1:8000/mcp

# Method 3 (remote): point a client at an existing HTTP deployment
claude mcp add --transport http mnemo https://<your-host>/mcp
```

Install matrix (`stdio` via `n24q02m-mnemo mcp` or Streamable HTTP via `n24q02m-mnemo mcp --http` / bare `n24q02m-mnemo`; see the
[Setup](https://docs.n24q02m.com/plugins/servers/mnemo/setup/) page for full steps):

| Client | Install |
|---|---|
| Claude Code (plugin) | `/plugin marketplace add n24q02m/claude-plugins` then `/plugin install mnemo@n24q02m-plugins` (requires a running instance; see [Self-hosting](#self-hosting-local-http-instance)) |
| Claude Code (HTTP) | start the server (`uvx --python 3.14 n24q02m-mnemo` or docker compose), then `claude mcp add --transport http mnemo http://127.0.0.1:8000/mcp` |
| Codex / Gemini CLI / Cursor / Windsurf | start the server, then register the `http://<host>:<port>/mcp` HTTP endpoint in the client's MCP settings |
| Any MCP client | point it at the `/mcp` endpoint of a running instance (Streamable HTTP) |

With `auth = "token"` or `"multi"` configured in `mnemo-config/config.toml`,
send the token as a Bearer credential (`--header "Authorization: Bearer <token>"`
or the client's equivalent).

## Comparison vs. peers

| Feature | mnemo | Mem0 | Letta | OpenMemory |
|---|---|---|---|---|
| Hybrid retrieval (FTS + vec) | yes (FTS5 + RRF + sqlite-vec) | yes | partial | yes |
| Cross-encoder rerank | yes (Fastretrieval Qwen3 local + `[models.rerank]` cell) | partial (Cohere only) | no | no |
| Temporal decay scoring | yes (exp half-life) | no | no | no |
| Importance boost in rank | yes (LLM 0.0-1.0) | no | no | no |
| Soft-archive + restore policy | yes (importance x recency) | no | no | no |
| Self-hostable (single SQLite file) | yes (zero ext deps) | partial (cloud-first) | yes (Postgres) | yes (Postgres + Qdrant) |
| LLM dispatch | yes (`[models.chat]` cell, any OpenAI-spec endpoint) | partial | yes | partial |
| Plugin trinity (skills + hooks) | yes (recall-context + memory-commit) | n/a | n/a | n/a |
| Cross-machine migration | yes (rclone backup/restore outside the server) | yes (cloud) | n/a | n/a |
| LLM compression on capture | yes ([models.chat] cell, ~3x at >=0.90 retention) | no | no | no |
| Bitemporal `valid_from` / `valid_to` queries | yes (`as_of` time-travel) | no | partial (events only) | no |
| Entity resolution via embedding KNN | yes (cosine threshold tunable) | no | no | no |
| Audit trail with state hashes | yes (`memory_audit` table) | no | no | no |

## Status

> **2026-09 -- De-host update**
>
> The Cloudflare D1/Vectorize/KV deployment mode, embedded GDrive/S3 passport
> sync, multi-provider key dispatch (per-provider API-key env vars + model
> chains), and legacy cloud sync were removed. mnemo runs on a local SQLite (WAL) store with both stdio (`n24q02m-mnemo mcp`) and Streamable HTTP (`--http`) transports, and all cloud calls go through
> per-task `[models.*]` provider cells (OpenRouter pre-wired default).
> Backup across machines = `rclone` outside the server.
>
> If you encountered issues with prior versions, update to the latest release
> and follow the current [setup docs](https://docs.n24q02m.com/plugins/servers/mnemo/setup/).
>
> **Related plugins from the same author**:
> - [wet](https://github.com/n24q02m/wet) -- Web search + content extraction
> - [notion](https://github.com/n24q02m/notion) -- Notion API
> - [email](https://github.com/n24q02m/email) -- Email management
> - [telegram](https://github.com/n24q02m/telegram) -- Telegram
> - [workspace](https://github.com/n24q02m/workspace) -- Google Workspace
> - [crg](https://github.com/n24q02m/crg) -- Code review knowledge graph
>
> All plugins share the same architecture -- install once, learn pattern transfers.

## Documentation

Full docs at **[docs.n24q02m.com/plugins/servers/mnemo/setup/](https://docs.n24q02m.com/plugins/servers/mnemo/setup/)**:

- [Setup](https://docs.n24q02m.com/plugins/servers/mnemo/setup/) -- install methods for Claude Code, Codex, Gemini CLI, Cursor, Windsurf, mcp.json
- [Modes overview](https://docs.n24q02m.com/plugins/get-started/modes-overview/) -- stdio / http
- [Multi-user setup](https://docs.n24q02m.com/plugins/get-started/multi-user/) -- per-user bearer tokens mapped to credential namespaces

**Install with AI agent** -- paste this to your AI coding agent:

> Install MCP server `n24q02m-mnemo` following the steps at
> https://raw.githubusercontent.com/n24q02m/claude-plugins/main/plugins/mnemo/setup-with-agent.md

## Smithery

Connect via stdio (`uvx --python 3.14 n24q02m-mnemo mcp`) or publish a self-hosted instance's `https://<host>/mcp` endpoint as a Streamable HTTP remote server.

## Tools

13 MCP tools, 18 memory actions. The memory surface is exposed as 11
specialized single-purpose tools, the deprecated legacy `memory` dispatcher
(same actions), and `config`:

| Tool | Actions | Description |
|:-----|:--------|:------------|
| `add_memory`, `search_memory`, `list_memories`, `update_memory`, `delete_memory`, `export_memories`, `import_memories`, `memory_stats`, `restore_memory`, `archived_memories`, `consolidate_memories` | (one action each) | Specialized single-purpose memory tools -- the recommended surface |
| `memory` (legacy dispatcher, **DEPRECATED** -- use the granular tools above instead; will be removed in a future release) | `add`, `capture`, `search`, `list`, `as_of`, `update`, `delete`, `export`, `import`, `stats`, `restore`, `archived`, `archive_now`, `consolidate`, `compress`, `entity_search`, `entity_graph`, `history` | Core CRUD + typed capture (6 context_types) + hybrid search (RRF + rerank + temporal decay) + import/export + soft-archive + restore + on-demand archive sweep + LLM consolidation + LLM compression + temporal KG (entity search / graph / history / as_of) |
| `config` | `status`, `set`, `warmup`, `backfill_embeddings` | Server status, update runtime settings, pre-download embedding model, backfill missing embedding vectors |

Plugin trinity (Claude Code marketplace install):

| Component | Trigger | Purpose |
|---|---|---|
| `mnemo:recall-context` skill | session start, before significant decisions, "what do I know about X?" | Pulls cwd / topic-relevant memories with `context_type` filtering |
| `mnemo:memory-commit` skill | "remember this" / "save this" / "ghi nho" / "luu lai" | Typed manual capture with `context_type` decision tree |
| `mnemo:knowledge-audit` skill | periodic / "audit memory" | Find duplicates, contradictions, stale entries; consolidate |
| `mnemo:session-handoff` skill | end of session | Capture decisions / preferences / corrections / conventions / open questions |
| `mnemo:temporal-query` skill | "as of" / "back in" / "history of" / "what did I think then" | Point-in-time snapshots via `action="as_of"` and version-chain tracing via `superseded_by` |
| SessionStart hook | every session init | Non-blocking nudge to invoke `recall-context` |
| PostToolUse hook (opt-in) | `CAPTURE_AUTO_ENABLED=true` | Hint `memory-commit` after Write/Edit of CLAUDE.md / AGENTS.md / ARCHITECTURE.md / docs/*.md |

### MCP Resources

| URI | Description |
|:----|:------------|
| `mnemo://stats` | Database statistics and server status |

### MCP Prompts

| Prompt | Parameters | Description |
|:-------|:-----------|:------------|
| `save_summary` | `summary` | Generate prompt to save a conversation summary as memory |
| `recall_context` | `topic` | Generate prompt to recall relevant memories about a topic |

## Security

- **Graceful fallbacks** -- an unconfigured embed/rerank cell uses local ONNX; a rerank cell that fails its probe degrades to local ONNX, an embed cell that fails its probe leaves search FTS5-only; an unconfigured cell never silently selects a paid provider
- **Host-only credentials** -- provider keys live in the host-owned `config.toml` or `HULL_<TASK>_API_KEY` env vars; end users never see them
- **Auth-gated HTTP** -- `auth = "no-auth"` refuses non-loopback binds; `token` / `multi` require credential checks
- **Error sanitization** -- No credentials in error messages
- **Encryption at rest (opt-in)** -- AES-256-GCM per value, fail-closed on a missing or wrong key; see [Encryption at rest](#encryption-at-rest) for what it covers and what it does not

## Encryption at rest

Off by default. With `MNEMO_ENCRYPTION_KEY` set, mnemo encrypts the user
text of every memory before it reaches SQLite: `content`, `text_raw` (the
original of a compressed memory), `tags`, `source`, `subject` and
`commit_sha`, in live and archived rows. Each value is sealed with
AES-256-GCM under a fresh random nonce and bound to its row id and column,
so a value copied into another row or column fails to decrypt.

The key setting takes one of three forms:

| Value | Meaning |
|:------|:--------|
| `hex:<64 hex characters>` | A raw 256-bit key |
| `base64:<32 bytes, standard or URL-safe>` | A raw 256-bit key |
| Anything else, at least 12 characters | A passphrase, stretched with Argon2id (PBKDF2-SHA256 when the OpenSSL build has no Argon2id) |

Generate a raw key:

```bash
python -c "import secrets; print('hex:' + secrets.token_hex(32))"
```

The store records the scheme, the KDF and its parameters, a random salt and
a key check in `store_meta` (Alembic revision `mem_008_encryption_meta`).
The key itself is never stored. Keep it in your secret manager: without it
the data cannot be recovered.

Fail-closed rules:

- An encrypted store refuses to open without the key or with the wrong key.
  It never falls back to plaintext.
- A plaintext store that already holds memories refuses to open while a key
  is set, so data is never mixed. Convert it with `n24q02m-mnemo encrypt`.
  A new, empty store opened with a key is created encrypted.
- SQLite triggers abort any write of a non-ciphertext value to an encrypted
  column, and any insert into the knowledge-graph tables, so an older
  release or a direct SQL client cannot add plaintext next to the
  ciphertext.

Convert an existing store. Stop the server first: both commands refuse a
store that another process has open.

```bash
n24q02m-mnemo encrypt [--db PATH | --namespace NS] [--drop-graph]
n24q02m-mnemo decrypt [--db PATH | --namespace NS]
```

Both read the key from `MNEMO_ENCRYPTION_KEY`, or prompt for it (twice for
`encrypt`). Each run:

1. Refuses the store, before touching it, when another process has it
   open.
2. Migrates the store to the current schema and checks the key. A schema
   migration first copies the store to `<store>.bak.<time>` (with its
   `-wal` and `-shm`).
3. Writes a consistent, single-file backup
   `<store>.<encrypt|decrypt>-<UTC time>.bak` next to the store.
4. Rewrites every row in one transaction, then verifies the result.
5. On any failure, restores the backup and says so.

`encrypt` then runs `VACUUM` and truncates the WAL, so no plaintext stays in
freed pages or in the `-wal` file. **The backup written by `encrypt` is
plaintext, and so is every `<store>.bak.*` file next to a store that was
plaintext**: the copies schema migrations take before they run, including
the ones left by earlier upgrades, long before encryption was turned on.
`encrypt` lists the backup and every such copy. Once the server starts with
the key, delete them all securely.
Running either command again on a converted store does nothing. In
`auth = "multi"` mode every namespace has its own store; encrypt each one.

What encryption at rest does not cover:

- **Embedding vectors** are stored as is, and vectors can leak information
  about the text they were computed from.
- **Metadata**: ids, `category`, `context_type`, importance, confidence,
  access counts, timestamps, compression flags, version links, and whether
  a column is empty.
- **Full-text index**: the FTS5 index would hold every token in plaintext,
  so an encrypted store keeps it empty. Keyword search decrypts the rows
  that pass the metadata filters and ranks them in memory with the same
  query tiers and BM25 weights. This is a known limitation: every search
  scans those rows, so its latency grows linearly with the store size,
  there is no stemming, and rankings can differ slightly from FTS5.
- **Knowledge graph**: entity names and relations would be plaintext, so an
  encrypted store keeps the graph empty. Automatic entity extraction is
  skipped, and `encrypt` refuses a store with graph rows unless
  `--drop-graph` deletes them.
- **Provider calls**: text sent to the embed, rerank and chat cells leaves
  the machine as before. Encryption at rest protects the files on disk only.
- **File permissions, filesystem remnants and the audit table**: see
  [SECURITY.md](SECURITY.md#security-best-practices).

## Build from Source

```bash
git clone https://github.com/n24q02m/mnemo.git
cd mnemo
uv sync
uv run n24q02m-mnemo
```

## CLI

The package ships two distinct console scripts:

- **`mnemo`** -- CLI-first memory surface (primary for scripts/agents; it never
  starts a server): `capture`, `recall`, `reflect`, `fetch`, and the
  `standing-*` family operate directly on a SQLite memory DB.
  `mnemo-pilot` is a legacy alias of the same entry point.
- **`n24q02m-mnemo`** (legacy alias `mnemo-mcp`) -- the MCP server plus one-shot operator subcommands. A
  bare invocation starts the HTTP server; a leading subcommand
  (`config-init`, `config`, `warmup`, `token-hash`, `token-verify`,
  `encrypt`, `decrypt`) runs an action and exits.

CLI-first memory surface (`mnemo`; every subcommand takes `--db <path>`,
prints a JSON envelope, and exits with a taxonomy-mapped code):

```bash
uvx --python 3.14 --from n24q02m-mnemo mnemo recall --db ./mem.db "package naming" --k 3   # try without a persistent install

mnemo capture --db ./mem.db "keep PyPI name n24q02m-mnemo; repo is mnemo" --tags decision --category decision
mnemo recall --db ./mem.db "release ladder" --k 5        # search a subject's memories
mnemo reflect --db ./mem.db "why keep the alias?" --k 5  # bounded cited reflect over retrieval
mnemo fetch --db ./mem.db <memory_id>                    # fetch one memory by id
mnemo standing-refresh --db ./mem.db onboarding "how do releases cut?" --k 5   # materialize a standing page
mnemo standing-read --db ./mem.db onboarding             # cheap read with staleness info
```

Server operator CLI (`n24q02m-mnemo`; a bare invocation starts the HTTP server):

```bash
n24q02m-mnemo                       # start the Streamable HTTP MCP server
                                # (bind host/port from config.toml or MNEMO_HOST/MNEMO_PORT)

n24q02m-mnemo config-init [--force] # write ~/.n24q02m/mnemo/config.toml from the template
n24q02m-mnemo config path|show      # print the config path / the file (template if absent)
n24q02m-mnemo config get server.port          # print one value (dotted key)
n24q02m-mnemo config set server.port 8001     # set one value in place, keeping comments
n24q02m-mnemo warmup                # pre-download local embedding model / probe cells
n24q02m-mnemo token-hash            # print a scrypt$ hash for [server] token_hash
                                # (reads MNEMO_AUTH_TOKEN or prompts)
n24q02m-mnemo token-verify <token> <scrypt$...>   # verify a token against a hash
n24q02m-mnemo encrypt [--db PATH | --namespace NS] [--drop-graph]   # encrypt a stopped store in place
n24q02m-mnemo decrypt [--db PATH | --namespace NS]                  # decrypt it back to plaintext
```

| Subcommand | Purpose |
|:-----------|:--------|
| `config-init [--force]` | Write the default instance `config.toml` (server auth + `[models.*]` provider cells) |
| `config init\|path\|show\|get\|set` | Config file utilities: `init [--force]` (same as `config-init`), `path`, `show` (template if absent), `get <key>`, `set <key> <value>` (dotted keys, comments kept) |
| `warmup` | Probe the `[models.embed]` cell when it is configured; otherwise pre-download the Fastretrieval-managed local ONNX embedding model so first use works offline |
| `token-hash` | Mint a `scrypt$` hash for `[server] token_hash` (shared-token auth) |
| `token-verify` | Verify a candidate token against a stored `scrypt$` hash |
| `encrypt` | Encrypt a stopped store in place with `MNEMO_ENCRYPTION_KEY`, after a plaintext backup; see [Encryption at rest](#encryption-at-rest) |
| `decrypt` | Decrypt an encrypted store in place, after a backup |

## Self-hosting (local HTTP instance)

Two ways to run the server for MCP clients on your machine.

### Dev: start with `uv` (no-auth, loopback only)

```bash
uv run n24q02m-mnemo               # binds 127.0.0.1:8000, auth = "no-auth" by default
```

`no-auth` refuses non-loopback binds, so this is localhost-only by construction —
fine for trying the server locally. The MCP endpoint is
`http://127.0.0.1:8000/mcp`. For a real config, bootstrap one and edit it:

```bash
uv run n24q02m-mnemo config-init   # writes ~/.n24q02m/mnemo/config.toml from the template
```

### Always-on: `docker compose` (token auth, loopback-published port)

`docker-compose.http.yml` is self-contained (builds the image, persists state
in the `mnemo-data` volume) and publishes only on loopback:

```bash
cp mnemo-config/config.example.toml mnemo-config/config.toml   # then edit:
#   auth = "token"; set token_hash per the comments at the top of the example
docker compose -f docker-compose.http.yml up --build -d
# MCP endpoint: http://127.0.0.1:8771/mcp   (override the host port: MNEMO_PORT=9000 ...)
```

Token setup (also documented in the example config):

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"     # 1. mint token
MNEMO_AUTH_TOKEN=<token> uv run n24q02m-mnemo token-hash              # 2. print scrypt$ hash
# 3. paste the hash into token_hash in mnemo-config/config.toml; give clients the token
```

For `auth = "multi"` (per-user namespaces) also mount `users.toml` — see the
commented line in `docker-compose.http.yml`.

#### Upgrading a volume from before v2.25.0

Images before v2.25.0 kept their data in `/data/.mnemo` inside the volume. The
current server reads `/data/.n24q02m/mnemo`, and copies `/data/.mnemo` there
once, the first time it resolves that directory and finds it missing. The
config bind mount would create that directory first (owned by root), so the
copy would be skipped and the server could not write there. The compose file
runs a one-shot `mnemo-migrate` service with only the volume mounted before
`mnemo` starts; on a fresh or already-migrated volume it does nothing.

If you run the image with plain `docker run`, do the same step once before
the first start that adds the config mount:

```bash
docker run --rm -v mnemo-data:/data --entrypoint n24q02m-mnemo <image> config path
```

### CLI consumer (no server needed)

The `mnemo` surface talks straight to the memory DB — handy for scripts and
agents:

```bash
mnemo capture --db ./mem.db "keep PyPI name n24q02m-mnemo; repo is mnemo" --tags decision --category decision
mnemo recall  --db ./mem.db "release ladder" --k 5
mnemo fetch   --db ./mem.db <memory_id>
```

Every subcommand prints a JSON envelope and takes `--db <path>`. See
[CLI](#cli) for the full surface (`reflect`, `standing-*`, …).

### Pointing an MCP client at the instance

Register the HTTP endpoint (Streamable HTTP transport):

- Claude Code: `claude mcp add --transport http mnemo http://127.0.0.1:8771/mcp`
- Any OpenAI-spec MCP client: server URL `http://127.0.0.1:8771/mcp`; with
  `auth = "token"` send the shared token as the Bearer credential.

### Config: local vs cloud, per task

Each task cell in `mnemo-config/config.toml` (`[models.embed]`, `rerank`,
`chat`, `jev_score`) is independent: `base_url + api_key + model`, OpenAI-spec
HTTP. Mix freely — e.g. cloud OpenRouter for `chat` while `embed`/`rerank`
point at a local OpenAI-spec server, or all cloud. Keys are host-only
(end users never see them) and may alternatively come from the
`HULL_<TASK>_API_KEY` env vars.

### Provider keys: rotation across several credentials

A cell's key is the seed of an ordered **credential pool** per provider
identity (`hull_core.credentials`, stored under `~/.n24q02m/mnemo/credentials.db`, keys
sealed at rest). Every provider call leases the highest-priority usable
credential, records the outcome, and rotates:

| Upstream | Action |
|---|---|
| `401` / `403` | disable that credential, use the next one |
| `429` | cool it down (`Retry-After` / `rate_limit_reset`, 1 s–1 h, default 60 s), use the next one |
| `5xx` | retry once on the same credential, then use the next one |
| anything else | re-raise; the credential is not blamed |
| pool empty / all blocked | one error naming the pool counts and the earliest retry, never a key |

- Add more keys through the library (`hull_core.credentials`), e.g.
  `CredentialStore(mnemo_config_dir() / "credentials.db").add_credential(...)`,
  or the `KeyPool`/`CredentialStore` API directly; a task cell with no
  `api_key` still works as long as its provider pool holds one.
- `provider = "openrouter"` (optional) selects a pool identity other than the
  one derived from `base_url`. `account = "<account-id>"` (optional) selects a
  named account's own pool — rotation never crosses accounts.
- A legacy key in `config.toml` or `HULL_<TASK>_API_KEY` is copied into the
  pool on startup **while the pool is empty** and keeps working untouched; the
  env var is never deleted and no key is ever logged.
- The cell always owns the model id: all four task cells may share one provider
  pool, so an entry contributes its key and endpoint, not a model override.

## Remote (HTTP mode)

mnemo speaks Streamable HTTP on a single `/mcp` endpoint — remote access is a
self-hosted instance on a reachable host, fronted by whatever TLS proxy you
choose (the server itself binds plain HTTP). Auth is configured in
`mnemo-config/config.toml` under `[server]`: `auth = "token"` (one shared
Bearer token) or `auth = "multi"` (per-user tokens + namespaces via
`users.toml`). `auth = "no-auth"` refuses non-loopback binds.

Public OCI image publication is discontinued. Existing historical registry tags remain untouched; new container deployments build from source
(`docker build --target http`) or use `docker-compose.http.yml`.

## Trust Model

mnemo is **TC-Local** (machine-bound): every storage artifact lives under
`~/.n24q02m/mnemo/` owned by your OS user, and provider keys are host-only config
(`config.toml` / `HULL_<TASK>_API_KEY`), never visible to MCP clients.

| `[server] auth` | Bind allowed | Storage | Who can read your data? |
|---|---|---|---|
| `no-auth` (default) | loopback only (non-loopback bind refused) | `~/.n24q02m/mnemo/memories.db` + `config.toml` | Only your OS user |
| `token` | any | same, one shared `default` namespace | Anyone holding the shared token |
| `multi` | any | per-namespace `~/.n24q02m/mnemo/subs/<ns>/memories.db` (via `users.toml`) | Each token holder sees only their own namespace |

## Sponsors & Commercial Support

This project is open source under the Apache-2.0 license and free to use. If it saves your team time, consider backing ongoing maintenance via [GitHub Sponsors](https://github.com/sponsors/n24q02m) ($5, $25, $100 monthly, or custom amount).

Need custom MCP integration, self-hosted hardening, or scoped commercial support ($199 setup, $399 custom MCP sprint, $100/mo advisory)? See [Sponsors & Support](https://docs.n24q02m.com/support/) or email [contact@n24q02m.com](mailto:contact@n24q02m.com).

## License

Apache-2.0 -- See [LICENSE](LICENSE).
