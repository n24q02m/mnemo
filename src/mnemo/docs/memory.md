# Memory Tool - Full Documentation

> **[DEPRECATED — use the granular tools (add_memory, search_memory, ...) instead; this composite tool will be removed in a future release]**
> This composite `memory` dispatcher is kept for backward compatibility only. Prefer the specialized single-purpose tools -- `add_memory`, `search_memory`, `list_memories`, `update_memory`, `delete_memory`, `export_memories`, `import_memories`, `memory_stats`, `restore_memory`, `archived_memories`, `consolidate_memories` -- which map 1:1 to the actions documented below. Actions with no granular equivalent yet (`capture`, `archive_now`, `as_of`, `compress`, `entity_search`, `entity_graph`, `history`) remain available only through this tool for now.

## Overview

The `memory` tool manages persistent AI memories with hybrid search (text + semantic).
Memories survive across sessions and projects in a local SQLite store; backup
across machines = rclone outside the server.

## Actions (current)

The active action surface is: `add`, `capture`, `search`, `list`, `as_of`,
`update`, `delete`, `export`, `import`, `stats`, `restore`, `archived`,
`archive_now`, `consolidate`, `compress`, `entity_search`, `entity_graph`,
`history`.
The `capture` action records a typed memory with an explicit
`context_type` (one of `conversation` / `fact` / `preference` / `skill` /
`task` / `decision`), runs embedding-based duplicate detection before
storing, and (when an LLM provider is configured) applies compression and
importance scoring on the way in. It is available now; see the
[`capture`](#capture---record-a-typed-memory) reference below.

## Action reference

### `add` - Save a new memory

Save facts, preferences, decisions, code patterns, project context.

**Parameters:**
- `content` (required): The memory content to save
- `category` (optional): Organize by category (default: "general")
- `tags` (optional): List of tags for filtering

**Categories (recommended):**
- `preference` - User preferences, settings, workflow choices
- `decision` - Architecture decisions, trade-offs, rationale
- `fact` - Facts about the user, project, or environment
- `pattern` - Code patterns, idioms, conventions the user prefers
- `context` - Project context, goals, constraints
- `general` - Everything else

**Example:**
```json
{"action": "add", "content": "User prefers Polars over Pandas for DataFrames", "category": "preference", "tags": ["python", "dataframes"]}
```

### `capture` - Record a typed memory

Like `add`, but tags the memory with an explicit `context_type` and runs
embedding-based duplicate detection before storing. When an LLM provider is
configured, the captured text is compressed and importance-scored on the way
in; without a provider it stores verbatim.

**Parameters:**
- `text` (required): The memory content to capture
- `context_type` (optional): One of `conversation` (default), `fact`,
  `preference`, `skill`, `task`, `decision`
- `category` (optional): Organize by category (default: "general")
- `tags` (optional): List of tags for filtering
- `source` (optional): Origin label for the memory
- `importance` (optional): Explicit importance score (0.0-1.0); otherwise
  LLM-scored when a provider is available

**Returns:**
- `status`: `"captured"` or `"deduplicated"`
- `id`: ID of the stored (or matched duplicate) memory
- `context_type`: Resolved context type
- `deduplicated`: Whether an existing near-duplicate was matched instead
- `semantic`: Whether a semantic embedding was attached

**Example:**
```json
{"action": "capture", "text": "User prefers dark mode", "context_type": "preference"}
```

### `search` - Find relevant memories

Hybrid search combining full-text and semantic similarity.

**Parameters:**
- `query` (required): Search query
- `category` (optional): Filter by category
- `tags` (optional): Filter by tags (any match)
- `limit` (optional): Max results (default: 5)

**Search behavior:**
- FTS5 full-text search (always active, works offline)
- Semantic vector search (when embedding model is configured)
- Results scored by: text relevance + semantic similarity + recency + access frequency
- Access count is incremented for returned results
- Each response reports `semantic`, `reranked`, and a `reranker` object with
  the selected `backend`, public model identity, and fallback outcome.

**Example:**
```json
{"action": "search", "query": "dataframe library preference"}
```

### `list` - Browse memories

List memories with optional filtering, ordered by most recently updated.

**Parameters:**
- `category` (optional): Filter by category
- `limit` (optional): Max results (default: 5)

**Example:**
```json
{"action": "list", "category": "decision", "limit": 10}
```

### `update` - Modify an existing memory

Update content, category, or tags of a memory.

**Parameters:**
- `memory_id` (required): ID of the memory to update
- `content` (optional): New content
- `category` (optional): New category
- `tags` (optional): New tags

**Example:**
```json
{"action": "update", "memory_id": "abc123", "content": "Updated preference: Polars > Pandas > DuckDB"}
```

### `delete` - Remove a memory

**Parameters:**
- `memory_id` (required): ID of the memory to delete

**Example:**
```json
{"action": "delete", "memory_id": "abc123"}
```

### `export` - Export all memories as JSONL

Returns all memories as a JSONL string for backup or migration.

**Parameters:** None

### `import` - Import memories from JSONL

Import memories from JSONL string, list of objects, or single object.

**Parameters:**
- `data` (required): JSONL string, list of objects, or single object
- `mode` (optional): "merge" (skip existing, default) or "replace" (clear + import)

### `stats` - Get database statistics

Returns total count, categories breakdown, last update time, whether vector
search is enabled, the database path (left out for callers of a multi-user
server, `auth = "multi"`), and the embedding model and dimensions.

**Parameters:** None

### `restore` - Restore an archived memory

Restore a previously archived memory back to active status. Restore resets
the row's age, so the next archive sweep does not archive it again.

**Parameters:**
- `memory_id` (required): ID of the archived memory to restore

**Example:**
```json
{"action": "restore", "memory_id": "abc123"}
```

### `archived` - List archived memories

Browse memories that have been auto-archived (old + low importance).

**Parameters:**
- `limit` (optional): Max results (default: 5)

**Example:**
```json
{"action": "archived", "limit": 10}
```

### `consolidate` - Summarize related memories

Uses LLM to summarize multiple memories in a category into a single consolidated text.
Requires the `[models.chat]` provider cell. Returns a summary for review — does not
automatically modify memories.

**Parameters:**
- `category` (required): Category to consolidate

**Example:**
```json
{"action": "consolidate", "category": "decision"}
```

## Intelligence Features

### Knowledge Graph
When the `[models.chat]` provider cell is configured, adding or updating a memory automatically:
- Extracts entities (person, project, tool, concept, org, location, event)
- Identifies relations (uses, works_on, related_to, depends_on, created_by, part_of)
- Links entities to memories for graph-boosted search results

### Importance Scoring
Each memory is scored 0.0-1.0 by an LLM (the `[models.jev_score]` provider cell)
based on its value for future recall. Defaults to 0.5 when that cell is not
configured. Used by auto-archive to identify low-value memories.

### Duplicate Detection
Before adding a memory, the system checks for semantic duplicates:
- At/above `DEDUP_THRESHOLD` (default 0.92): the capture is rejected and the
  existing memory_id is returned (`status="deduplicated"`)

### Auto-Archive
A background sweep soft-archives old, low-importance rows:
`score = recency_factor * (1 - importance)`; rows scoring above the archive
line move out of default search results (never deleted). The sweep runs every
`ARCHIVE_TRIGGER_EVERY` captures (default 100) and can be triggered manually
with `memory(action="archive_now")`. Use `restore` to recover archived rows.

### Reranking
Search results are reranked using a cross-encoder model for improved precision.
A configured `[models.rerank]` provider cell (OpenRouter pre-wired default) is
used when its startup probe passes. An unconfigured cell selects the local
Fastretrieval Qwen3 model; a configured cell that fails its probe falls back to
the local model with a logged warning, unless `DISABLE_LOCAL_RERANK` is set.

## Proactive Memory Guidelines

The AI SHOULD proactively save memories when it detects:
- User states a preference or choice
- A technical decision is made with rationale
- User corrects the AI (save the correction)
- Project-specific conventions are established
- Recurring patterns or workflows emerge
- Important facts about the environment are discovered

The AI SHOULD search memories:
- At the start of new conversations (recall context)
- When making recommendations (check past preferences)
- Before suggesting alternatives (check past decisions)
- When the user references something discussed before
