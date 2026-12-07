"""Phase 3 entity resolution: cross-memory dedup via embedding + name match.

When the LLM extracts the same real-world entity twice (e.g. "FastAPI" and
"Fast API", "K8s" and "Kubernetes") under different name strings, the
naive ``upsert_entities`` path stores both as distinct rows because the
unique index keys on ``(name, entity_type)``. Entity resolution closes
this gap by:

1. Looking up an embedding for the candidate name (via the configured
   embedding backend; gracefully skips when the backend is not ready).
2. Querying ``memory_entities_vec`` for an existing entity within the
   ``TEMPORAL_ENTITY_RESOLUTION_THRESHOLD`` cosine band (default 0.85).
3. If a match exists -> return its id (no new row); else INSERT the new
   entity AND its embedding into ``memory_entities`` + ``memory_entities_vec``.

When ``memory_entities_vec`` is unavailable (sqlite-vec extension absent
in the migration runner or embedding backend not initialised) the function
falls back to plain name + entity_type lookup so callers remain
deterministic.
"""

from __future__ import annotations

import math
import os
import struct
import uuid
from datetime import UTC, datetime

from loguru import logger

_DEFAULT_THRESHOLD: float = 0.85
# Reject all-zero / sub-1e-12-norm embeddings so broken backends cannot corrupt
# cosine KNN lookups with bogus unit-distance rows.
_MIN_EMBEDDING_NORM_SQ: float = 1e-24
# Fallback when EMBEDDING_DIMS is unset (0). Kept as a module constant so the
# serializer has a default; the active value is resolved via _resolve_dims().
_DEFAULT_EMBEDDING_DIMS: int = 768


def _is_valid_embedding(vec: list[float] | None) -> bool:
    """Return True when ``vec`` is non-empty, finite, and has non-zero norm."""
    if not vec:
        return False
    norm_sq = 0.0
    for x in vec:
        if not math.isfinite(x):
            return False
        norm_sq += x * x
    return norm_sq > _MIN_EMBEDDING_NORM_SQ


def _resolve_dims() -> int:
    """Resolve the active embedding dimension.

    Uses the configured ``EMBEDDING_DIMS`` (0 = auto) so a custom-dim BYO model
    stays consistent with the ``memories_vec`` / ``memory_entities_vec`` schema.
    Falls back to :data:`_DEFAULT_EMBEDDING_DIMS` when unset or unresolvable.
    """
    try:
        from mnemo.config import settings

        dims = settings.resolve_embedding_dims()
    except Exception:
        dims = 0
    return dims if dims > 0 else _DEFAULT_EMBEDDING_DIMS


def _resolve_threshold() -> float:
    raw = os.environ.get("TEMPORAL_ENTITY_RESOLUTION_THRESHOLD", "")
    if raw.strip():
        try:
            value = float(raw)
        except ValueError:
            logger.warning(
                f"temporal.resolve: TEMPORAL_ENTITY_RESOLUTION_THRESHOLD={raw!r} "
                f"is not a float; using {_DEFAULT_THRESHOLD}"
            )
            return _DEFAULT_THRESHOLD
        return max(0.0, min(1.0, value))

    try:
        from mnemo.config import settings

        value = float(settings.temporal_entity_resolution_threshold)
    except Exception:
        return _DEFAULT_THRESHOLD
    return max(0.0, min(1.0, value))


def _serialize(vec: list[float]) -> bytes:
    dims = _resolve_dims()
    n = min(len(vec), dims)
    if n < dims:
        vec = vec + [0.0] * (dims - n)
    else:
        vec = vec[:dims]
    return struct.Struct(f"{dims}f").pack(*vec)


def _vec_table_exists(conn) -> bool:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='memory_entities_vec'"
    ).fetchone()
    return row is not None


def find_similar_entity(
    conn,
    name: str,
    entity_type: str,
    embedding: list[float] | None,
    threshold: float | None = None,
) -> str | None:
    """Return the id of an existing entity that matches ``name`` semantically.

    Two-stage match:

    1. **Exact name + type** -- the canonical Phase 1 lookup. This covers
       100% of replays of the same string and is cheap.
    2. **Embedding cosine** -- when ``embedding`` is provided AND
       ``memory_entities_vec`` exists, query the top-1 nearest neighbour
       and accept it when ``cosine_similarity >= threshold``.
       Cosine similarity is computed as ``1 - (vec_distance / 2)`` since
       sqlite-vec returns squared L2 on normalised vectors.

    Returns ``None`` when no acceptable match exists (caller should
    INSERT a new row).
    """
    threshold = threshold if threshold is not None else _resolve_threshold()

    # Stage 1: exact name + type (cheap, deterministic).
    row = conn.execute(
        "SELECT id FROM memory_entities WHERE name = ? AND entity_type = ?",
        (name, entity_type),
    ).fetchone()
    if row is not None:
        return row[0] if not hasattr(row, "keys") else row["id"]

    # Stage 2: embedding KNN.
    if embedding is None:
        return None
    if not _is_valid_embedding(embedding):
        logger.warning(
            "temporal.resolve: ignoring degenerate (zero/non-finite/empty) "
            "embedding during entity lookup"
        )
        return None
    if not _vec_table_exists(conn):
        return None

    try:  # pragma: no cover - requires sqlite-vec; macOS sqlite3 lacks loadable ext
        rows = conn.execute(
            "SELECT v.rowid, v.distance FROM memory_entities_vec v "
            "WHERE v.embedding MATCH ? AND k = 1 "
            "ORDER BY v.distance",
            (_serialize(embedding),),
        ).fetchall()
    except Exception as e:  # pragma: no cover
        logger.debug(f"temporal.resolve: vec KNN failed (non-blocking): {e}")
        return None

    if not rows:  # pragma: no cover
        return None
    rowid = (
        rows[0][0] if not hasattr(rows[0], "keys") else rows[0]["rowid"]
    )  # pragma: no cover
    distance = (
        rows[0][1] if not hasattr(rows[0], "keys") else rows[0]["distance"]
    )  # pragma: no cover
    similarity = max(0.0, 1.0 - float(distance) / 2.0)  # pragma: no cover
    if similarity < threshold:  # pragma: no cover
        return None

    ent_row = conn.execute(  # pragma: no cover
        "SELECT id FROM memory_entities WHERE rowid = ?", (rowid,)
    ).fetchone()
    if ent_row is None:  # pragma: no cover
        return None
    return (
        ent_row[0] if not hasattr(ent_row, "keys") else ent_row["id"]
    )  # pragma: no cover


def insert_entity_with_embedding(
    conn,
    name: str,
    entity_type: str,
    embedding: list[float] | None,
) -> str:
    """INSERT a new entity row + parallel embedding row.

    Returns the new entity id.
    """
    new_id = str(uuid.uuid4())
    now = datetime.now(UTC).isoformat()
    conn.execute(
        "INSERT INTO memory_entities (id, name, entity_type, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(name, entity_type) DO UPDATE SET updated_at = excluded.updated_at",
        (new_id, name, entity_type, now, now),
    )
    # Re-fetch in case ON CONFLICT picked the existing row's id.
    actual = conn.execute(
        "SELECT id FROM memory_entities WHERE name = ? AND entity_type = ?",
        (name, entity_type),
    ).fetchone()
    actual_id = actual[0] if actual and not hasattr(actual, "keys") else actual["id"]

    # Parallel embedding row when vec table is present.
    if embedding is not None and not _is_valid_embedding(embedding):
        logger.warning(
            "temporal.resolve: skipping degenerate (zero/non-finite/empty) "
            "embedding insert into memory_entities_vec"
        )
    elif embedding is not None and _vec_table_exists(
        conn
    ):  # pragma: no cover - vec ext
        try:
            ent_rowid = conn.execute(
                "SELECT rowid FROM memory_entities WHERE id = ?",
                (actual_id,),
            ).fetchone()
            if ent_rowid is not None:
                row_pk = (
                    ent_rowid[0]
                    if not hasattr(ent_rowid, "keys")
                    else ent_rowid["rowid"]
                )
                conn.execute(
                    "DELETE FROM memory_entities_vec WHERE rowid = ?", (row_pk,)
                )
                conn.execute(
                    "INSERT INTO memory_entities_vec (rowid, embedding) VALUES (?, ?)",
                    (row_pk, _serialize(embedding)),
                )
        except Exception as e:
            logger.debug(
                f"temporal.resolve: embedding insert failed (non-blocking): {e}"
            )

    conn.commit()
    return actual_id


def resolve_entity(
    conn,
    name: str,
    entity_type: str,
    embedding: list[float] | None = None,
    threshold: float | None = None,
) -> str:
    """Return id of canonical entity for (name, type, embedding).

    Two-stage flow: try :func:`find_similar_entity`; on miss, INSERT via
    :func:`insert_entity_with_embedding`. The function is idempotent for
    repeated identical inputs (Stage 1 hits exact name on every replay).
    """
    existing = find_similar_entity(conn, name, entity_type, embedding, threshold)
    if existing is not None:
        return existing
    return insert_entity_with_embedding(conn, name, entity_type, embedding)


def link_entities_with_fastretrieval(
    conn,
    entities: list[dict[str, str]],
    embed_fn=None,
    *,
    threshold: float | None = None,
) -> list[dict[str, str]]:
    """Resolve and link a batch of entities, optionally using a fastretrieval embedder.

    Falls back to deterministic lexical similarity (normalized lowercase + token overlap)
    when ``embed_fn`` is None or offline, so local entity linking always works.
    """
    resolved: list[dict[str, str]] = []
    for ent in entities:
        name = (ent.get("name") or "").strip()
        if not name:
            continue
        etype = (ent.get("type") or "concept").strip().lower()
        vec = None
        if embed_fn is not None:
            try:
                vec = embed_fn(name)
            except Exception as exc:
                logger.debug(f"temporal.resolve: embed_fn skipped for {name!r}: {exc}")
        eid = find_similar_entity(conn, name, etype, vec, threshold=threshold)
        if eid is None:
            # Deterministic normalized alias match (case/spacing insensitive).
            norm = "".join(name.lower().split())
            rows = conn.execute(
                "SELECT id, name FROM memory_entities WHERE entity_type = ?",
                (etype,),
            ).fetchall()
            for r in rows:
                r_id = r[0] if not hasattr(r, "keys") else r["id"]
                r_name = r[1] if not hasattr(r, "keys") else r["name"]
                if "".join(str(r_name).lower().split()) == norm:
                    eid = r_id
                    break
        if eid is None:
            eid = insert_entity_with_embedding(conn, name, etype, vec)
        resolved.append({"id": eid, "name": name, "entity_type": etype})
    return resolved


def entity_evolution(
    conn,
    entity_query: str,
    *,
    subject: str | None = None,
    limit: int = 50,
) -> dict:
    """Return entity matches, linked relations, and chronological memory evolution."""
    pat = f"%{entity_query.strip()}%"
    entities = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM memory_entities WHERE name LIKE ? LIMIT 20",
            (pat,),
        ).fetchall()
    ]

    if not entities:
        return {"query": entity_query, "entities": [], "relations": [], "timeline": []}

    ent_ids = [e["id"] for e in entities]
    placeholders = ",".join("?" for _ in ent_ids)
    relations = [
        dict(r)
        for r in conn.execute(
            f"SELECT * FROM memory_edges WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})",
            ent_ids + ent_ids,
        ).fetchall()
    ]
    mem_sql = (
        "SELECT DISTINCT m.* FROM memories m "
        "JOIN memory_entity_links l ON l.memory_id = m.id "
        f"WHERE l.entity_id IN ({placeholders}) "
    )
    mem_params: list = list(ent_ids)
    if subject is not None:
        mem_sql += "AND m.subject = ? "
        mem_params.append(subject)
    mem_sql += "ORDER BY COALESCE(m.valid_from, m.created_at) ASC LIMIT ?"
    mem_params.append(max(1, min(limit, 100)))
    timeline = [dict(r) for r in conn.execute(mem_sql, mem_params).fetchall()]
    return {
        "query": entity_query,
        "entities": entities,
        "relations": relations,
        "timeline": timeline,
    }
