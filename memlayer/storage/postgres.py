import json
import math
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class PostgresStorage:
    """
    A vector storage backend using Postgres, for example the managed
    Postgres that comes with a Floo app.

    This is a drop-in replacement for ChromaStorage: it implements the
    same methods with the same arguments and return shapes, so the
    services and wrappers that talk to ChromaStorage work unchanged.

    Embeddings are stored as JSONB and cosine similarity is computed
    exactly over the requesting user's active memories, so no Postgres
    extension (such as pgvector) is required. That keeps the backend
    usable on any managed Postgres, at the cost of a linear scan per
    search; it suits small to medium memory stores.

    Requires the optional ``psycopg`` package::

        pip install "psycopg[binary]"

    Args:
        connection_string: Postgres connection string, e.g. the
            ``DATABASE_URL`` of a Floo app. Falls back to the
            ``DATABASE_URL`` environment variable.
        dimension: Embedding dimension, matching the embedding model.
            Memories of different dimensions live in separate tables,
            mirroring ChromaStorage's per-dimension collections.
        connection: An existing DB-API connection to reuse instead of
            opening a new one (mainly for tests).
    """

    def __init__(
        self,
        connection_string: Optional[str] = None,
        dimension: int = 1536,
        connection=None,
    ):
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        self.dimension = dimension
        # dimension is a validated int, so interpolating it is safe.
        self.table = f"memlayer_memories_dim_{dimension}"

        if connection is not None:
            self.connection = connection
        else:
            connection_string = connection_string or os.getenv("DATABASE_URL")
            if not connection_string:
                raise ValueError(
                    "PostgresStorage needs a connection string: pass "
                    "connection_string=... or set DATABASE_URL (for a Floo "
                    "app, use its managed Postgres DATABASE_URL)."
                )
            try:
                import psycopg
            except ImportError as exc:
                raise ImportError(
                    "PostgresStorage requires psycopg. "
                    'Install it with: pip install "psycopg[binary]"'
                ) from exc
            self.connection = psycopg.connect(connection_string)

        self._create_table()
        print(f"Memlayer (Postgres) initialized, table {self.table}, dimension {dimension}")

    def _create_table(self):
        with self.connection.cursor() as cursor:
            cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    embedding JSONB NOT NULL,
                    metadata JSONB NOT NULL
                )
                """
            )
            cursor.execute(
                f"CREATE INDEX IF NOT EXISTS {self.table}_user_status_idx "
                f"ON {self.table} (user_id, status)"
            )
        self.connection.commit()

    def add_memory(self, content: str, embedding: List[float], user_id: str = "default_user", metadata: Dict = None):
        """Adds a new memory with initial lifecycle metadata."""
        if len(embedding) != self.dimension:
            raise ValueError(
                f"Embedding dimension {len(embedding)} does not match "
                f"storage dimension {self.dimension}"
            )
        base_attrs = {
            "user_id": user_id,
            "timestamp": time.time(),
            "content": content,
            "status": "active",
            "access_count": 0,
            "last_accessed_timestamp": time.time(),
            "importance_score": 0.5,
        }
        base_attrs.update(metadata or {})
        base_attrs = {k: v for k, v in base_attrs.items() if v is not None}

        memory_id = f"mem_{uuid.uuid4().hex}"
        with self.connection.cursor() as cursor:
            cursor.execute(
                f"INSERT INTO {self.table} (id, user_id, status, embedding, metadata) "
                "VALUES (%s, %s, %s, %s, %s)",
                (
                    memory_id,
                    user_id,
                    base_attrs.get("status", "active"),
                    json.dumps([float(x) for x in embedding]),
                    json.dumps(base_attrs, default=str),
                ),
            )
        self.connection.commit()

    def search_memories(self, query_embedding: List[float], user_id: str = "default_user", top_k: int = 5) -> List[Dict[str, Any]]:
        """Searches only for 'active' memories, by cosine similarity."""
        with self.connection.cursor() as cursor:
            cursor.execute(
                f"SELECT id, embedding, metadata FROM {self.table} "
                "WHERE user_id = %s AND status = 'active'",
                (user_id,),
            )
            rows = cursor.fetchall()

        memories = []
        for memory_id, embedding, metadata in rows:
            if isinstance(embedding, str):
                embedding = json.loads(embedding)
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            memories.append({
                "id": memory_id,
                "content": metadata.get("content", ""),
                "timestamp": datetime.fromtimestamp(metadata.get("timestamp", 0), tz=timezone.utc),
                "metadata": metadata,
                "score": self._cosine_similarity(query_embedding, embedding),
            })

        memories.sort(key=lambda memory: memory["score"], reverse=True)
        return memories[:top_k]

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def close(self):
        """Close the Postgres connection."""
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def track_memory_access(self, memory_ids: List[str]):
        """Increments access count and updates timestamp for given memory IDs."""
        if not memory_ids:
            return
        with self.connection.cursor() as cursor:
            cursor.execute(
                f"""
                UPDATE {self.table}
                SET metadata = jsonb_set(
                        jsonb_set(metadata, '{{access_count}}',
                                  to_jsonb(COALESCE((metadata->>'access_count')::int, 0) + 1)),
                        '{{last_accessed_timestamp}}', to_jsonb(%s::double precision))
                WHERE id = ANY(%s)
                """,
                (time.time(), list(memory_ids)),
            )
        self.connection.commit()

    def get_all_memories_for_curation(self) -> List[Dict]:
        """Returns all memories with their lifecycle metadata."""
        with self.connection.cursor() as cursor:
            cursor.execute(f"SELECT id, metadata FROM {self.table}")
            rows = cursor.fetchall()
        memories = []
        for memory_id, metadata in rows:
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            memory_data = dict(metadata)
            memory_data["id"] = memory_id
            memories.append(memory_data)
        return memories

    def update_memory_status(self, memory_id: str, new_status: str):
        """Updates the status of a memory (e.g., to 'archived')."""
        with self.connection.cursor() as cursor:
            cursor.execute(
                f"UPDATE {self.table} SET status = %s, "
                "metadata = jsonb_set(metadata, '{status}', to_jsonb(%s::text)) "
                "WHERE id = %s",
                (new_status, new_status, memory_id),
            )
        self.connection.commit()

    def delete_memory(self, memory_id: str):
        """Permanently deletes a memory."""
        with self.connection.cursor() as cursor:
            cursor.execute(f"DELETE FROM {self.table} WHERE id = %s", (memory_id,))
        self.connection.commit()
