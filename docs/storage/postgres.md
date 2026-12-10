# Postgres on Floo (Vector Storage)

Use Postgres instead of the embedded ChromaDB store when memories need to
live in a managed database that outlives the local filesystem, for example
the managed Postgres that comes with a [Floo](https://getfloo.com) app.
Floo runs production web apps for agents with managed Postgres, auth,
scheduled jobs, and storage, so a Memlayer app deployed on Floo can keep its
memories in the same Postgres as the rest of the app.

Setup
-----
- Install the optional driver: `pip install "psycopg[binary]"`
- Create a Floo app with Postgres and copy its `DATABASE_URL`, or use any
  other Postgres connection string.

Usage
-----
Pass `database_url` to `Memory`; everything else works as before:

```python
import os
from memlayer import Memory

memory = Memory(
    user_id="demo_user",
    database_url=os.environ["DATABASE_URL"],  # Floo managed Postgres
)
client = memory.wrap(openai_client)
```

`PostgresStorage` in `memlayer/storage/postgres.py` can also be used
directly. It is a drop-in replacement for `ChromaStorage` with the same
methods (`add_memory`, `search_memories`, `track_memory_access`,
`get_all_memories_for_curation`, `update_memory_status`, `delete_memory`,
`close`) and the same return shapes. Without a connection string argument
it reads the `DATABASE_URL` environment variable.

Notes and gotchas
-----------------
- No Postgres extension is required: embeddings are stored as JSONB and
  cosine similarity is computed exactly over the requesting user's active
  memories. That is a linear scan per search, which suits small to medium
  memory stores; very large stores will want an indexed vector type.
- Memories are kept in a table named `memlayer_memories_dim_<dimension>`,
  mirroring ChromaDB's per-dimension collections, created automatically on
  first use. Switching embedding models does not mix dimensions.
- Only vector storage moves to Postgres. The knowledge graph still uses
  NetworkX under `storage_path`, so keep that path on durable storage if
  you rely on graph memory.
- Metadata is stored as JSONB, so values must be JSON-serializable;
  `None` values are dropped, matching the ChromaDB backend.
- Backup and restore are whatever your Postgres provider gives you; on
  Floo that is the managed database, with nothing extra to copy.

» See also: `docs/storage/chroma.md`
