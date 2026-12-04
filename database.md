# Database setup

Database: PostgreSQL with the pgvector extension.

## Enable pgvector

Executed in the project database:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

## Verify the extension

```sql
SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';
```

The query returns the extension name and installed version if pgvector is enabled in the current database.

## Embedding model

We'll use OpenAI's `text-embedding-3-small`.

| Property | Value |
| --- | --- |
| Model | `text-embedding-3-small` |
| Dimensions | 1536 |
| Maximum input | 8191 tokens |
| API | OpenAI Embeddings API |

## chunking: 

chunk_size=500, chunk_overlap=75

## Vector store queries

The queries below are used by `app/services/vector_store.py`. Connections use `settings.DATABASE_URL`.

### Create the document chunks table

`create_tables()` enables the vector extension, then creates this table:

```sql
CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    source TEXT NOT NULL,
    page INTEGER,
    chunk_index INTEGER NOT NULL,
    embedding VECTOR(1536) NOT NULL,
    embedding_model VARCHAR(100) NOT NULL,
    metadata JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

Each row stores a chunk's text, source, page, position, embedding, model name, and metadata. The embedding column requires 1536 dimensions.

### Add the chunk configuration column

```sql
ALTER TABLE document_chunks
ADD COLUMN IF NOT EXISTS chunk_config VARCHAR(50);
```

### Insert chunks and embeddings

`add_chunks()` runs this parameterized query using `executemany()`:

```sql
INSERT INTO document_chunks
(content, source, page, chunk_index,
 embedding, embedding_model, metadata, config_chunk)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
```

Parameters are passed in column order. Source, page, and chunk index come from the chunk's metadata; the complete metadata is stored as JSONB. Embeddings are passed as `Vector` values.

The method requires matching numbers of chunks and embeddings and returns the number of inserted chunks. An empty batch returns `0`.

### Search for similar chunks

`search()` retrieves the closest chunks to a query embedding, with `top_k=5` by default:

```sql
SELECT
    id,
    content,
    source,
    page,
    chunk_index,
    embedding_model,
    1 - (embedding <=> %s) AS similarity
FROM document_chunks
ORDER BY embedding <=> %s
LIMIT %s
```

The parameters are the query embedding twice, followed by `top_k`. The `<=>` operator measures cosine distance; ordering by ascending distance returns the closest matches first. The returned `similarity` is `1 - cosine distance`, so higher values indicate closer matches.

The `%s` placeholders are bound by psycopg; these insert and search queries are intended to run through the Python service.

## Parent documents

### Create the parent documents table

```sql
CREATE TABLE document_parents (
    id BIGSERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    source VARCHAR(255) NOT NULL,
    page INTEGER,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### Link chunks to parent documents

```sql
ALTER TABLE document_chunks
ADD COLUMN parent_id BIGINT
REFERENCES document_parents(id)
ON DELETE CASCADE;
```

The `parent_id` column links a chunk to its parent document. Deleting a parent also deletes its linked chunks.
