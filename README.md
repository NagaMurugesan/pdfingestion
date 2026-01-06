# Spark PDF Ingestion Job

This project implements a scalable PySpark job to ingest, chunk, and embed PDF files into a PostgreSQL Vector database.

## Prerequisites

1.  **Python 3.8+**
2.  **Apache Spark 3.4+** (with Hadoop support)
3.  **PostgreSQL 15+** with `pgvector` extension.
4.  **Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Setup

1.  **Database**:
    Ensure Postgres is running and creating the database (e.g. `vectordb`).
    The job will automatically create the table `pdf_embeddings` and enable the `vector` extension if the user has correct permissions.

2.  **Configuration**:
    Edit `config.yaml` to set your:
    -   `input.source_path`: Directory containing PDFs.
    -   `database`: Connection credentials.
    -   `embedding.model_name`: HuggingFace model name (default: `sentence-transformers/all-MiniLM-L6-v2`)

## Running the Job

Execute the job using `spark-submit`. You need to include the `pgvector` JARs or ensure `psycopg2` is used purely (the current implementation uses `psycopg2` for writes, so no special Spark JARs are strictly required for writing, but `recursiveFileLookup` might depend on Hadoop version).

```bash
python src/main.py --config config.yaml
```

*Note: For a real cluster, use `spark-submit`:*
```bash
spark-submit \
    --master local[*] \
    --py-files src.zip \
    src/main.py --config config.yaml
```

## Features

-   **Incremental Loading**:
    -   The job compares file modification timestamps against the DB.
    -   **New files** are added.
    -   **Modified files** (newer timestamp) trigger deletion of old chunks and insertion of new ones.
    -   **Unchanged files** are skipped.
-   **Parallel Processing**:
    -   Uses Spark `mapPartitions` to efficiently load large embedding models (Singleton pattern) once per executor task.
-   **Configurable**:
    -   Easily switch embedding models or change chunk sizes via `config.yaml`.
