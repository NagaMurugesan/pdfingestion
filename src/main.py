import sys
import os
import yaml
import argparse
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, pandas_udf, PandasUDFType, udf, explode
from pyspark.sql.types import ArrayType, StringType, FloatType, StructType, StructField, TimestampType
import logging

# Ensure modules in src can be imported
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.database import VectorDBConnector
from src.processing import extract_text_from_pdf_bytes, chunk_text
from src.embeddings import EmbeddingGenerator

logger = logging.getLogger("PDFIngestion")
logging.basicConfig(level=logging.INFO)

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser(description='PDF Ingestion Spark Job')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    args = parser.parse_args()

    config = load_config(args.config)
    
    # Initialize Spark Session
    # Note: You might need to add --packages org.postgresql:postgresql:42.6.0,com.pgvector:pgvector-java:0.1.0 or similar to spark-submit
    # For local testing, we assume jars are handled or not needed if using pure python psycopg2 for writes
    spark = SparkSession.builder \
        .appName(config['app']['name']) \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .getOrCreate()

    db_connector = VectorDBConnector(config)
    
    # 1. Initialize DB (Create table if not exists)
    logger.info("Initializing database...")
    db_connector.init_db()

    # 2. Get existing files metadata from DB
    logger.info("Fetching existing file metadata...")
    existing_files = db_connector.get_existing_files() # {filename: last_modified_timestamp}
    logger.info(f"Found {len(existing_files)} existing files in DB.")

    # 3. List Source Files
    source_path = config['input']['source_path']
    logger.info(f"Scanning source path: {source_path}")
    
    # Read metadata only first
    # Spark's binaryFile reader with just path/modificationTime is efficient
    source_df = spark.read.format("binaryFile") \
        .option("pathGlobFilter", "*.pdf") \
        .option("recursiveFileLookup", "true") \
        .load(source_path)
    
    # Select only metadata for driver collection to avoid reading content eagerly
    source_files = source_df.select("path", "modificationTime", "length").collect()
    
    files_to_process = []
    files_to_delete = [] # Files that changed and need OLD entries deleted
    
    count_new = 0
    count_changed = 0
    count_skipped = 0
    
    for row in source_files:
        path = row['path']
        mod_time = row['modificationTime']
        filename = os.path.basename(path) # Assuming filename is unique identifier or used as key
        
        # In DB we store just filename or full path? 
        # Requirement: "Store the file name as well"
        # We will use filename as key for simplicity, but full path is safer if duplicates exist in different folders.
        # Let's use filename as per user request implied, but watch out for duplicates.
        # Ideally we'd store path. Let's assume we store filename but unique.
        
        if filename in existing_files:
            last_processed = existing_files[filename]
            # Compare timestamps
            # mod_time is datetime, last_processed is datetime
            if mod_time > last_processed:
                files_to_process.append(path)
                files_to_delete.append(filename)
                count_changed += 1
            else:
                count_skipped += 1
        else:
            files_to_process.append(path)
            count_new += 1
            
    logger.info(f"Incremental Scan Result: New={count_new}, Changed={count_changed}, Skipped={count_skipped}")

    if not files_to_process:
        logger.info("No new or changed files to process. Exiting.")
        spark.stop()
        return

    # 4. Handle Deletions for changed files
    if files_to_delete:
        logger.info(f"Deleting old records for {len(files_to_delete)} changed files...")
        db_connector.delete_files(files_to_delete)

    # 5. Process Files
    # Create DF from the list of paths to process
    # We can filter the source_df via join or filter. 
    # Since we have the paths, we can just load them specifically or filter source_df.
    # Filtering implies: col("path").isin(files_to_process).
    # For a large list, broadcast join or creating a new DF is better.
    
    paths_df = spark.createDataFrame([(p,) for p in files_to_process], ["path_to_keep"])
    
    # Reload binary files for just the subset
    # Optimization: Filter the already read dataframe if possible, but 'binaryFile' lazy loading means 
    # re-reading the specific paths is okay.
    # Actually, simpler: define a list of paths and use load(path_list) if list is not huge? 
    # path list can be long.
    # Better: Join source_df with paths_df
    
    work_df = source_df.join(paths_df, source_df.path == paths_df.path_to_keep, "inner").select(source_df.path, source_df.modificationTime, source_df.content)

    # UDFs
    # Text Extraction
    # Since extraction requires 'content' (binary), we use a standard UDF
    @udf(returnType=StringType())
    def extract_text_udf(content):
        return extract_text_from_pdf_bytes(content)

    # Chunking
    @udf(returnType=ArrayType(StringType()))
    def chunk_text_udf(text):
        chunk_size = config['processing'].get('chunk_size', 1000)
        chunk_overlap = config['processing'].get('chunk_overlap', 200)
        return chunk_text(text, chunk_size, chunk_overlap)
    
    logger.info("Extracting text and chunking...")
    # Transformations
    # 1. Extract Text
    df_text = work_df.withColumn("text", extract_text_udf(col("content")))
    
    # 2. Chunk Text
    df_chunks = df_text.select(
        col("path"),
        col("modificationTime"), 
        chunk_text_udf(col("text")).alias("chunks")
    )
    
    # 3. Explode Chunks
    # Result: filename, last_modified, chunk_index, chunk_content
    df_exploded = df_chunks.select(
        col("path"),
        col("modificationTime"),
        explode(col("chunks")).alias("chunk_content")
    )
    # We need an index for the chunk. We can use `posexplode` to get position
    from pyspark.sql.functions import posexplode
    df_exploded = df_chunks.select(
        col("path"),
        col("modificationTime"),
        posexplode(col("chunks")).alias("chunk_index", "chunk_content")
    )

    # 6. Generate Embeddings (MapPartitions)
    # We need to process chunks and add embeddings.
    # We can use mapPartitions to batch process.
    
    model_name = config['embedding']['model_name']
    batch_size = config['embedding']['batch_size']
    device = config['embedding']['device']

    def compute_embeddings_partition(iterator):
        # Iterator of Row(path, modificationTime, chunk_index, chunk_content)
        # We need to buffer batches, generate embeddings, and yield results
        
        # Load model instance (cached via Singleton class)
        # However, we are inside a worker here. we need to import inside or ensure serializability.
        from src.embeddings import EmbeddingGenerator
        
        batch_rows = []
        batch_texts = []
        
        for row in iterator:
            batch_rows.append(row)
            batch_texts.append(row.chunk_content)
            
            if len(batch_rows) >= batch_size:
                embeddings = EmbeddingGenerator.generate_embeddings_batch(
                    batch_texts, model_name, batch_size, device
                )
                
                for i, embedding in enumerate(embeddings):
                    original_row = batch_rows[i]
                    # Yield tuple compatible with DB schema
                    # filename, chunk_index, content, embedding, last_modified
                    yield (
                        os.path.basename(original_row.path), 
                        original_row.chunk_index,
                        original_row.chunk_content,
                        embedding,
                        original_row.modificationTime
                    )
                
                batch_rows = []
                batch_texts = []
        
        # Process remaining
        if batch_rows:
            embeddings = EmbeddingGenerator.generate_embeddings_batch(
                batch_texts, model_name, batch_size, device
            )
            for i, embedding in enumerate(embeddings):
                original_row = batch_rows[i]
                yield (
                    os.path.basename(original_row.path), 
                    original_row.chunk_index,
                    original_row.chunk_content,
                    embedding,
                    original_row.modificationTime
                )

    # Result RDD
    final_rdd = df_exploded.rdd.mapPartitions(compute_embeddings_partition)

    # 7. Write to DB
    logger.info("Writing embeddings to Database...")
    
    # Capture db config for closure
    db_config_closure = config['database']
    
    def write_partition(iterator):
        VectorDBConnector.write_batch(iterator, db_config_closure)
        
    final_rdd.foreachPartition(write_partition)
    
    logger.info("Job completed successfully.")
    spark.stop()

if __name__ == "__main__":
    main()
