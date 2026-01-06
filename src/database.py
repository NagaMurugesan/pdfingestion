import psycopg2
from psycopg2.extras import execute_values
from pgvector.psycopg2 import register_vector
import logging
import time

logger = logging.getLogger(__name__)

class VectorDBConnector:
    def __init__(self, config):
        self.config = config['database']
        self.conn_params = {
            "host": self.config['host'],
            "port": self.config['port'],
            "database": self.config['dbname'],
            "user": self.config['user'],
            "password": self.config['password']
        }
        self.table_name = self.config['table_name']

    def get_connection(self):
        try:
            conn = psycopg2.connect(**self.conn_params)
            register_vector(conn)
            return conn
        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")
            raise

    def init_db(self):
        """Creates the table and vector extension if not exists."""
        conn = self.get_connection()
        cur = conn.cursor()
        try:
            # Enable pgvector extension
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            
            # Create table
            # We assume a 384 dim vector for 'all-MiniLM-L6-v2', but this should ideally be dynamic
            # For now we use a generic VECTOR type without fixed size or a default size.
            # However, pgvector usually needs dimension for indexing. 
            # We will use 384 as default for this example, or fetch from config if possible.
            # A generic VECTOR column allows any size but prevents indexing.
            # Let's assume 384 for the sample model.
            
            dim = 384 # Default for all-MiniLM-L6-v2
            
            create_table_query = f"""
            CREATE TABLE IF NOT EXISTS {self.table_name} (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                filename TEXT NOT NULL,
                chunk_index INT NOT NULL,
                content TEXT,
                embedding VECTOR({dim}),
                last_modified TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_filename ON {self.table_name} (filename);
            """
            cur.execute(create_table_query)
            conn.commit()
            logger.info(f"Table {self.table_name} checked/created.")
        except Exception as e:
            conn.rollback()
            logger.error(f"Error initializing DB: {e}")
            raise
        finally:
            cur.close()
            conn.close()

    def get_existing_files(self):
        """Returns a dictionary of filename -> last_modified timestamp."""
        conn = self.get_connection()
        cur = conn.cursor()
        try:
            query = f"SELECT filename, MAX(last_modified) as last_mod FROM {self.table_name} GROUP BY filename"
            cur.execute(query)
            results = cur.fetchall()
            return {row[0]: row[1] for row in results}
        finally:
            cur.close()
            conn.close()

    def delete_files(self, filenames):
        """Deletes all records for the given filenames."""
        if not filenames:
            return
        
        conn = self.get_connection()
        cur = conn.cursor()
        try:
            query = f"DELETE FROM {self.table_name} WHERE filename = ANY(%s)"
            cur.execute(query, (filenames,))
            conn.commit()
            logger.info(f"Deleted records for {len(filenames)} files.")
        except Exception as e:
            conn.rollback()
            logger.error(f"Error deleting files: {e}")
            raise
        finally:
            cur.close()
            conn.close()

    @staticmethod
    def write_batch(iterator, db_config):
        """
        Static method to be used inside Spark foreachPartition.
        Writes a partition of data to Postgres.
        """
        # Re-establish connection inside executor
        try:
            conn = psycopg2.connect(
                host=db_config['host'],
                port=db_config['port'],
                database=db_config['dbname'],
                user=db_config['user'],
                password=db_config['password']
            )
            # register_vector(conn) # Not strictly needed for INSERT as simple array, but good practice
            cur = conn.cursor()
            
            table_name = db_config['table_name']
            
            rows = []
            for row in iterator:
                # row is expected to be (filename, chunk_index, content, embedding, last_modified)
                rows.append(row)
            
            if rows:
                insert_query = f"""
                INSERT INTO {table_name} (filename, chunk_index, content, embedding, last_modified)
                VALUES %s
                """
                execute_values(cur, insert_query, rows)
                conn.commit()
                
            cur.close()
            conn.close()
        except Exception as e:
            logging.error(f"Error in write_batch: {e}")
            raise e
