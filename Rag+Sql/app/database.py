import psycopg2
from psycopg2.extras import register_vector
import os
from dotenv import load_dotenv

load_dotenv()

class Database:
    def __init__(self):
        self.conn = psycopg2.connect(
            dbname=os.getenv('DB_NAME'),
            user=os.getenv('DB_USER'),
            password=os.getenv('DB_PASSWORD'),
            host=os.getenv('DB_HOST')
        )
        register_vector(self.conn)
        self._init_db()

    def _init_db(self):
        with self.conn.cursor() as cur:
            # Enable required extensions
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute("CREATE EXTENSION IF NOT EXISTS pg_stat_statements")
            
            # Configure pg_stat_statements
            cur.execute("ALTER SYSTEM SET pg_stat_statements.track = 'all'")
            cur.execute("ALTER SYSTEM SET pg_stat_statements.max = 10000")
            
            # Create documents table with vector column
            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    content TEXT,
                    embedding vector(1536),
                    metadata JSONB
                )
            """)
            self.conn.commit()

    def search_documents(self, query_embedding, limit=5):
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT id, content, metadata FROM documents ORDER BY embedding <=> %s LIMIT %s",
                (query_embedding, limit)
            )
            return cur.fetchall()

    def insert_document(self, content, embedding, metadata=None):
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO documents (content, embedding, metadata) VALUES (%s, %s, %s)",
                (content, embedding, metadata)
            )
            self.conn.commit()

    def get_query_stats(self):
        """Returns query performance statistics"""
        with self.conn.cursor() as cur:
            cur.execute("""
                SELECT query, calls, total_exec_time, mean_exec_time
                FROM pg_stat_statements
                ORDER BY total_exec_time DESC
                LIMIT 10
            """)
            return cur.fetchall()
