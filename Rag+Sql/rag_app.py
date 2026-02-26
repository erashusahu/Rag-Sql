import os
import json
import time
import asyncio
import logging
from typing import Dict, List, Optional, Any, Union

import numpy as np
from contextlib import asynccontextmanager
from functools import lru_cache

# DB imports
import asyncpg
from asyncpg import Pool
from cachetools import TTLCache

# API Framework
from fastapi import FastAPI, HTTPException, Depends, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, Field, validator, SecretStr

# Auth
from passlib.context import CryptContext
from jose import JWTError, jwt
from datetime import datetime, timedelta

# OpenAI
import openai
from openai import AsyncOpenAI

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("rag_app")

# Initialize OpenAI client with API key from environment
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Configure JWT settings
SECRET_KEY = os.getenv("SECRET_KEY", "")
if not SECRET_KEY:
    SECRET_KEY = os.urandom(32).hex()  # Generate random key if not provided
    logger.warning("No SECRET_KEY provided in environment. Using generated key (will change on restart).")
    
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# Configure password hashing
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# OAuth2 scheme
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

# In-memory cache for embeddings
EMBEDDING_CACHE_SIZE = 1000
embedding_cache = TTLCache(maxsize=EMBEDDING_CACHE_SIZE, ttl=3600)  # Cache embeddings for 1 hour
VECTOR_DIMENSIONS = 1536  # OpenAI Ada-2 embedding dimensions

# Database pool
db_pool: Pool = None

# Authentication models
class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    username: Optional[str] = None

class User(BaseModel):
    username: str
    email: Optional[str] = None
    full_name: Optional[str] = None
    disabled: Optional[bool] = None

class UserInDB(User):
    hashed_password: str

# Request models with validation
class QueryRequest(BaseModel):
    query: str
    
    @validator('query')
    def query_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('Query cannot be empty')
        if len(v) > 1000:
            raise ValueError('Query length cannot exceed 1000 characters')
        return v.strip()

class DocumentRequest(BaseModel):
    content: str
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)
    
    @validator('content')
    def content_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('Content cannot be empty')
        return v
        
    @validator('metadata')
    def metadata_must_be_valid(cls, v):
        if not isinstance(v, dict):
            raise ValueError('Metadata must be a dictionary')
        return v

class PaginationParams(BaseModel):
    skip: int = 0
    limit: int = 10
    
    @validator('skip', 'limit')
    def must_be_positive(cls, v):
        if v < 0:
            raise ValueError('Must be a positive integer')
        return v

# Create connection pool
async def create_db_pool() -> Pool:
    try:
        pool = await asyncpg.create_pool(
            dsn=os.getenv("DATABASE_URL"),
            min_size=5,
            max_size=20,
            command_timeout=60
        ) if os.getenv("DATABASE_URL") else await asyncpg.create_pool(
            user=os.getenv("DB_USER", "postgres"),
            password=os.getenv("DB_PASSWORD", ""),
            database=os.getenv("DB_NAME", "ragdb"),
            host=os.getenv("DB_HOST", "localhost"),
            port=os.getenv("DB_PORT", "5432"),
            min_size=5,
            max_size=20,
            command_timeout=60
        )
        
        logger.info("Database connection pool established")
        return pool
    except Exception as e:
        logger.error(f"Failed to create database connection pool: {e}")
        raise

# Database initialization and authentication
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Setup: Initialize database connection pool and tables
    global db_pool
    db_pool = await create_db_pool()
    await init_database(db_pool)
    
    yield
    
    # Cleanup: Close database connection pool
    if db_pool:
        await db_pool.close()
        logger.info("Database connection pool closed")

# Initialize FastAPI with lifespan manager
app = FastAPI(
    title="RAG with PostgreSQL",
    description="Retrieval Augmented Generation with PostgreSQL vector database",
    version="2.0",
    lifespan=lifespan
)

# Authentication functions
def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)

async def get_user(username: str) -> Optional[UserInDB]:
    async with db_pool.acquire() as conn:
        user_record = await conn.fetchrow(
            "SELECT * FROM users WHERE username = $1", username
        )
        if not user_record:
            return None
        user_dict = dict(user_record)
        return UserInDB(**user_dict)

async def authenticate_user(username: str, password: str) -> Union[UserInDB, bool]:
    user = await get_user(username)
    if not user:
        return False
    if not verify_password(password, user.hashed_password):
        return False
    return user

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=15))
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

async def get_current_user(token: str = Depends(oauth2_scheme)) -> User:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
        token_data = TokenData(username=username)
    except JWTError:
        raise credentials_exception
    user = await get_user(username=token_data.username)
    if user is None:
        raise credentials_exception
    return user

async def get_current_active_user(current_user: User = Depends(get_current_user)) -> User:
    if current_user.disabled:
        raise HTTPException(status_code=400, detail="Inactive user")
    return current_user

# Initialize database with proper error handling
async def init_database(pool: Pool):
    try:
        # Extensions should be created by database admin, not application
        # We'll just check if they exist and log warnings if they don't
        async with pool.acquire() as conn:
            # Check for vector extension
            has_vector = await conn.fetchval(
                "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector')"
            )
            if not has_vector:
                logger.warning("pgvector extension is not installed. Vector operations will fail.")
            
            # Check for pg_stat_statements extension
            has_stats = await conn.fetchval(
                "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'pg_stat_statements')"
            )
            if not has_stats:
                logger.warning("pg_stat_statements extension is not installed. Query monitoring will be limited.")
            
            # Create tables with appropriate indexes
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    content TEXT NOT NULL,
                    embedding vector(1536) NOT NULL,
                    metadata JSONB,
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
                )
            """)
            
            # Create index for vector similarity search
            # This is a non-blocking operation that won't lock the table
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS documents_embedding_idx 
                ON documents USING ivfflat (embedding vector_cosine_ops) 
                WITH (lists = 100)
            """)
            
            # Create users table for authentication
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    email TEXT UNIQUE,
                    full_name TEXT,
                    hashed_password TEXT NOT NULL,
                    disabled BOOLEAN DEFAULT FALSE,
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
                )
            """)
            
            # Create query logs table for monitoring
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS query_logs (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                    query_type TEXT NOT NULL,
                    duration_ms FLOAT NOT NULL,
                    parameters JSONB,
                    user_id INTEGER REFERENCES users(id)
                )
            """)
            
            # Check if default admin user exists, create if not
            admin_exists = await conn.fetchval(
                "SELECT EXISTS(SELECT 1 FROM users WHERE username = 'admin')"
            )
            
            if not admin_exists:
                # Create default admin user with password from environment or random
                default_password = os.getenv("ADMIN_PASSWORD", None)
                if not default_password:
                    import secrets
                    default_password = secrets.token_urlsafe(12)
                    logger.warning(f"Created default admin user with random password: {default_password}")
                    logger.warning("Please change this password after first login!")
                
                hashed_password = get_password_hash(default_password)
                
                await conn.execute("""
                    INSERT INTO users (username, email, full_name, hashed_password)
                    VALUES ($1, $2, $3, $4)
                """, "admin", "admin@example.com", "Administrator", hashed_password)
            
            logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
        raise

# Core RAG functionality
# Embedding function with caching
async def get_embedding(text: str) -> List[float]:
    """Generate embeddings for text with caching"""
    # Check cache first
    cache_key = hash(text)
    if cache_key in embedding_cache:
        logger.debug(f"Embedding cache hit for text: {text[:30]}...")
        return embedding_cache[cache_key]
    
    # Generate embedding with retry logic
    max_retries = 3
    retry_delay = 1.0
    
    for attempt in range(max_retries):
        try:
            # Use async OpenAI client
            response = await client.embeddings.create(
                input=text,
                model="text-embedding-ada-002"
            )
            
            embedding = response.data[0].embedding
            
            # Validate embedding dimensions
            if len(embedding) != VECTOR_DIMENSIONS:
                raise ValueError(f"Expected {VECTOR_DIMENSIONS} dimensions, got {len(embedding)}")
            
            # Save to cache
            embedding_cache[cache_key] = embedding
            return embedding
            
        except Exception as e:
            logger.warning(f"Embedding generation failed (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep(retry_delay * (2 ** attempt))  # Exponential backoff
            else:
                logger.error(f"Failed to generate embedding after {max_retries} attempts")
                raise

# Vector search with proper error handling and performance monitoring
async def vector_search(embedding: List[float], limit: int = 5, user_id: Optional[int] = None) -> List[Dict]:
    """Search for documents similar to the embedding"""
    if not isinstance(embedding, list) or len(embedding) != VECTOR_DIMENSIONS:
        raise ValueError(f"Invalid embedding: expected list with {VECTOR_DIMENSIONS} dimensions")
    
    if not 1 <= limit <= 100:
        raise ValueError("Limit must be between 1 and 100")
    
    query_start = time.time()
    results = []
    
    try:
        async with db_pool.acquire() as conn:
            # Execute vector search query
            rows = await conn.fetch("""
                SELECT id, content, metadata, embedding <=> $1 AS distance
                FROM documents
                ORDER BY embedding <=> $1
                LIMIT $2
            """, embedding, limit)
            
            # Process results
            results = [
                {
                    "id": row["id"],
                    "content": row["content"],
                    "metadata": row["metadata"],
                    "distance": row["distance"]
                } for row in rows
            ]
            
            # Log query performance
            query_time = time.time() - query_start
            await conn.execute("""
                INSERT INTO query_logs (query_type, duration_ms, parameters, user_id)
                VALUES ($1, $2, $3, $4)
            """, "vector_search", query_time * 1000, json.dumps({"limit": limit}), user_id)
            
            logger.debug(f"Vector search completed in {query_time:.3f}s, found {len(results)} results")
            return results
            
    except Exception as e:
        # Log error but don't expose internal details to client
        logger.error(f"Vector search failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Vector search operation failed"
        )

# LLM answer generation with context
async def generate_answer(query: str, contexts: List[Dict]) -> str:
    """Generate answer from LLM using retrieved contexts"""
    if not contexts:
        logger.warning("No contexts provided for answer generation")
        return "I couldn't find any relevant information to answer your question."
    
    # Extract text content from contexts
    context_text = "\n\n".join([ctx["content"] for ctx in contexts])
    
    # Generate concise prompt
    prompt = f"""Answer the question based on the following context:

Context:
{context_text}

Question: {query}

Answer:"""
    
    # Call LLM with retry logic
    max_retries = 3
    retry_delay = 1.0
    
    for attempt in range(max_retries):
        try:
            response = await client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on the provided context."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.warning(f"Answer generation failed (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                await asyncio.sleep(retry_delay * (2 ** attempt))  # Exponential backoff
            else:
                logger.error(f"Failed to generate answer after {max_retries} attempts")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Language model service is currently unavailable"
                )

# API Endpoints
@app.post("/query")
async def query_endpoint(
    request: QueryRequest, 
    current_user: User = Depends(get_current_active_user)
):
    """Main RAG endpoint that processes user queries"""
    try:
        # Step 1: User -> RAG app (receives query)
        query = request.query
        
        # Step 2: Convert query to embedding
        embedding = await get_embedding(query)
        
        # Step 3: RAG app -> PostgreSQL (vector search)
        relevant_docs = await vector_search(embedding, limit=10, user_id=current_user.id if hasattr(current_user, "id") else None)
        
        # Step 4: RAG app -> LLM API (sends prompt + context)
        answer = await generate_answer(query, relevant_docs)
        
        # Step 5: Return answer to user
        return {
            "answer": answer,
            "sources": [{
                "id": doc["id"],
                "content": doc["content"][:200] + "...", # Truncate for display
                "metadata": doc["metadata"],
                "relevance_score": 1.0 - doc["distance"]  # Convert distance to relevance score
            } for doc in relevant_docs]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/documents")
async def add_document(doc: DocumentRequest, current_user: User = Depends(get_current_active_user)):
    """Add document to the vector database"""
    try:
        # Generate embedding with error handling
        embedding = await get_embedding(doc.content)
        
        # Store in database using async pool
        async with db_pool.acquire() as conn:
            # Insert document with embedding
            doc_id = await conn.fetchval("""
                INSERT INTO documents (content, embedding, metadata) 
                VALUES ($1, $2, $3) RETURNING id
            """, doc.content, embedding, json.dumps(doc.metadata) if doc.metadata else None)
        
        logger.info(f"Added document with ID {doc_id}")
        return {"id": doc_id, "status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
async def get_stats(pagination: PaginationParams = Depends(), current_user: User = Depends(get_current_active_user)):
    """Get query performance statistics with pagination"""
    try:
        async with db_pool.acquire() as conn:
            # Get pg_stat_statements data
            pg_stats_rows = await conn.fetch("""
                SELECT query, calls, total_exec_time, mean_exec_time
                FROM pg_stat_statements 
                WHERE query LIKE '%documents%' 
                ORDER BY total_exec_time DESC 
                LIMIT $1 OFFSET $2
            """, pagination.limit, pagination.skip)
            
            # Get custom query logs
            custom_stats_rows = await conn.fetch("""
                SELECT query_type, 
                       AVG(duration_ms) as avg_duration, 
                       COUNT(*) as count, 
                       MAX(duration_ms) as max_duration, 
                       MIN(duration_ms) as min_duration
                FROM query_logs
                GROUP BY query_type
            """)
            
            # Get total counts for pagination
            total_pg_stats = await conn.fetchval("""
                SELECT COUNT(*) FROM pg_stat_statements WHERE query LIKE '%documents%'
            """)
            
            total_custom_logs = await conn.fetchval("""
                SELECT COUNT(DISTINCT query_type) FROM query_logs
            """)
        
        return {
            "pg_stat_statements": [
                {
                    "query": row["query"],
                    "calls": row["calls"],
                    "total_time_ms": row["total_exec_time"],
                    "mean_time_ms": row["mean_exec_time"]
                } for row in pg_stats_rows
            ],
            "custom_logs": [
                {
                    "query_type": row["query_type"],
                    "avg_duration_ms": row["avg_duration"],
                    "count": row["count"],
                    "max_duration_ms": row["max_duration"],
                    "min_duration_ms": row["min_duration"],
                } for row in custom_stats_rows
            ],
            "pagination": {
                "total_pg_stats": total_pg_stats,
                "total_custom_logs": total_custom_logs,
                "skip": pagination.skip,
                "limit": pagination.limit
            }
        }
    except Exception as e:
        logger.error(f"Stats retrieval failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve statistics"
        )

# Authentication routes
@app.post("/token", response_model=Token)
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
    user = await authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}

@app.get("/users/me", response_model=User)
async def read_users_me(current_user: User = Depends(get_current_active_user)):
    return current_user

@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Welcome to RAG + PostgreSQL API. See /docs for documentation."}

# The async vector_search function is defined earlier in the file

# The async generate_answer function is defined earlier in the file

# The startup event handler is managed by the FastAPI lifespan
