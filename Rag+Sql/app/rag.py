import time
import json
import logging
import asyncio
from typing import Dict, List, Optional, Tuple, Any
from cachetools import TTLCache
import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from openai import AsyncOpenAI

from app.config import settings

# Configure logging
logger = logging.getLogger(__name__)

# Initialize OpenAI client
client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

# Cache for embeddings with TTL
embedding_cache = TTLCache(
    maxsize=settings.EMBEDDING_CACHE_SIZE, 
    ttl=settings.EMBEDDING_CACHE_TTL
)

async def generate_embedding(text: str) -> List[float]:
    """Generate embedding vector for text with caching"""
    # Use a stable hash of the text as cache key
    cache_key = hash(text)
    
    # Check cache first
    if cache_key in embedding_cache:
        logger.debug(f"Cache hit for embedding")
        return embedding_cache[cache_key]
    
    # Generate embedding with retry logic
    max_retries = 3
    retry_delay = 1.0
    
    for attempt in range(max_retries):
        try:
            start_time = time.time()
            
            # Call OpenAI embedding API
            response = await client.embeddings.create(
                input=text,
                model=settings.EMBEDDING_MODEL
            )
            
            # Get embedding from response
            embedding = response.data[0].embedding
            
            # Log embedding generation time
            duration_ms = (time.time() - start_time) * 1000
            logger.debug(f"Embedding generated in {duration_ms:.2f}ms")
            
            # Validate embedding dimension
            if len(embedding) != settings.EMBEDDING_DIMENSION:
                raise ValueError(
                    f"Expected embedding dimension {settings.EMBEDDING_DIMENSION}, "
                    f"got {len(embedding)}"
                )
            
            # Cache the embedding
            embedding_cache[cache_key] = embedding
            
            return embedding
        
        except Exception as e:
            logger.warning(f"Embedding attempt {attempt+1} failed: {str(e)}")
            
            if attempt < max_retries - 1:
                wait_time = retry_delay * (2 ** attempt)  # Exponential backoff
                logger.info(f"Retrying in {wait_time:.2f}s...")
                await asyncio.sleep(wait_time)
            else:
                logger.error(f"Failed to generate embedding after {max_retries} attempts")
                raise

async def add_document(
    content: str, 
    metadata: Dict[str, Any], 
    user_id: int, 
    db: AsyncSession
) -> int:
    """Add document to database with embedding"""
    # Generate embedding for document
    embedding = await generate_embedding(content)
    
    # Start transaction
    async with db.begin():
        # Use raw SQL for optimal control over the operation
        result = await db.execute(text("""
            WITH doc AS (
                INSERT INTO documents (content, metadata, created_by)
                VALUES (:content, :metadata, :user_id)
                RETURNING id
            )
            INSERT INTO document_embeddings (document_id, embedding, model)
            SELECT id, :embedding, :model FROM doc
            RETURNING document_id
        """), {
            "content": content,
            "metadata": json.dumps(metadata or {}),
            "user_id": user_id,
            "embedding": embedding,
            "model": settings.EMBEDDING_MODEL
        })
        
        # Get the new document ID
        document_id = result.scalar_one()
        
        logger.info(f"Added document with ID {document_id}")
        return document_id

async def vector_search(
    query: str, 
    top_k: int, 
    db: AsyncSession, 
    user_id: Optional[int] = None
) -> Tuple[List[Dict], int]:
    """Perform vector similarity search"""
    # Generate embedding for query
    query_embedding = await generate_embedding(query)
    
    # Start timing
    start_time = time.time()
    
    try:
        # Execute vector search query using raw SQL for optimal performance
        # The <=> operator is the cosine distance operator from pgvector
        result = await db.execute(text("""
            SELECT 
                d.id, 
                d.content, 
                d.metadata,
                1 - (e.embedding <=> :query_embedding) AS similarity
            FROM 
                document_embeddings e
            JOIN 
                documents d ON d.id = e.document_id
            ORDER BY 
                e.embedding <=> :query_embedding
            LIMIT :top_k
        """), {
            "query_embedding": query_embedding,
            "top_k": top_k
        })
        
        # Process results
        documents = []
        for row in result:
            # Parse metadata from JSON string if needed
            metadata = row.metadata
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
                
            documents.append({
                "id": row.id,
                "content": row.content,
                "metadata": metadata,
                "similarity": float(row.similarity)
            })
        
        # Calculate duration
        duration_ms = int((time.time() - start_time) * 1000)
        
        # Log query to database
        await db.execute(text("""
            INSERT INTO query_logs 
                (user_id, query_text, query_type, duration_ms, parameters)
            VALUES 
                (:user_id, :query, :query_type, :duration_ms, :parameters)
        """), {
            "user_id": user_id,
            "query": query,
            "query_type": "vector_search",
            "duration_ms": duration_ms,
            "parameters": json.dumps({"top_k": top_k})
        })
        
        await db.commit()
        
        logger.debug(f"Vector search completed in {duration_ms}ms, found {len(documents)} documents")
        return documents, duration_ms
    
    except Exception as e:
        await db.rollback()
        logger.error(f"Vector search failed: {str(e)}")
        raise

async def generate_answer(
    query: str, 
    contexts: List[Dict], 
    db: AsyncSession,
    user_id: Optional[int] = None
) -> Tuple[str, int]:
    """Generate answer from LLM using retrieved contexts"""
    if not contexts:
        logger.warning("No contexts provided for answer generation")
        return "I don't have enough information to answer this question.", 0
    
    # Create context string from documents
    context_text = "\n\n".join([
        f"[Document {i+1}] {doc['content']}"
        for i, doc in enumerate(contexts)
    ])
    
    # Create prompt for LLM
    prompt = f"""Answer the question based on the provided context. If you don't know the answer based on the context, say "I don't have enough information to answer this question."

Context:
{context_text}

Question: {query}

Answer:"""
    
    # Start timing
    start_time = time.time()
    
    # Call LLM with retry logic
    max_retries = 3
    retry_delay = 1.0
    
    for attempt in range(max_retries):
        try:
            # Call OpenAI Chat API
            response = await client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on the provided context."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,  # Lower temperature for more factual responses
                max_tokens=500    # Limit response length
            )
            
            # Get answer from response
            answer = response.choices[0].message.content.strip()
            
            # Calculate duration
            duration_ms = int((time.time() - start_time) * 1000)
            
            # Log query
            await db.execute(text("""
                INSERT INTO query_logs 
                    (user_id, query_text, query_type, duration_ms, parameters)
                VALUES 
                    (:user_id, :query, :query_type, :duration_ms, :parameters)
            """), {
                "user_id": user_id,
                "query": query,
                "query_type": "llm_call",
                "duration_ms": duration_ms,
                "parameters": json.dumps({"model": settings.LLM_MODEL})
            })
            
            await db.commit()
            
            logger.debug(f"Answer generated in {duration_ms}ms")
            return answer, duration_ms
        
        except Exception as e:
            await db.rollback()
            logger.warning(f"LLM call attempt {attempt+1} failed: {str(e)}")
            
            if attempt < max_retries - 1:
                wait_time = retry_delay * (2 ** attempt)  # Exponential backoff
                logger.info(f"Retrying in {wait_time:.2f}s...")
                await asyncio.sleep(wait_time)
            else:
                logger.error(f"Failed to generate answer after {max_retries} attempts")
                raise
