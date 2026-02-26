import time
from datetime import datetime, timedelta
from typing import List
import logging
from fastapi import FastAPI, Depends, HTTPException, status, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
import asyncio

from app.db import get_db
from app.auth import (
    authenticate_user, create_access_token,
    get_current_active_user, get_current_admin_user
)
from app.rag import add_document, vector_search, generate_answer
from app.schemas import (
    User, Token, DocumentCreate, DocumentResponse,
    QueryRequest, QueryResponse, SourceDocument, StatsResponse
)
from app.config import settings

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("rag_app")

# Create FastAPI application
app = FastAPI(
    title="RAG with PostgreSQL",
    description="Retrieval Augmented Generation with PostgreSQL and pgvector",
    version="1.0.0",
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Middleware for request timing and logging
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    logger.debug(f"Request processed in {process_time:.3f}s: {request.method} {request.url.path}")
    return response

# Health check endpoint
@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}

# Database health check
@app.get("/health/db", tags=["Health"])
async def db_health_check(db: AsyncSession = Depends(get_db)):
    try:
        # Try a simple query to check database connection
        result = await db.execute(text("SELECT 1"))
        if result.scalar_one() == 1:
            return {"status": "ok", "database": "connected"}
        return {"status": "error", "detail": "Database query failed"}
    except Exception as e:
        logger.error(f"Database health check failed: {str(e)}")
        return {"status": "error", "detail": str(e)}

# Authentication endpoints
@app.post("/token", response_model=Token, tags=["Authentication"])
async def login_for_access_token(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: AsyncSession = Depends(get_db)
):
    # Authenticate user
    user = await authenticate_user(form_data.username, form_data.password, db)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # Create access token
    access_token_expires = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username},
        expires_delta=access_token_expires
    )
    
    # Return token response
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60
    }

# User endpoints
@app.get("/users/me", response_model=User, tags=["User"])
async def read_users_me(current_user = Depends(get_current_active_user)):
    """Get current authenticated user information"""
    return current_user

# Document endpoints
@app.post("/documents", response_model=DocumentResponse, tags=["Documents"])
async def create_document(
    document: DocumentCreate,
    current_user = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db)
):
    """Add a document to the vector database"""
    try:
        # Add document to database
        document_id = await add_document(
            content=document.content,
            metadata=document.metadata,
            user_id=current_user.id,
            db=db
        )
        
        # Fetch the created document
        result = await db.execute(text(
            "SELECT id, content, metadata, created_at FROM documents WHERE id = :id"
        ), {"id": document_id})
        
        doc = result.mappings().one()
        
        # Return document response
        return DocumentResponse(
            id=doc["id"],
            content=doc["content"],
            metadata=doc["metadata"],
            created_at=doc["created_at"]
        )
    except Exception as e:
        logger.error(f"Error creating document: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create document: {str(e)}"
        )

# Query endpoint
@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query_endpoint(
    request: QueryRequest,
    current_user = Depends(get_current_active_user),
    db: AsyncSession = Depends(get_db)
):
    """Main RAG endpoint that processes user queries"""
    try:
        # Step 1: Find relevant documents using vector search
        documents, search_time_ms = await vector_search(
            query=request.query,
            top_k=request.top_k,
            db=db,
            user_id=current_user.id
        )
        
        # Step 2: Generate answer using contexts
        answer, llm_time_ms = await generate_answer(
            query=request.query,
            contexts=documents,
            db=db,
            user_id=current_user.id
        )
        
        # Step 3: Format response with sources
        sources = [
            SourceDocument(
                id=doc["id"],
                content=doc["content"],
                metadata=doc["metadata"],
                similarity=doc["similarity"]
            ) 
            for doc in documents
        ]
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            query_time_ms=search_time_ms,
            llm_time_ms=llm_time_ms
        )
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query processing failed: {str(e)}"
        )

# Stats endpoint
@app.get("/stats", response_model=StatsResponse, tags=["Monitoring"])
async def get_stats(
    skip: int = 0,
    limit: int = 10,
    current_user = Depends(get_current_admin_user),
    db: AsyncSession = Depends(get_db)
):
    """Get database performance statistics (admin only)"""
    try:
        # Get pg_stat_statements data
        pg_stats = await db.execute(text("""
            SELECT query, calls, total_exec_time, mean_exec_time
            FROM pg_stat_statements 
            WHERE query LIKE '%documents%' OR query LIKE '%document_embeddings%'
            ORDER BY total_exec_time DESC 
            LIMIT :limit OFFSET :skip
        """), {"limit": limit, "skip": skip})
        
        # Get custom query logs
        custom_logs = await db.execute(text("""
            SELECT 
                query_type, 
                AVG(duration_ms) as avg_duration, 
                COUNT(*) as count, 
                MAX(duration_ms) as max_duration, 
                MIN(duration_ms) as min_duration
            FROM query_logs
            GROUP BY query_type
        """))
        
        # Get total counts for pagination
        total_pg_stats = await db.execute(text(
            "SELECT COUNT(*) FROM pg_stat_statements WHERE query LIKE '%documents%' OR query LIKE '%document_embeddings%'"
        ))
        
        # Format response
        return StatsResponse(
            pg_stat_statements=[
                {
                    "query": row.query,
                    "calls": row.calls,
                    "total_time_ms": row.total_exec_time,
                    "mean_time_ms": row.mean_exec_time
                } for row in pg_stats
            ],
            custom_logs=[
                {
                    "query_type": row.query_type,
                    "avg_duration_ms": row.avg_duration,
                    "count": row.count,
                    "max_duration_ms": row.max_duration,
                    "min_duration_ms": row.min_duration
                } for row in custom_logs
            ],
            pagination={
                "total": total_pg_stats.scalar_one(),
                "skip": skip,
                "limit": limit
            }
        )
    except Exception as e:
        logger.error(f"Error retrieving stats: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve statistics: {str(e)}"
        )

# Reset stats endpoint (admin only)
@app.post("/stats/reset", tags=["Monitoring"])
async def reset_stats(current_user = Depends(get_current_admin_user), db: AsyncSession = Depends(get_db)):
    """Reset pg_stat_statements statistics (admin only)"""
    try:
        await db.execute(text("SELECT pg_stat_statements_reset()"))
        await db.commit()
        return {"status": "success", "message": "Statistics reset successfully"}
    except Exception as e:
        logger.error(f"Error resetting stats: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to reset statistics: {str(e)}"
        )
