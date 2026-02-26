from datetime import datetime
from typing import Any, Dict, List, Optional
from sqlalchemy import Column, Integer, String, Text, ForeignKey, DateTime, Boolean, func
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship, sessionmaker
from sqlalchemy.types import UserDefinedType
import logging

from app.config import settings

# Configure logging
logger = logging.getLogger(__name__)

# Custom SQLAlchemy type for pgvector 
class Vector(UserDefinedType):
    """Custom type for PostgreSQL vector extension"""
    
    def __init__(self, dim):
        self.dim = dim

    def get_col_spec(self, **kw):
        return f"vector({self.dim})"
    
    def bind_processor(self, dialect):
        def process(value):
            if value is None:
                return None
            return value
        return process
        
    def result_processor(self, dialect, coltype):
        def process(value):
            if value is None:
                return None
            return value
        return process

# Create an async SQLAlchemy engine with connection pooling
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=False,  # Set to True for debugging SQL queries
    future=True,
    pool_size=settings.POOL_SIZE,
    max_overflow=settings.MAX_OVERFLOW,
    pool_pre_ping=True,  # Verify connections before using from pool
    pool_recycle=300  # Recycle connections every 5 minutes
)

# Create a session factory for getting database sessions
async_session = sessionmaker(
    engine, 
    class_=AsyncSession, 
    expire_on_commit=False
)

# Base class for SQLAlchemy models
Base = declarative_base()

# Database Models
class User(Base):
    """User model for authentication and access control"""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, nullable=True)
    hashed_password = Column(String(100), nullable=False)
    is_active = Column(Boolean, default=True)
    is_admin = Column(Boolean, default=False)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

class Document(Base):
    """Document model for storing text content and metadata"""
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True)
    content = Column(Text, nullable=False)
    metadata = Column(JSONB, default={})
    created_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    
    # Define relationship to embeddings
    embeddings = relationship("DocumentEmbedding", back_populates="document", cascade="all, delete-orphan")

class DocumentEmbedding(Base):
    """Document embedding model for vector search"""
    __tablename__ = "document_embeddings"
    
    id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    embedding = Column(Vector(settings.EMBEDDING_DIMENSION))
    model = Column(String(100), default=settings.EMBEDDING_MODEL)
    created_at = Column(DateTime, default=func.now())
    
    # Define relationship to document
    document = relationship("Document", back_populates="embeddings")

class QueryLog(Base):
    """Query log model for performance monitoring"""
    __tablename__ = "query_logs"
    
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    query_text = Column(Text)
    query_type = Column(String(50))  # 'vector_search', 'llm_call', etc.
    duration_ms = Column(Integer)
    parameters = Column(JSONB, default={})
    created_at = Column(DateTime, default=func.now())

# Database session dependency for FastAPI endpoints
async def get_db():
    """Dependency for getting database session"""
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()

# Create all tables - for development only
# In production, use Alembic migrations
async def create_tables():
    """Create all database tables"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        logger.info("Database tables created successfully")
