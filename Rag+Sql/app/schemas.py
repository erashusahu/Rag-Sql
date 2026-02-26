from datetime import datetime
from typing import Dict, List, Optional, Union, Any
from pydantic import BaseModel, Field, validator

# Token schemas
class Token(BaseModel):
    """Token response model"""
    access_token: str
    token_type: str = "bearer"
    expires_in: int = 1800  # 30 minutes in seconds

class TokenData(BaseModel):
    """Token data model"""
    username: Optional[str] = None

# User schemas
class UserBase(BaseModel):
    """Base user model"""
    username: str
    email: Optional[str] = None

class UserCreate(UserBase):
    """User creation model"""
    password: str
    
    @validator('password')
    def password_strength(cls, v):
        if len(v) < 8:
            raise ValueError('Password must be at least 8 characters long')
        # Add more validation as needed (e.g., special characters, numbers)
        return v

class UserInDB(UserBase):
    """User model with password hash"""
    id: int
    hashed_password: str
    is_active: bool = True
    is_admin: bool = False
    
    class Config:
        from_attributes = True

class User(UserBase):
    """User response model"""
    id: int
    is_active: bool
    is_admin: bool
    
    class Config:
        from_attributes = True

# Document schemas
class DocumentBase(BaseModel):
    """Base document model"""
    content: str
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)
    
    @validator('content')
    def content_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('Content cannot be empty')
        return v

class DocumentCreate(DocumentBase):
    """Document creation model"""
    pass

class DocumentResponse(DocumentBase):
    """Document response model"""
    id: int
    created_at: datetime
    
    class Config:
        from_attributes = True

# Query schemas
class QueryRequest(BaseModel):
    """Query request model"""
    query: str
    top_k: int = 5
    
    @validator('query')
    def query_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('Query cannot be empty')
        return v
    
    @validator('top_k')
    def top_k_range(cls, v):
        if v < 1:
            raise ValueError('top_k must be at least 1')
        if v > 100:
            raise ValueError('top_k must be at most 100')
        return v

class SourceDocument(BaseModel):
    """Source document model for query responses"""
    id: int
    content: str
    metadata: Dict[str, Any]
    similarity: float

class QueryResponse(BaseModel):
    """Query response model"""
    answer: str
    sources: List[SourceDocument]
    query_time_ms: Optional[int] = None
    llm_time_ms: Optional[int] = None

# Stats schemas
class QueryStat(BaseModel):
    """Query statistics model"""
    query: str
    calls: int
    total_time_ms: float
    mean_time_ms: float

class CustomLogStat(BaseModel):
    """Custom log statistics model"""
    query_type: str
    avg_duration_ms: float
    count: int
    max_duration_ms: float
    min_duration_ms: float

class StatsResponse(BaseModel):
    """Stats response model"""
    pg_stat_statements: List[QueryStat]
    custom_logs: List[CustomLogStat]
    pagination: Dict[str, Any]
