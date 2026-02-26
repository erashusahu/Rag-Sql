# Enhanced RAG + PostgreSQL Implementation

## System Architecture

This implementation combines Retrieval Augmented Generation (RAG) with PostgreSQL vector search capabilities and comprehensive performance monitoring. The system has been completely refactored to address security, performance and reliability concerns.

### Flow Diagram (Numbered Steps)

```
    ┌─────────────────┐
    │                 │
    │   RAG App       │  5. Return answer
    │   (FastAPI)     ├─────────────────► User
    │                 │
    └────┬─┬──────▲──┘
         │ │      │
 2. Vector│ │      │ 3. Return
   Search │ │      │    context
         │ │      │
         ▼ │      │
    ┌─────────────────┐        ┌───────────────────┐
    │                 │        │                   │
    │   PostgreSQL    │◄──────┤ pg_stat_statements │
    │   + pgvector    │        │                   │
    │                 │        └───────────────────┘
    └─────────────────┘
         │      ▲
         │      │
     4.  │      │
  Prompt+│      │ Answer
  Context│      │
         ▼      │
    ┌─────────────────┐
    │                 │
    │   LLM API       │
    │(OpenAI/Perplexity)│
    │                 │
    └─────────────────┘
```

### Numbered Flow Steps

1. **User → RAG app**: User sends an authenticated query to your API endpoint
2. **RAG app → PostgreSQL**: App runs a vector search to fetch relevant documents
3. **PostgreSQL → RAG app**: Database returns matching documents with relevance scores
4. **RAG app → LLM API**: App sends prompt + retrieved context to the LLM
5. **LLM API → RAG app → User**: Model generates the answer, app returns it with sources

### Key Components

- **RAG Application**: FastAPI backend with security and performance optimizations
- **PostgreSQL Database**: Document storage with pgvector extension and proper indexing
- **Connection Pooling**: Efficient management of database connections
- **Authentication**: JWT-based authentication for secure API access
- **Caching**: In-memory caching for frequently accessed embeddings
- **Performance Monitoring**: Query statistics with pg_stat_statements and custom logs

### Key Improvements

1. **Security Enhancements**:
   - Authentication with JWT tokens
   - Secure credential management
   - Input validation for all endpoints
   - Protection against SQL injection

2. **Performance Optimizations**:
   - Async database operations with connection pooling
   - Vector embedding caching
   - Proper vector indexes for faster similarity search
   - Optimized PostgreSQL configuration

3. **Reliability Features**:
   - Comprehensive error handling
   - Retry logic for external API calls
   - Graceful degradation
   - Detailed logging

## Setup Instructions

1. **Install requirements**:
```bash
pip install -r requirements.txt
```

2. **Configure PostgreSQL**:
   - Install PostgreSQL 13+ and create a database:
   ```bash
   createdb ragdb
   ```
   - Install pgvector extension (as postgres superuser):
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
   ```
   - For production, configure PostgreSQL to enable pg_stat_statements:
   ```bash
   # Add to postgresql.conf:
   shared_preload_libraries = 'pg_stat_statements'
   pg_stat_statements.track = 'all'
   ```

3. **Set up environment variables**:
   Copy the example .env file and update with your credentials:
   ```bash
   cp .env.example .env
   # Edit .env with your database and API credentials
   ```

4. **Run the application**:
```bash
python start.py
```

## API Endpoints

### Authentication
- `POST /token` - Obtain JWT authentication token
- `GET /users/me` - View current user information

### RAG Operations
- `POST /query` - Submit a question (authenticated)
- `POST /documents` - Add document to vector database (authenticated)

### Monitoring
- `GET /stats` - View query performance metrics (authenticated)

## Usage Example

### 1. Get Authentication Token
```bash
curl -X POST "http://localhost:8000/token" \
  -d "username=admin&password=yourpassword" \
  -H "Content-Type: application/x-www-form-urlencoded"
```

### 2. Add Document
```bash
curl -X POST "http://localhost:8000/documents" \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"content": "PostgreSQL is an advanced object-relational database.", "metadata": {"source": "documentation", "topic": "databases"}}'
```

### 3. Query
```bash
curl -X POST "http://localhost:8000/documents" \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is PostgreSQL?"}'
```

### 4. View Stats
```bash
curl "http://localhost:8000/stats?skip=0&limit=10" \
  -H "Authorization: Bearer YOUR_TOKEN"
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|--------|
| `DB_NAME` | PostgreSQL database name | ragdb |
| `DB_USER` | PostgreSQL username | postgres |
| `DB_PASSWORD` | PostgreSQL password | | 
| `DB_HOST` | PostgreSQL host | localhost |
| `DB_PORT` | PostgreSQL port | 5432 |
| `SECRET_KEY` | JWT secret key | [random] |
| `OPENAI_API_KEY` | OpenAI API key | |
| `ADMIN_PASSWORD` | Initial admin password | [random] |
