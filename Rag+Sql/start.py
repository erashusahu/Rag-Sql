"""
RAG + PostgreSQL Application Launcher

This script starts the FastAPI server for the RAG + PostgreSQL application.
It configures logging and validates essential environment variables before starting.
"""
import os
import logging
import uvicorn
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.getLevelName(os.getenv('LOG_LEVEL', 'INFO')),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("rag_app_launcher")

if __name__ == "__main__":
    # Check for essential environment variables
    if not os.getenv('OPENAI_API_KEY'):
        logger.warning("OPENAI_API_KEY not set - RAG functionality will not work properly")
    
    if not os.getenv('SECRET_KEY'):
        logger.warning("SECRET_KEY not set - using a random key (not secure for production)")
    
    # Start FastAPI application
    logger.info("Starting RAG + PostgreSQL Application...")
    logger.info("Make sure PostgreSQL is running with pgvector extension enabled")
    
    # Run with uvicorn server
    uvicorn.run(
        "app.main:app", 
        host="0.0.0.0", 
        port=int(os.getenv('PORT', '8000')),
        reload=bool(os.getenv('DEBUG', 'False').lower() == 'true')
    )
