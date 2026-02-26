import asyncio
import logging
import os
from passlib.context import CryptContext
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.sql import text

# Import our modules
from app.config import settings
from app.db import Base, engine

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("init_db")

# Password context for hashing
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

async def init_database():
    """Initialize database with tables and admin user"""
    try:
        # Create all tables
        async with engine.begin() as conn:
            logger.info("Creating database tables...")
            await conn.run_sync(Base.metadata.create_all)
            logger.info("Tables created successfully")
        
        # Create admin user if it doesn't exist
        async with engine.connect() as conn:
            # Check if admin user exists
            result = await conn.execute(
                text("SELECT COUNT(*) FROM users WHERE username = :username"),
                {"username": settings.ADMIN_USERNAME}
            )
            user_count = result.scalar()
            
            if user_count == 0:
                # Create admin user with hashed password
                hashed_password = pwd_context.hash(settings.ADMIN_PASSWORD)
                await conn.execute(
                    text("""
                        INSERT INTO users (username, email, hashed_password, is_active, is_admin) 
                        VALUES (:username, :email, :hashed_password, TRUE, TRUE)
                    """),
                    {
                        "username": settings.ADMIN_USERNAME,
                        "email": "admin@example.com",
                        "hashed_password": hashed_password
                    }
                )
                await conn.commit()
                logger.info(f"Created admin user: {settings.ADMIN_USERNAME}")
            else:
                logger.info("Admin user already exists")
        
        # Create vector index
        async with engine.connect() as conn:
            try:
                # Create IVFFlat index for vector search
                await conn.execute(text("""
                    CREATE INDEX IF NOT EXISTS idx_document_embeddings_vector 
                    ON document_embeddings 
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100)
                """))
                await conn.commit()
                logger.info("Vector index created successfully")
            except Exception as e:
                logger.error(f"Error creating vector index: {e}")
                logger.warning("Vector search may be slow without proper indexing")
        
        logger.info("Database initialization completed successfully!")
    
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
        raise

if __name__ == "__main__":
    # Make sure all environment variables are set
    if not settings.DB_PASSWORD:
        logger.warning("DB_PASSWORD environment variable is not set")
    
    if not settings.SECRET_KEY:
        logger.warning("SECRET_KEY environment variable is not set - using a random key")
    
    if not settings.ADMIN_PASSWORD:
        logger.error("ADMIN_PASSWORD environment variable is not set - cannot create admin user")
        exit(1)
    
    if not settings.OPENAI_API_KEY:
        logger.warning("OPENAI_API_KEY environment variable is not set - RAG functionality will not work")
    
    # Run the initialization script
    asyncio.run(init_database())
