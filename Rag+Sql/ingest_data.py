"""
Data Ingestion Script for RAG + PostgreSQL
This script allows you to add documents to the vector database for RAG retrieval.
"""
import os
import sys
import json
import asyncio
import argparse
from dotenv import load_dotenv
import aiohttp
import openai
from pathlib import Path

# Load environment variables
load_dotenv()

# Configure OpenAI API key
openai.api_key = os.getenv("OPENAI_API_KEY")

async def get_embedding(text, retries=3):
    """Generate embedding for text using OpenAI API"""
    for attempt in range(retries):
        try:
            response = await openai.Embedding.acreate(
                input=text,
                model="text-embedding-ada-002"
            )
            return response["data"][0]["embedding"]
        except Exception as e:
            if attempt < retries - 1:
                await asyncio.sleep(1)
                continue
            else:
                print(f"Error generating embedding: {e}")
                raise

async def add_document(session, base_url, content, metadata=None):
    """Add a document to the RAG database via API"""
    embedding = await get_embedding(content)
    
    doc_data = {
        "content": content,
        "metadata": metadata or {}
    }
    
    async with session.post(f"{base_url}/documents", json=doc_data) as response:
        if response.status != 200:
            print(f"Error adding document: {await response.text()}")
            return None
        
        result = await response.json()
        return result["id"]

async def ingest_file(file_path, session, base_url):
    """Ingest a text file into the RAG database"""
    path = Path(file_path)
    if not path.exists():
        print(f"File not found: {file_path}")
        return False
    
    try:
        content = path.read_text(encoding="utf-8")
        
        # Create metadata with file information
        metadata = {
            "source": path.name,
            "type": "file",
            "path": str(path.absolute()),
            "created": path.stat().st_ctime
        }
        
        # Split content into chunks if too large (adjust as needed)
        chunks = [content[i:i+4000] for i in range(0, len(content), 4000)]
        
        print(f"Adding {path.name} to RAG database ({len(chunks)} chunks)...")
        
        for i, chunk in enumerate(chunks):
            chunk_metadata = metadata.copy()
            chunk_metadata["chunk"] = i
            chunk_metadata["total_chunks"] = len(chunks)
            
            doc_id = await add_document(session, base_url, chunk, chunk_metadata)
            print(f"Added chunk {i+1}/{len(chunks)} with ID: {doc_id}")
        
        return True
    except Exception as e:
        print(f"Error processing file {file_path}: {e}")
        return False

async def main():
    parser = argparse.ArgumentParser(description="Ingest documents into RAG database")
    parser.add_argument("files", nargs="+", help="Files to ingest")
    parser.add_argument("--host", default="http://localhost:8000", help="RAG API host")
    args = parser.parse_args()
    
    async with aiohttp.ClientSession() as session:
        for file_path in args.files:
            await ingest_file(file_path, session, args.host)

if __name__ == "__main__":
    asyncio.run(main())
