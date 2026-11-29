from fastapi import FastAPI, Form
from openai import OpenAI
import numpy as np
from contextlib import asynccontextmanager

from app.core.config import settings

from fastapi import UploadFile, File, HTTPException
from pathlib import Path
import shutil

from app.services.document_loader import load_document
from app.services.text_chunker import TextChunker
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.rag_service import RAGService
from app.services.bm25_service import BM25Service
from app.services.hybrid_search_service import HybridSearchService

rag_service = RAGService()
bm25_service = BM25Service()
hybrid_search_service = HybridSearchService()
from pydantic import BaseModel, Field

class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)
    chunk_config: str = "500_75"
    metadata_filters: dict | None = None

class BM25SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)
    chunk_config: str = "500_75"
    metadata_filters: dict | None = None

vector_store = VectorStore()

@asynccontextmanager
async def lifespan(app: FastAPI):
    vector_store.create_tables()
    yield

app = FastAPI(title="Enterprise RAG Assistant", lifespan=lifespan)

client = OpenAI(
    api_key=settings.OPENAI_API_KEY
)


@app.get("/")
def health_check():
    return {"status": "RAG application running"}


@app.get("/test-llm")
def test_llm():

    response = client.chat.completions.create(
        model=settings.OPENAI_MODEL,
        messages=[
            {
                "role": "user",
                "content": "Explain RAG in two sentences."
            }
        ]
    )

    return {
        "response": response.choices[0].message.content
    }


UPLOAD_DIR = Path("documents")
UPLOAD_DIR.mkdir(exist_ok=True)


@app.post("/upload-document")
async def upload_document(file: UploadFile = File(...)):

    extension = Path(file.filename).suffix.lower()

    if extension not in [".pdf", ".txt"]:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported"
        )

    file_path = UPLOAD_DIR / Path(file.filename).name

    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        documents = load_document(str(file_path))

        return {
            "filename": file.filename,
            "pages_or_documents": len(documents),
            "documents": documents
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(error)}"
        )

    finally:
        await file.close()

@app.post("/chunk-document")
async def chunk_document(file: UploadFile = File(...)):

    extension = Path(file.filename).suffix.lower()

    if extension not in [".pdf", ".txt"]:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported"
        )

    file_path = UPLOAD_DIR / Path(file.filename).name

    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        documents = load_document(str(file_path))

        chunker = TextChunker(
            chunk_size=500,
            chunk_overlap=75
        )

        chunks = chunker.split_documents(documents)

        return {
            "filename": file.filename,
            "total_pages": len(documents),
            "total_chunks": len(chunks),
            "chunks": chunks
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:
        await file.close()

@app.post("/test-embedding")
def test_embedding():

    embedding_service = EmbeddingService()

    text = "Failed payment transactions are retried three times."

    embedding = embedding_service.generate_embedding(text)

    return {
        "text": text,
        "dimensions": len(embedding),
        "embedding_preview": embedding[:10]
    }

@app.post("/test-similarity")
def test_similarity():

    service = EmbeddingService()

    sentences = [
        "How do I reset my password?",
        "I forgot my login credentials.",
        "What is the capital of India?"
    ]

    embeddings = service.generate_embeddings(sentences)

    def cosine_similarity(a, b):

        return float(
            np.dot(a, b) /
            (np.linalg.norm(a) * np.linalg.norm(b))
        )

    return {
        "similarity_1_2": cosine_similarity(
            embeddings[0], embeddings[1]
        ),
        "similarity_1_3": cosine_similarity(
            embeddings[0], embeddings[2]
        ),
        "similarity_2_3": cosine_similarity(
            embeddings[1], embeddings[2]
        )
    }


@app.post("/ingest-document")
async def ingest_document(
    file: UploadFile = File(...),
    department: str = Form(...),
    document_type: str = Form(...),
    region: str = Form(...),
    access_level: str = Form(...)
    ):
    try:
        file_path = f"documents/{file.filename}"

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        documents = load_document(str(file_path))
        
        chunker = TextChunker(
            chunk_size=500,
            chunk_overlap=75
        )

        chunks = chunker.split_documents(documents)

        for chunk in chunks:
            chunk["metadata"].update({
                "department": department,
                "document_type": document_type,
                "region": region,
                "access_level": access_level
            })

        texts = [chunk["content"] for chunk in chunks]

        embedding_service = EmbeddingService()
        embeddings = embedding_service.generate_embeddings(texts)

        stored_count = vector_store.add_chunks(
            chunks,
            embeddings,
            embedding_service.model,
            chunk_config=f"{chunker.chunk_size}_{chunker.chunk_overlap}"
        )

        return {
            "filename": file.filename,
            "chunks_created": len(chunks),
            "chunks_stored": stored_count,
            "embedding_dimensions": len(embeddings[0]) if embeddings else 0
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search")
async def search_documents(request: SearchRequest):
    try:
        embedding_service = EmbeddingService()
        query_embedding = embedding_service.generate_embedding(
            request.query
        )

        results = vector_store.search(
            query_embedding=query_embedding,
            top_k=request.top_k,
            chunk_config=request.chunk_config,
            metadata_filters=request.metadata_filters
        )

        return {
            "query": request.query,
            "results": results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class AskRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)


@app.post("/ask")
async def ask_question(request: AskRequest):
    try:
        return rag_service.generate_answer(
            question=request.question,
            top_k=request.top_k
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search/bm25")
async def search_bm25(request: BM25SearchRequest):

    results = bm25_service.search(
    query=request.query,
    top_k=request.top_k,
    chunk_config=request.chunk_config,
    metadata_filters=request.metadata_filters
    )

    return {
        "query": request.query,
        "results": results
    }

@app.post("/search/hybrid")
async def search_hybrid(request: BM25SearchRequest):
    results = hybrid_search_service.search(
        query=request.query,
        top_k=request.top_k,
        chunk_config=request.chunk_config,
        metadata_filters=request.metadata_filters
    )

    return {
        "query": request.query,
        "results": results
    }