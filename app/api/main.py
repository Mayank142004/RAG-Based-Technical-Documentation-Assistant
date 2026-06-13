"""
FastAPI application — entry point for the Adaptive RAG API.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router

app = FastAPI(
    title="Adaptive RAG System",
    description=(
        "A self-corrective RAG pipeline built with LangGraph. "
        "Features query analysis, document grading, hallucination checking, "
        "web search fallback, and conversation memory."
    ),
    version="1.0.0",
)

# CORS — allow Streamlit and other frontends to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(router)


@app.on_event("startup")
async def startup_event():
    """Log startup info."""
    print("🚀 Adaptive RAG API is starting up...")
    print("📖 API docs available at: http://localhost:8000/docs")
