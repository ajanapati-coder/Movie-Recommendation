from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
import time
import logging
from contextlib import asynccontextmanager

from config import API_TITLE, API_DESCRIPTION, API_VERSION, API_HOST, API_PORT
from app.api.routes import router as recommendation_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global variable to store startup time
startup_time = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    global startup_time
    startup_time = time.time()
    logger.info("🚀 Starting Movie Recommendation API...")
    
    # Startup tasks can go here
    # For example, pre-loading models or connecting to databases
    
    yield
    
    # Shutdown tasks can go here
    # For example, saving models or closing connections
    logger.info("🛑 Shutting down Movie Recommendation API...")

# Create FastAPI app
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)

# Request timing middleware
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global exception handler: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "timestamp": time.time()
        }
    )

# Include routers
app.include_router(recommendation_router)

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    uptime = time.time() - startup_time if startup_time else 0
    
    return {
        "message": "Welcome to the Movie Recommendation API!",
        "version": API_VERSION,
        "description": API_DESCRIPTION,
        "uptime_seconds": round(uptime, 2),
        "endpoints": {
            "documentation": "/docs",
            "health_check": "/api/v1/health",
            "user_recommendations": "/api/v1/recommendations/user",
            "movie_similarity": "/api/v1/recommendations/movie",
            "search_movies": "/api/v1/search",
            "user_profile": "/api/v1/users/{user_id}/profile",
            "model_info": "/api/v1/models/info",
            "data_summary": "/api/v1/data/summary",
            "popular_movies": "/api/v1/movies/popular",
            "genre_statistics": "/api/v1/genres/stats"
        },
        "algorithms": {
            "collaborative": "Matrix factorization-based collaborative filtering",
            "content": "Genre-based content filtering",
            "hybrid": "Combination of collaborative and content-based approaches"
        }
    }

# Health check endpoint (alternative to the one in routes)
@app.get("/health")
async def health_check_simple():
    """Simple health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "version": API_VERSION
    }

# API info endpoint
@app.get("/api/info")
async def api_info():
    """Get API information and configuration."""
    return {
        "title": API_TITLE,
        "description": API_DESCRIPTION,
        "version": API_VERSION,
        "host": API_HOST,
        "port": API_PORT,
        "features": [
            "User-based movie recommendations",
            "Movie similarity analysis",
            "Content-based filtering",
            "Collaborative filtering",
            "Hybrid recommendation algorithms",
            "Movie search functionality",
            "User profile analysis",
            "Genre statistics",
            "Popular movies ranking"
        ],
        "ml_models": [
            "Collaborative Filtering (Matrix Factorization)",
            "Content-Based Filtering (Genre Similarity)",
            "Hybrid Recommendation System"
        ]
    }

if __name__ == "__main__":
    import uvicorn
    
    logger.info(f"Starting {API_TITLE} v{API_VERSION}")
    logger.info(f"Server will be available at http://{API_HOST}:{API_PORT}")
    logger.info(f"API documentation available at http://{API_HOST}:{API_PORT}/docs")
    
    uvicorn.run(
        "app.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
        log_level="info"
    )
