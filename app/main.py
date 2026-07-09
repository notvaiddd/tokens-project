import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import redis
from pydantic_settings import BaseSettings

from app.apis.v1.proxy import router as proxy_router
from app.services.loop_detector import LoopDetector
from app.services.llm_client import LLMClient

# Setup log formatting
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("agentloop_breaker")

class Settings(BaseSettings):
    redis_url: str = "redis://localhost:6379"
    upstream_api_url: str = "https://api.openai.com/v1"
    upstream_api_key: str = ""
    embedding_model_name: str = "all-MiniLM-L6-v2"

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handles application startup and shutdown lifecycle events.
    Pre-loads the SentenceTransformer model and establishes Redis connection.
    """
    logger.info("Initializing AgentLoop Breaker Reverse Proxy...")
    
    # 1. Initialize Redis
    redis_client = None
    if settings.redis_url:
        try:
            logger.info(f"Connecting to Redis at: {settings.redis_url}")
            # Configure with short timeouts to avoid blocking startup if Redis is down
            redis_client = redis.Redis.from_url(
                settings.redis_url,
                socket_connect_timeout=3.0,
                socket_timeout=3.0,
                decode_responses=False
            )
            # Test connectivity
            redis_client.ping()
            logger.info("Connected to Redis server successfully.")
        except Exception as e:
            logger.warning(
                f"Redis connection failed: {e}.\n"
                f"-> AgentLoop Breaker will fallback to local in-memory dict cache for session tracking."
            )
            redis_client = None

    # 2. Load SentenceTransformer embedding model
    try:
        loop_detector = LoopDetector(redis_client=redis_client, model_name=settings.embedding_model_name)
    except Exception as e:
        logger.critical(f"Critical error loading embedding model '{settings.embedding_model_name}': {e}")
        raise e

    # 3. Setup LLM client
    llm_client = LLMClient(
        upstream_url=settings.upstream_api_url,
        default_api_key=settings.upstream_api_key
    )

    # Store state
    app.state.redis_client = redis_client
    app.state.loop_detector = loop_detector
    app.state.llm_client = llm_client

    yield

    # Shutdown logic
    logger.info("Cleaning up connections...")
    if redis_client:
        try:
            redis_client.close()
            logger.info("Redis connection closed.")
        except Exception as e:
            logger.error(f"Error during Redis close: {e}")

app = FastAPI(
    title="AgentLoop Breaker Reverse Proxy",
    description="A reverse proxy detecting and mitigating multi-agent loop anomalies in LLM completions.",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for easy cross-origin integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route handlers
app.include_router(proxy_router, prefix="/v1")

@app.get("/health")
async def health_check():
    """
    Health check diagnostic endpoint.
    """
    redis_active = hasattr(app.state, "redis_client") and app.state.redis_client is not None
    if redis_active:
        try:
            app.state.redis_client.ping()
            redis_status = "connected"
        except Exception:
            redis_status = "unresponsive"
    else:
        redis_status = "in-memory-fallback"

    return {
        "status": "healthy",
        "redis_connection": redis_status,
        "embedding_model": settings.embedding_model_name,
        "upstream_api_url": settings.upstream_api_url
    }
