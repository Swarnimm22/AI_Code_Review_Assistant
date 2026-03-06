from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
import time
import logging

from model import load_model, generate_review

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up - loading model...")
    load_model()
    logger.info("Model loaded - API ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="AI Code Review Assistant",
    description="Fine-tuned TinyLlama 1.1B for automated Python code review",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ReviewRequest(BaseModel):
    code: str
    max_length: int = 300

class ReviewResponse(BaseModel):
    review: str
    model: str
    inference_time_seconds: float


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model": "Swarnimm22HF/ai-code-review-tinyllama"
    }


@app.post("/review", response_model=ReviewResponse)
async def review_code(request: ReviewRequest):
    if not request.code.strip():
        raise HTTPException(status_code=400, detail="Code cannot be empty.")
    if len(request.code) > 5000:
        raise HTTPException(status_code=400, detail="Code too long. Max 5000 characters.")

    try:
        logger.info(f"Generating review for {len(request.code)} character snippet...")
        start_time = time.time()

        review = generate_review(request.code, request.max_length)

        inference_time = time.time() - start_time
        logger.info(f"Review generated in {inference_time:.2f}s")

        return ReviewResponse(
            review=review,
            model="Swarnimm22HF/ai-code-review-tinyllama",
            inference_time_seconds=round(inference_time, 2)
        )

    except Exception as e:
        logger.error(f"Inference failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")


@app.get("/")
async def root():
    return {
        "message": "AI Code Review Assistant API",
        "docs": "/docs",
        "health": "/health",
        "review": "/review"
    }
