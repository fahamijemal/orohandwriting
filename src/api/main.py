"""FastAPI application for Afaan Oromo Handwriting Recognition.

Serves the OCR model via REST API with endpoints for single image
recognition, batch processing, and annotation submission.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.api.dependencies import get_model_manager, init_model_manager
from src.api.routes import router
from src.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load models on startup, cleanup on shutdown."""
    logger.info("Starting OroHandwriting API...")

    # Load configuration
    config_path = os.environ.get("ORO_CONFIG", "configs/default.yaml")
    cfg = load_config(config_path=config_path)

    # Initialize model manager
    manager = init_model_manager(cfg)

    # Load models based on available checkpoints
    checkpoint_dir = Path(cfg.get("paths", {}).get("checkpoint_dir", "checkpoints"))

    crnn_checkpoint = checkpoint_dir / "crnn_best.pt"
    if crnn_checkpoint.exists():
        manager.load_crnn(str(crnn_checkpoint))
        logger.info("CRNN model loaded from checkpoint")
    else:
        # Load with random weights for demo/development
        manager.load_crnn()
        logger.warning("CRNN loaded without checkpoint (demo mode)")

    trocr_checkpoint = checkpoint_dir / "trocr"
    if trocr_checkpoint.exists():
        manager.load_trocr(str(trocr_checkpoint))
        logger.info("TrOCR model loaded from checkpoint")

    logger.info(f"Models loaded: {manager.loaded_models}")
    logger.info(f"Device: {manager.device}")

    yield

    # Cleanup
    logger.info("Shutting down OroHandwriting API...")


# Create FastAPI app
app = FastAPI(
    title="OroHandwriting API",
    description=(
        "Afaan Oromo Handwriting Recognition System for Digitizing "
        "Ethiopian Educational Records. Upload document images to receive "
        "recognized text in Qubee (Latin-based Oromo script)."
    ),
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router)


# Serve frontend static files if built
frontend_dist = Path("frontend/dist")
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "OroHandwriting API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/api/health",
    }
