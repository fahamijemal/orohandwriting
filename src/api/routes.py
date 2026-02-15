"""FastAPI route definitions for the OCR API."""

from __future__ import annotations

import io
import logging
import time
import zipfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.api.dependencies import get_model_manager
from src.api.schemas import (
    AnnotationResponse,
    AnnotationSubmission,
    BatchItem,
    BatchResponse,
    ErrorResponse,
    HealthResponse,
    ModelInfo,
    ModelsResponse,
    RecognizedLine,
    RecognizeResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["recognition"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health and loaded models."""
    manager = get_model_manager()
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        models_loaded=manager.loaded_models,
        device=manager.device,
    )


@router.get("/models", response_model=ModelsResponse)
async def list_models():
    """List available models and their status."""
    manager = get_model_manager()

    models = []
    for name in ["crnn", "trocr"]:
        info = manager.get_model_info(name)
        models.append(
            ModelInfo(
                name=name,
                type="CTC" if name == "crnn" else "Seq2Seq",
                loaded=info.get("loaded", False),
                parameters=info.get("parameters"),
            )
        )

    return ModelsResponse(models=models)


@router.post("/recognize", response_model=RecognizeResponse)
async def recognize(
    file: UploadFile = File(..., description="Document image file"),
    model_name: str = Form(default="crnn", description="Model to use"),
    use_language_model: bool = Form(default=True, description="Apply LM post-processing"),
):
    """Recognize handwritten text from a single document image.

    Upload a document image (JPG, PNG, TIFF) and receive the recognized
    Afaan Oromo text with confidence scores and line bounding boxes.
    """
    start_time = time.time()

    # Validate file
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Expected an image file.",
        )

    # Get recognizer
    manager = get_model_manager()
    recognizer = manager.get_recognizer(model_name)

    if recognizer is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_name}' is not loaded. Available: {manager.loaded_models}",
        )

    # Read and decode image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Failed to decode image file.")

    # Run recognition
    try:
        result = recognizer.recognize_image(image)
    except Exception as e:
        logger.exception("Recognition failed")
        raise HTTPException(status_code=500, detail=f"Recognition failed: {str(e)}")

    processing_time = (time.time() - start_time) * 1000

    # Build response
    lines = [
        RecognizedLine(
            text=line.text,
            confidence=line.confidence,
            raw_text=line.raw_text,
            line_index=line.line_index,
            bbox=list(line.bbox),
        )
        for line in result.lines
    ]

    return RecognizeResponse(
        success=True,
        lines=lines,
        full_text=result.full_text,
        num_lines=result.num_lines,
        average_confidence=result.average_confidence,
        processing_time_ms=round(processing_time, 2),
        model_used=model_name,
        metadata=result.metadata,
    )


@router.post("/batch", response_model=BatchResponse)
async def batch_recognize(
    file: UploadFile = File(..., description="ZIP file containing document images"),
    model_name: str = Form(default="crnn"),
):
    """Batch recognize handwritten text from multiple document images.

    Upload a ZIP file containing document images. Returns recognition
    results for each image.
    """
    start_time = time.time()

    if not file.filename or not file.filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Expected a ZIP file.")

    manager = get_model_manager()
    recognizer = manager.get_recognizer(model_name)

    if recognizer is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_name}' is not loaded.",
        )

    # Read ZIP file
    contents = await file.read()
    results: list[BatchItem] = []
    processed = 0
    failed = 0

    try:
        with zipfile.ZipFile(io.BytesIO(contents)) as zf:
            image_extensions = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"}

            for name in zf.namelist():
                ext = Path(name).suffix.lower()
                if ext not in image_extensions:
                    continue

                try:
                    img_bytes = zf.read(name)
                    nparr = np.frombuffer(img_bytes, np.uint8)
                    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                    if image is None:
                        failed += 1
                        continue

                    result = recognizer.recognize_image(image)
                    processed += 1

                    lines = [
                        RecognizedLine(
                            text=line.text,
                            confidence=line.confidence,
                            raw_text=line.raw_text,
                            line_index=line.line_index,
                            bbox=list(line.bbox),
                        )
                        for line in result.lines
                    ]

                    results.append(
                        BatchItem(
                            filename=name,
                            result=RecognizeResponse(
                                success=True,
                                lines=lines,
                                full_text=result.full_text,
                                num_lines=result.num_lines,
                                average_confidence=result.average_confidence,
                                model_used=model_name,
                            ),
                        )
                    )
                except Exception as e:
                    logger.warning(f"Failed to process {name}: {e}")
                    failed += 1

    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Invalid ZIP file.")

    total_time = (time.time() - start_time) * 1000

    return BatchResponse(
        success=True,
        total_files=processed + failed,
        processed=processed,
        failed=failed,
        results=results,
        total_processing_time_ms=round(total_time, 2),
    )


@router.post("/annotate", response_model=AnnotationResponse)
async def submit_annotation(annotation: AnnotationSubmission):
    """Submit a ground truth correction for active learning.

    Used by annotators to correct recognition errors, which can be
    incorporated into training data for model improvement.
    """
    # Save annotation to file
    annotations_dir = Path("data/annotations/corrections")
    annotations_dir.mkdir(parents=True, exist_ok=True)

    import json

    annotation_file = annotations_dir / "corrections.jsonl"
    with open(annotation_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(annotation.model_dump()) + "\n")

    logger.info(
        f"Annotation saved: '{annotation.original_text}' -> '{annotation.corrected_text}'"
    )

    return AnnotationResponse(
        success=True,
        message="Annotation saved successfully",
    )
