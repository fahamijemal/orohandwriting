"""Pydantic schemas for API request/response models."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


# --- Request Schemas ---


class RecognizeRequest(BaseModel):
    """Request body for additional recognition parameters."""

    model_name: str = Field(default="crnn", description="Model to use: 'crnn' or 'trocr'")
    use_language_model: bool = Field(default=True, description="Apply LM post-processing")
    beam_width: int = Field(default=10, ge=1, le=100, description="Beam search width")
    confidence_threshold: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Minimum confidence threshold"
    )


class AnnotationSubmission(BaseModel):
    """Ground truth correction submission for active learning."""

    image_path: str = Field(description="Path to the original image")
    original_text: str = Field(description="Original recognized text")
    corrected_text: str = Field(description="Human-corrected text")
    line_index: int = Field(default=0, description="Text line index")
    annotator_id: Optional[str] = Field(default=None, description="Annotator identifier")


# --- Response Schemas ---


class RecognizedLine(BaseModel):
    """A single recognized text line."""

    text: str = Field(description="Recognized text")
    confidence: float = Field(description="Recognition confidence [0, 1]")
    raw_text: str = Field(default="", description="Text before post-processing")
    line_index: int = Field(default=0, description="Line index in document")
    bbox: list[int] = Field(default=[0, 0, 0, 0], description="Bounding box [x, y, w, h]")


class RecognizeResponse(BaseModel):
    """Response for single image recognition."""

    success: bool = True
    lines: list[RecognizedLine] = Field(default_factory=list)
    full_text: str = Field(default="", description="All lines concatenated")
    num_lines: int = Field(default=0)
    average_confidence: float = Field(default=0.0)
    processing_time_ms: float = Field(default=0.0)
    model_used: str = Field(default="crnn")
    metadata: dict[str, Any] = Field(default_factory=dict)


class BatchItem(BaseModel):
    """A single item in a batch recognition response."""

    filename: str
    result: RecognizeResponse


class BatchResponse(BaseModel):
    """Response for batch recognition."""

    success: bool = True
    total_files: int = 0
    processed: int = 0
    failed: int = 0
    results: list[BatchItem] = Field(default_factory=list)
    total_processing_time_ms: float = 0.0


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    version: str = "0.1.0"
    models_loaded: list[str] = Field(default_factory=list)
    device: str = "cpu"


class ModelInfo(BaseModel):
    """Information about an available model."""

    name: str
    type: str
    loaded: bool = False
    parameters: Optional[int] = None
    checkpoint_path: Optional[str] = None


class ModelsResponse(BaseModel):
    """Response listing available models."""

    models: list[ModelInfo] = Field(default_factory=list)


class AnnotationResponse(BaseModel):
    """Response for annotation submission."""

    success: bool = True
    message: str = "Annotation saved successfully"


class ErrorResponse(BaseModel):
    """Error response."""

    success: bool = False
    error: str
    detail: Optional[str] = None
