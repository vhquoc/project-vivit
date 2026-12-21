"""HTTP routes for the video analysis application."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from app.model_runtime import MODEL_DIR, get_analyzer, model_is_ready
from app.video_upload import receive_video

_STATIC_DIR = Path(__file__).resolve().parents[2] / "frontend"
_logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/", response_class=FileResponse)
async def index() -> FileResponse:
    return FileResponse(_STATIC_DIR / "index.html")


@router.get("/api/health")
async def health() -> dict[str, object]:
    ready = model_is_ready()
    return {
        "status": "ready" if ready else "model_required",
        "model_ready": ready,
        "model_dir": str(MODEL_DIR),
        "message": (
            "Model checkpoint is available."
            if ready
            else "Train a model before analyzing videos."
        ),
    }


@router.post("/api/analyze")
async def analyze_video(
    request: Request,
    filename: str = Query(..., min_length=1, max_length=255),
    top_k: int = Query(5, ge=1, le=10),
) -> dict[str, object]:
    async with receive_video(request, filename) as video:
        try:
            analyzer = await run_in_threadpool(get_analyzer)
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

        try:
            result = await run_in_threadpool(
                analyzer.analyze,
                video.path,
                top_k,
            )
        except (OSError, RuntimeError, ValueError) as error:
            _logger.exception("Could not decode or analyze uploaded video")
            raise HTTPException(
                status_code=400,
                detail=f"Could not decode or analyze this video: {error}",
            ) from error
        return {"filename": video.filename, **result}
