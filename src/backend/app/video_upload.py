"""Receive and validate streamed video uploads."""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

from fastapi import HTTPException, Request

_ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
_MAX_UPLOAD_BYTES = 100 * 1024 * 1024


@dataclass(frozen=True)
class ReceivedVideo:
    path: Path
    filename: str


@asynccontextmanager
async def receive_video(
    request: Request,
    filename: str,
) -> AsyncIterator[ReceivedVideo]:
    normalized_filename = filename.replace("\\", "/")
    extension = Path(normalized_filename).suffix.lower()
    if extension not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported video extension '{extension or '(none)'}'.",
        )

    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_length = int(content_length)
        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail="Invalid Content-Length header.",
            ) from error
        if declared_length < 0:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.")
        if declared_length > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Video upload exceeds 100 MB.")

    file_descriptor, temporary_name = tempfile.mkstemp(suffix=extension)
    temporary_path = Path(temporary_name)
    bytes_written = 0
    try:
        with os.fdopen(file_descriptor, "wb") as temporary_file:
            async for chunk in request.stream():
                bytes_written += len(chunk)
                if bytes_written > _MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Video upload exceeds 100 MB.",
                    )
                temporary_file.write(chunk)

        if bytes_written == 0:
            raise HTTPException(status_code=400, detail="The uploaded video is empty.")

        yield ReceivedVideo(
            path=temporary_path,
            filename=Path(normalized_filename).name,
        )
    finally:
        temporary_path.unlink(missing_ok=True)
