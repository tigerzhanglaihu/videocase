"""HTTP API entry point for the standalone video OCR tool."""

from __future__ import annotations

import tempfile
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from business.paddleocr_bussiness_main import recognize_image, validate_key
from utils.paddleocr_main import FileExtractionError


class OcrResponse(BaseModel):
    """OCR lines represented as ``[box, text, confidence]`` triples."""

    items: list[tuple[list[list[float]], str, float | None]]


app = FastAPI(title="Video OCR Service")
ALLOWED_CLIENT_IPS = {
    ip.strip()
    for ip in os.environ.get("PADDLE_OCR_ALLOWED_CLIENT_IPS", "172.17.231.228").split(",")
    if ip.strip()
}


@app.middleware("http")
async def restrict_client_ip(request: Request, call_next):
    """Restrict OCR calls to configured direct client addresses."""
    if request.url.path == "/api/ocr/recognize":
        client_ip = request.client.host if request.client else None
        if client_ip not in ALLOWED_CLIENT_IPS:
            return JSONResponse(status_code=403, content={"detail": "Client IP is not allowed"})
    return await call_next(request)


@app.post("/api/ocr/recognize", response_model=OcrResponse)
def recognize_uploaded_image(
    file: UploadFile | None = File(default=None),
    image: UploadFile | None = File(default=None),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> OcrResponse:
    """Recognize an uploaded image, requiring an Authorization Bearer key."""
    scheme, separator, token = (authorization or "").partition(" ")
    if not separator or scheme.lower() != "bearer" or not validate_key(token.strip()):
        raise HTTPException(status_code=401, detail="Invalid or missing bearer token")

    uploaded_image = file or image
    if uploaded_image is None:
        raise HTTPException(status_code=422, detail="Multipart field 'file' is required")

    suffix = Path(uploaded_image.filename or "image").suffix
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
            temporary_file.write(uploaded_image.file.read())
            temporary_path = Path(temporary_file.name)

        return OcrResponse(items=recognize_image(temporary_path))
    except FileExtractionError as exc:
        status_code = 422 if exc.code == "invalid_image" else 500
        detail = "Image could not be decoded" if status_code == 422 else "OCR recognition failed"
        raise HTTPException(status_code=status_code, detail=detail) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="OCR recognition failed") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8010)
