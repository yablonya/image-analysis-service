import logging
from uuid import uuid4

from fastapi import APIRouter, UploadFile, File, HTTPException, status, Depends

from app.api.dependencies import verify_internal_api_key
from app.schemas.request import AnalyzeImageUrlRequest
from app.schemas.response import AnalyzeImageResponse
from app.services.image_validation import InvalidImageError
from app.services.face_detection import FaceDetectionError
from app.services.face_crop import FaceCropError
from app.services.attribute_extractor import AttributeExtractionError
from app.services.image_loader import ImageDownloadError, download_image_from_url, safe_url_for_logs
from app.services.pipeline import analyze_profile_image

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "image-analysis-service",
        "version": "0.1.0",
    }


@router.post(
    "/analyze-image",
    response_model=AnalyzeImageResponse,
    dependencies=[Depends(verify_internal_api_key)],
)
async def analyze_image(file: UploadFile = File(...)):
    request_id = str(uuid4())
    file_bytes = await file.read()

    logger.info(
        "Received analyze-image request: request_id=%s, filename=%s, content_type=%s, size_bytes=%s",
        request_id,
        file.filename,
        file.content_type,
        len(file_bytes),
    )

    try:
        result = analyze_profile_image(
            file_bytes=file_bytes,
            filename=file.filename or "unknown",
            content_type=file.content_type,
            request_id=request_id,
            source_type="upload",
        )
        return result

    except InvalidImageError as exc:
        logger.warning(
            "Image validation failed: request_id=%s, reason=%s",
            request_id,
            str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except (FaceDetectionError, FaceCropError, AttributeExtractionError) as exc:
        logger.exception(
            "Analyze-image request failed: request_id=%s",
            request_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.post(
    "/analyze-image-url",
    response_model=AnalyzeImageResponse,
    dependencies=[Depends(verify_internal_api_key)],
)
async def analyze_image_url(payload: AnalyzeImageUrlRequest):
    request_id = str(uuid4())
    safe_url = safe_url_for_logs(str(payload.image_url))

    logger.info(
        "Received analyze-image-url request: request_id=%s, image_url=%s, filename=%s",
        request_id,
        safe_url,
        payload.filename,
    )

    try:
        downloaded = await download_image_from_url(str(payload.image_url))
    except ImageDownloadError as exc:
        logger.warning(
            "Image download failed: request_id=%s, reason=%s",
            request_id,
            exc.message,
        )
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        ) from exc

    filename = payload.filename or downloaded["filename"] or "remote-image"
    content_type = downloaded["content_type"]
    file_bytes = downloaded["file_bytes"]

    try:
        result = analyze_profile_image(
            file_bytes=file_bytes,
            filename=filename,
            content_type=content_type,
            request_id=request_id,
            source_type="url",
        )
        return result

    except InvalidImageError as exc:
        logger.warning(
            "Downloaded image validation failed: request_id=%s, reason=%s",
            request_id,
            str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except (FaceDetectionError, FaceCropError, AttributeExtractionError) as exc:
        logger.exception(
            "Analyze-image-url request failed: request_id=%s",
            request_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
