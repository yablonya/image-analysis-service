from fastapi import APIRouter, UploadFile, File, HTTPException, status

from app.schemas.response import AnalyzeImageResponse
from app.services.image_validation import InvalidImageError
from app.services.face_detection import FaceDetectionError
from app.services.face_crop import FaceCropError
from app.services.attribute_extractor import AttributeExtractionError
from app.services.pipeline import analyze_profile_image

router = APIRouter()


@router.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "image-analysis-service",
        "version": "0.1.0",
    }


@router.post("/analyze-image", response_model=AnalyzeImageResponse)
async def analyze_image(file: UploadFile = File(...)):
    file_bytes = await file.read()

    try:
        result = analyze_profile_image(
            file_bytes=file_bytes,
            filename=file.filename or "unknown",
            content_type=file.content_type,
        )
        return result

    except InvalidImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except (FaceDetectionError, FaceCropError, AttributeExtractionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
