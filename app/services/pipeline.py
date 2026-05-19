import logging

from app.schemas.response import AnalyzeImageResponse
from app.services.image_validation import validate_and_extract_image_info
from app.services.face_detection import detect_faces
from app.services.face_crop import crop_primary_face
from app.services.attribute_extractor import (
    AttributeExtractionError,
    extract_attributes_from_face_crop,
)

logger = logging.getLogger(__name__)


def analyze_profile_image(
    *,
    file_bytes: bytes,
    filename: str,
    content_type: str | None,
    request_id: str | None = None,
    source_type: str = "upload",
) -> AnalyzeImageResponse:
    logger.info(
        "Pipeline started: request_id=%s, source_type=%s, filename=%s, content_type=%s, size_bytes=%s",
        request_id,
        source_type,
        filename,
        content_type,
        len(file_bytes),
    )

    image_info = validate_and_extract_image_info(file_bytes, content_type)
    logger.info(
        "Image validation passed: request_id=%s, format=%s, width=%s, height=%s",
        request_id,
        image_info["format"],
        image_info["width"],
        image_info["height"],
    )

    face_info = detect_faces(file_bytes)
    warnings = list(face_info["warnings"])

    if not face_info["ready_for_attribute_extraction"]:
        logger.info(
            "Pipeline completed with skipped attribute extraction: request_id=%s, face_detected=%s, multiple_faces=%s, face_count=%s",
            request_id,
            face_info["face_detected"],
            face_info["multiple_faces"],
            face_info["face_count"],
        )
        return AnalyzeImageResponse(
            status="completed",
            face_detected=face_info["face_detected"],
            multiple_faces=face_info["multiple_faces"],
            face_count=face_info["face_count"],
            ready_for_attribute_extraction=False,
            received_file={
                "filename": filename or "unknown",
                "content_type": content_type,
                "size_bytes": len(file_bytes),
            },
            image=image_info,
            primary_face_bbox=face_info["primary_face_bbox"],
            crop=None,
            attributes=[],
            warnings=warnings,
            error=None,
        )

    crop_result = crop_primary_face(file_bytes, face_info["primary_face_bbox"])
    logger.info(
        "Primary face crop created: request_id=%s, crop_width=%s, crop_height=%s",
        request_id,
        crop_result["crop_info"]["width"],
        crop_result["crop_info"]["height"],
    )

    try:
        attributes = extract_attributes_from_face_crop(crop_result["crop_bytes"])
    except AttributeExtractionError:
        warnings.append(
            "Attribute extraction did not produce a reliable result. The image is accepted, but no facial attributes were extracted."
        )
        logger.warning(
            "Attribute extraction fallback triggered: request_id=%s",
            request_id,
        )
        attributes = []

    logger.info(
        "Pipeline completed successfully: request_id=%s, extracted_attributes=%s",
        request_id,
        len(attributes),
    )

    return AnalyzeImageResponse(
        status="completed",
        face_detected=face_info["face_detected"],
        multiple_faces=face_info["multiple_faces"],
        face_count=face_info["face_count"],
        ready_for_attribute_extraction=True,
        received_file={
            "filename": filename or "unknown",
            "content_type": content_type,
            "size_bytes": len(file_bytes),
        },
        image=image_info,
        primary_face_bbox=face_info["primary_face_bbox"],
        crop=crop_result["crop_info"],
        attributes=attributes,
        warnings=warnings,
        error=None,
    )
