from app.schemas.response import AnalyzeImageResponse
from app.services.image_validation import validate_and_extract_image_info
from app.services.face_detection import detect_faces
from app.services.face_crop import crop_primary_face
from app.services.attribute_extractor import (
    AttributeExtractionError,
    extract_attributes_from_face_crop,
)


def analyze_profile_image(
    *,
    file_bytes: bytes,
    filename: str,
    content_type: str | None,
) -> AnalyzeImageResponse:
    image_info = validate_and_extract_image_info(file_bytes, content_type)
    face_info = detect_faces(file_bytes)

    warnings = list(face_info["warnings"])

    # Якщо немає обличчя або облич декілька — це не помилка.
    if not face_info["ready_for_attribute_extraction"]:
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

    try:
        attributes = extract_attributes_from_face_crop(crop_result["crop_bytes"])
    except AttributeExtractionError:
        warnings.append(
            "Attribute extraction did not produce a reliable result. The image is accepted, but no facial attributes were extracted."
        )
        attributes = []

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
