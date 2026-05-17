from io import BytesIO
from PIL import Image

from app.core.config import ALLOWED_CONTENT_TYPES, ALLOWED_IMAGE_FORMATS, MAX_FILE_SIZE_BYTES


class InvalidImageError(Exception):
    pass


def validate_upload_constraints(file_bytes: bytes, content_type: str | None) -> None:
    if not file_bytes:
        raise InvalidImageError("Empty file")

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise InvalidImageError("File is too large. Maximum allowed size is 5 MB.")

    if content_type not in ALLOWED_CONTENT_TYPES:
        raise InvalidImageError("Unsupported file type. Allowed types: JPEG, PNG, WEBP.")


def validate_and_extract_image_info(file_bytes: bytes, content_type: str | None) -> dict:
    validate_upload_constraints(file_bytes, content_type)

    try:
        verification_buffer = BytesIO(file_bytes)
        with Image.open(verification_buffer) as img:
            img.verify()

        info_buffer = BytesIO(file_bytes)
        with Image.open(info_buffer) as img:
            image_format = img.format or "UNKNOWN"

            if image_format not in ALLOWED_IMAGE_FORMATS:
                raise InvalidImageError("Unsupported image format. Allowed formats: JPEG, PNG, WEBP.")

            return {
                "format": image_format,
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
            }

    except InvalidImageError:
        raise
    except Exception as exc:
        raise InvalidImageError("Uploaded file is not a valid image") from exc
