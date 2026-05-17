from io import BytesIO
from PIL import Image

from app.core.config import FACE_CROP_PADDING_RATIO, FACE_CROP_OUTPUT_FORMAT


class FaceCropError(Exception):
    pass


def crop_primary_face(file_bytes: bytes, bbox: dict) -> dict:
    try:
        with Image.open(BytesIO(file_bytes)) as img:
            image = img.convert("RGB")
            width, height = image.size

            x1 = int(bbox["x1"])
            y1 = int(bbox["y1"])
            x2 = int(bbox["x2"])
            y2 = int(bbox["y2"])

            face_width = x2 - x1
            face_height = y2 - y1

            pad_x = int(face_width * FACE_CROP_PADDING_RATIO)
            pad_y = int(face_height * FACE_CROP_PADDING_RATIO)

            crop_x1 = max(0, x1 - pad_x)
            crop_y1 = max(0, y1 - pad_y)
            crop_x2 = min(width, x2 + pad_x)
            crop_y2 = min(height, y2 + pad_y)

            cropped = image.crop((crop_x1, crop_y1, crop_x2, crop_y2))

            output_buffer = BytesIO()
            cropped.save(output_buffer, format=FACE_CROP_OUTPUT_FORMAT)
            crop_bytes = output_buffer.getvalue()

            return {
                "crop_bytes": crop_bytes,
                "crop_info": {
                    "format": FACE_CROP_OUTPUT_FORMAT,
                    "width": cropped.width,
                    "height": cropped.height,
                },
            }

    except Exception as exc:
        raise FaceCropError("Failed to crop primary face") from exc
