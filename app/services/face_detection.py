import logging
from functools import lru_cache
from io import BytesIO

import cv2
import numpy as np
from PIL import Image
from insightface.app import FaceAnalysis

from app.core.config import (
    INSIGHTFACE_DET_SIZE,
    INSIGHTFACE_MODEL_NAME,
    INSIGHTFACE_PROVIDERS,
)

logger = logging.getLogger(__name__)


class FaceDetectionError(Exception):
    pass


def image_bytes_to_bgr_array(file_bytes: bytes) -> np.ndarray:
    try:
        with Image.open(BytesIO(file_bytes)) as img:
            rgb_image = img.convert("RGB")
            rgb_array = np.array(rgb_image)
            bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
            return bgr_array
    except Exception as exc:
        raise FaceDetectionError("Failed to decode image for face detection") from exc


@lru_cache(maxsize=1)
def get_face_analyzer() -> FaceAnalysis:
    try:
        logger.info("Initializing InsightFace detector: model=%s", INSIGHTFACE_MODEL_NAME)
        analyzer = FaceAnalysis(
            name=INSIGHTFACE_MODEL_NAME,
            allowed_modules=["detection"],
            providers=INSIGHTFACE_PROVIDERS,
        )
        analyzer.prepare(ctx_id=0, det_size=INSIGHTFACE_DET_SIZE)
        logger.info("InsightFace detector initialized successfully")
        return analyzer
    except Exception as exc:
        logger.exception("Failed to initialize InsightFace detector")
        raise FaceDetectionError("Failed to initialize face detector") from exc


def detect_faces(file_bytes: bytes) -> dict:
    image_bgr = image_bytes_to_bgr_array(file_bytes)
    analyzer = get_face_analyzer()

    try:
        faces = analyzer.get(image_bgr)
    except Exception as exc:
        logger.exception("Face detection failed during inference")
        raise FaceDetectionError("Face detection failed during inference") from exc

    face_count = len(faces)
    logger.info("Face detection completed: face_count=%s", face_count)

    if face_count == 0:
        logger.info("No face detected, attribute extraction will be skipped")
        return {
            "face_detected": False,
            "multiple_faces": False,
            "face_count": 0,
            "primary_face_bbox": None,
            "warnings": [
                "No face detected. The image is accepted, but no facial attributes can be extracted from it."
            ],
            "ready_for_attribute_extraction": False,
        }

    if face_count > 1:
        logger.info("Multiple faces detected, attribute extraction will be skipped")
        return {
            "face_detected": False,
            "multiple_faces": True,
            "face_count": face_count,
            "primary_face_bbox": None,
            "warnings": [
                "Multiple faces detected. The image is accepted, but facial attributes will not be extracted."
            ],
            "ready_for_attribute_extraction": False,
        }

    primary_face = faces[0]
    x1, y1, x2, y2 = primary_face.bbox.tolist()

    logger.info(
        "Single face detected successfully: bbox=(%.2f, %.2f, %.2f, %.2f)",
        x1, y1, x2, y2,
    )

    return {
        "face_detected": True,
        "multiple_faces": False,
        "face_count": 1,
        "primary_face_bbox": {
            "x1": float(x1),
            "y1": float(y1),
            "x2": float(x2),
            "y2": float(y2),
        },
        "warnings": [],
        "ready_for_attribute_extraction": True,
    }
