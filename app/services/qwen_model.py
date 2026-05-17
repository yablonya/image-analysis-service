from functools import lru_cache

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

from app.core.config import (
    QWEN_MODEL_ID,
    QWEN_MIN_PIXELS,
    QWEN_MAX_PIXELS,
)


class QwenModelLoadError(Exception):
    pass


@lru_cache(maxsize=1)
def get_qwen_model_and_processor():
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            QWEN_MODEL_ID,
            torch_dtype="auto",
            device_map="auto",
        )

        processor = AutoProcessor.from_pretrained(
            QWEN_MODEL_ID,
            min_pixels=QWEN_MIN_PIXELS,
            max_pixels=QWEN_MAX_PIXELS,
        )

        return model, processor

    except Exception as exc:
        raise QwenModelLoadError("Failed to load Qwen2.5-VL model or processor") from exc
