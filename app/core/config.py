MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}

ALLOWED_IMAGE_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP",
}

INSIGHTFACE_MODEL_NAME = "buffalo_l"
INSIGHTFACE_PROVIDERS = ["CPUExecutionProvider"]
INSIGHTFACE_DET_SIZE = (640, 640)

FACE_CROP_PADDING_RATIO = 0.25
FACE_CROP_OUTPUT_FORMAT = "JPEG"

QWEN_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

QWEN_MIN_PIXELS = 256 * 28 * 28
QWEN_MAX_PIXELS = 768 * 28 * 28
QWEN_MAX_NEW_TOKENS = 160

ATTRIBUTE_CONFIDENCE_THRESHOLD = 0.80
QWEN_MAX_PARSE_RETRIES = 3

ALLOWED_FACE_ATTRIBUTES = [
    "glasses",
    "sunglasses",
    "beard",
    "mustache",
    "stubble",
    "smile",
    "long_hair",
    "short_hair",
    "bangs",
    "curly_hair",
    "straight_hair",
    "hair_tied_back",
    "hat",
    "hood",
    "mask",
    "visible_piercing",
    "earrings",
    "makeup_visible",
    "freckles",
    "bald",
]
