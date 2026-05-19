import json
import logging
import os
import tempfile

from qwen_vl_utils import process_vision_info

from app.core.config import (
    ALLOWED_FACE_ATTRIBUTES,
    ATTRIBUTE_CONFIDENCE_THRESHOLD,
    QWEN_MAX_NEW_TOKENS,
    QWEN_MAX_PARSE_RETRIES,
)
from app.services.qwen_model import (
    QwenModelLoadError,
    get_qwen_model_and_processor,
)

logger = logging.getLogger(__name__)


class AttributeExtractionError(Exception):
    pass


class AttributeParseError(AttributeExtractionError):
    pass


def build_attribute_prompt(attempt: int = 1) -> str:
    allowed = ", ".join(ALLOWED_FACE_ATTRIBUTES)

    retry_note = ""
    if attempt > 1:
        retry_note = """
IMPORTANT:
Your previous response was invalid or could not be parsed.
You must return ONLY valid JSON this time.
Do not add any explanation.
Do not add markdown.
Do not wrap the JSON in code fences.
""".strip()

    return f"""
You are a strict face-attribute extractor.

Analyze only the single main face visible in the image.
Focus only on clearly visible facial and near-head attributes.
Do not guess.
Do not infer hidden, obstructed, shadowed, or partially visible traits.
Return true only if the attribute is clearly visible.
Return false only if the relevant area is clearly visible and the attribute is clearly absent.
If uncertain, return null.

{retry_note}

Allowed attributes:
[{allowed}]

Attribute guidance:
- glasses: regular eyeglasses
- sunglasses: dark or tinted glasses intended as sunglasses
- beard: clearly visible beard
- mustache: clearly visible mustache
- stubble: short facial hair / light beard growth
- smile: clearly visible smile
- long_hair: hair appears long
- short_hair: hair appears short
- bangs: bangs / fringe visible on the forehead
- curly_hair: visibly curly hair
- straight_hair: visibly straight hair
- hair_tied_back: hair is tied back or pulled back
- hat: hat or cap visible
- hood: hood visible
- mask: face mask visible
- visible_piercing: visible facial piercing
- earrings: visible earrings
- makeup_visible: visible makeup
- freckles: clearly visible freckles
- bald: bald or mostly shaved head

Rules:
- Return an object with exactly one key: "attributes"
- "attributes" must be a list
- Each item must contain:
  - "name": one of the allowed attribute names
  - "value": true, false, or null
  - "confidence": a number between 0 and 1, or null
- Never return attributes outside the allowed list
- Never add extra keys
- Never add explanations

Expected JSON shape:
{{
  "attributes": [
    {{"name": "glasses", "value": true, "confidence": 0.91}}
  ]
}}
""".strip()


def extract_first_json_object(text: str) -> dict:
    text = text.strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end <= start:
        raise AttributeParseError("Model did not return a valid JSON object")

    json_text = text[start:end + 1]

    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise AttributeParseError("Failed to parse model JSON output") from exc

    if not isinstance(parsed, dict):
        raise AttributeParseError("Parsed model output is not a JSON object")

    return parsed


def keep_higher_confidence(attributes_by_name: dict, attr_a: str, attr_b: str) -> None:
    a = attributes_by_name.get(attr_a)
    b = attributes_by_name.get(attr_b)

    if not a or not b:
        return

    if a["value"] is True and b["value"] is True:
        if a["confidence"] >= b["confidence"]:
            attributes_by_name.pop(attr_b, None)
        else:
            attributes_by_name.pop(attr_a, None)


def apply_attribute_conflict_rules(attributes_by_name: dict) -> None:
    def is_true(name: str) -> bool:
        item = attributes_by_name.get(name)
        return bool(item and item["value"] is True)

    def remove_names(names: list[str]) -> None:
        for name in names:
            attributes_by_name.pop(name, None)

    if is_true("sunglasses"):
        attributes_by_name.pop("glasses", None)

    if is_true("beard"):
        attributes_by_name.pop("stubble", None)

    keep_higher_confidence(attributes_by_name, "long_hair", "short_hair")
    keep_higher_confidence(attributes_by_name, "curly_hair", "straight_hair")
    keep_higher_confidence(attributes_by_name, "hat", "hood")

    if is_true("bald"):
        remove_names([
            "long_hair",
            "short_hair",
            "bangs",
            "curly_hair",
            "straight_hair",
            "hair_tied_back",
        ])

    if is_true("hat") or is_true("hood"):
        remove_names([
            "long_hair",
            "short_hair",
            "bangs",
            "curly_hair",
            "straight_hair",
            "hair_tied_back",
            "bald",
        ])

    if is_true("mask"):
        remove_names([
            "smile",
            "beard",
            "mustache",
            "stubble",
        ])


def normalize_attributes(raw: dict) -> list[dict]:
    if not isinstance(raw, dict):
        raise AttributeParseError("Model output is not a JSON object")

    items = raw.get("attributes")
    if not isinstance(items, list):
        raise AttributeParseError("Model output does not contain a valid 'attributes' list")

    allowed = set(ALLOWED_FACE_ATTRIBUTES)
    attributes_by_name: dict[str, dict] = {}

    for item in items:
        if not isinstance(item, dict):
            continue

        name = item.get("name")
        value = item.get("value")
        confidence = item.get("confidence")

        if name not in allowed:
            continue

        if value not in (True, False, None):
            continue

        if confidence is None:
            continue

        try:
            confidence = float(confidence)
        except Exception:
            continue

        confidence = max(0.0, min(1.0, confidence))

        if confidence < ATTRIBUTE_CONFIDENCE_THRESHOLD:
            continue

        candidate = {
            "name": name,
            "value": value,
            "confidence": round(confidence, 4),
        }

        existing = attributes_by_name.get(name)
        if existing is None or candidate["confidence"] > existing["confidence"]:
            attributes_by_name[name] = candidate

    apply_attribute_conflict_rules(attributes_by_name)

    normalized = sorted(
        attributes_by_name.values(),
        key=lambda x: ALLOWED_FACE_ATTRIBUTES.index(x["name"]),
    )

    return normalized


def run_single_qwen_attempt(crop_bytes: bytes, attempt: int) -> list[dict]:
    logger.info("Starting attribute extraction attempt %s", attempt)

    try:
        model, processor = get_qwen_model_and_processor()
    except QwenModelLoadError as exc:
        logger.exception("Failed to load Qwen model/processor")
        raise AttributeExtractionError(str(exc)) from exc

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(crop_bytes)
            temp_path = tmp.name

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": f"file://{temp_path}",
                    },
                    {
                        "type": "text",
                        "text": build_attribute_prompt(attempt=attempt),
                    },
                ],
            }
        ]

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        inputs = inputs.to(model.device)

        generated_ids = model.generate(
            **inputs,
            max_new_tokens=QWEN_MAX_NEW_TOKENS,
        )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        parsed = extract_first_json_object(output_text)
        normalized = normalize_attributes(parsed)

        logger.info(
            "Attribute extraction attempt %s succeeded: kept_attributes=%s",
            attempt,
            len(normalized),
        )

        return normalized

    except AttributeParseError:
        logger.warning("Attribute extraction attempt %s returned unparsable output", attempt)
        raise
    except Exception as exc:
        logger.exception("Unexpected attribute extraction failure on attempt %s", attempt)
        raise AttributeExtractionError("Failed to extract attributes from face crop") from exc

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


def extract_attributes_from_face_crop(crop_bytes: bytes) -> list[dict]:
    last_parse_error = None

    for attempt in range(1, QWEN_MAX_PARSE_RETRIES + 1):
        try:
            return run_single_qwen_attempt(crop_bytes, attempt)

        except AttributeParseError as exc:
            last_parse_error = exc
            continue

        except AttributeExtractionError:
            raise

    logger.warning(
        "Attribute extraction failed after %s parse retries",
        QWEN_MAX_PARSE_RETRIES,
    )
    raise AttributeExtractionError(
        f"Failed to get a parseable attribute response after {QWEN_MAX_PARSE_RETRIES} attempts"
    ) from last_parse_error
