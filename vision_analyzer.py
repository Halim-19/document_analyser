"""
Vision-LLM extraction pipeline for Algerian national ID cards.

Replaces the PaddleOCR + text-extraction two-step pipeline with a
single call to a vision-capable LLM (Groq's qwen/qwen3.6-27b), which
reads the card image directly and returns structured JSON. No local
OCR library, no paddlepaddle - just an HTTP call.

Trade-offs vs. the PaddleOCR pipeline, so you can decide if this is
the right call for production:
  + No local ML runtime, no environment-specific crashes, works
    identically on any machine that can make an HTTPS request.
  + Simpler code - one API call instead of detect -> group -> refine
    -> extract.
  - Costs money per request (Groq's vision pricing) instead of free
    local inference.
  - No fine-grained bounding boxes, so the "wide merged box" class of
    bug simply doesn't apply here - but you also lose the ability to
    build the debug overlay that visualized it.
  - Depends on Groq's uptime/rate limits instead of your own machine.
  - Sending an ID card image to a third-party API has real privacy/
    compliance implications (this is government ID data) - check
    Groq's data retention terms before using this on real user data,
    not just test cards.
"""

import base64
import json
import os
import requests
import cv2

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_VISION_MODEL = "qwen/qwen3.6-27b"  # Groq's current multimodal model;
                                         # their earlier llama-4-scout/maverick
                                         # vision models were deprecated.


# ============================================================
# LIGHT PREPROCESSING (optional - vision LLMs are far less
# sensitive to resolution/contrast than a local OCR detector, but a
# mild upscale still helps on tiny printed digits like the national
# ID number)
# ============================================================

def preprocess_image(image_path, output_path, scale=2):

    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError(f"Cannot open image: {image_path}")

    h, w = img.shape[:2]
    img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    cv2.imwrite(output_path, result)
    return output_path


def encode_image_b64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ============================================================
# VISION EXTRACTION
# ============================================================

EXTRACTION_PROMPT = """You are extracting structured data from a photo of an Algerian national ID card (بطاقة التعريف الوطنية).

Read the card directly - both the Arabic and Latin/numeral text - and extract these fields:
- issuing_authority: the municipality/authority that issued the card (سلطة الإصدار)
- issue_date: printed as YYYY.MM.DD, normalize to YYYY-MM-DD (تاريخ الإصدار)
- expiry_date: printed as YYYY.MM.DD, normalize to YYYY-MM-DD (تاريخ الإنتهاء)
- national_id_number: an ~18-digit number (رقم التعريف الوطني) - distinct from document_number
- document_number: a shorter standalone number printed near the top of the card
- surname: (اللقب)
- given_names: (الإسم)
- birth_date: normalize to YYYY-MM-DD (تاريخ الميلاد)
- gender: ذكر (male) or أنثى (female) (الجنس)
- birth_place: (مكان الميلاد)
- blood_type: e.g. O+, A-, AB+ (Rh)

Rules:
- Use null for any field you cannot actually read on the card. Never invent or guess a value.
- Read the national_id_number and document_number carefully - they are visually similar
  (long strings of digits) but different lengths and different rows on the card. Do not
  confuse them or merge them.
- Output ONLY a single valid JSON object with exactly these fields, nothing else - no
  markdown, no explanation, no code fences.
"""


def extract_with_vision(image_path):

    b64 = encode_image_b64(image_path)

    # api_key = os.environ.get("GROQ_API_KEY")
    api_key = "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"


    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not set as an environment variable.")

    payload = {
        "model": GROQ_VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": EXTRACTION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
                    }
                ]
            }
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"}
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    response = requests.post(GROQ_API_URL, json=payload, headers=headers, timeout=(10, 60))
    response.raise_for_status()

    result = response.json()
    raw = result["choices"][0]["message"]["content"]

    return parse_model_json(raw)


def parse_model_json(raw_text):

    text = raw_text.strip()

    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as e:
            print("\n⚠ Could not parse model JSON even after cleanup.")
            print("---- RAW MODEL OUTPUT ----")
            print(raw_text)
            print("---------------------------")
            raise e

    raise ValueError(f"Model did not return valid JSON. Raw output:\n{raw_text}")


# ============================================================
# NORMALIZATION + VALIDATION (unchanged from the OCR pipeline)
# ============================================================

GENDER_CORRECTIONS = {
    "نكر": "ذكر",
    "دكر": "ذكر",
    "زكر": "ذكر",
    "انتى": "أنثى",
    "أنتي": "أنثى",
}


def normalize_fields(data):
    if data.get("gender"):
        cleaned = data["gender"].strip()
        data["gender"] = GENDER_CORRECTIONS.get(cleaned, cleaned)
    return data


def validate_data(data):
    errors = []
    required_fields = [
        "document_number",
        "national_id_number",
        "surname",
        "given_names",
        "birth_date"
    ]
    for field in required_fields:
        if not data.get(field):
            errors.append(f"Missing field: {field}")
    return errors
