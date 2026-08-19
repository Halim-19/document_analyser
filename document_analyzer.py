import cv2
import json
import requests
import numpy as np
from paddleocr import PaddleOCR
import os

# ============================================================
# CONFIG
# ============================================================

IMAGE_PATH = "id_card.jpg"
PREPROCESSED_PATH = "id_card_preprocessed.jpg"

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-20b"


# ============================================================
# IMAGE PREPROCESSING
# ============================================================
# The #1 cause of MISSING fields (not misread — completely absent
# from OCR output) is low source resolution. A 569x351 photo has
# very thin/small numeric text that PaddleOCR's detector skips
# entirely. Upscaling + sharpening + contrast boost gives the
# detector actual pixels to work with.

def preprocess_image(image_path, output_path=PREPROCESSED_PATH, scale=3):

    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError(f"Cannot open image: {image_path}")

    h, w = img.shape[:2]

    # Upscale - catches small/thin numeric text the detector would
    # otherwise skip on a low-res source image
    img = cv2.resize(
        img,
        (w * scale, h * scale),
        interpolation=cv2.INTER_CUBIC
    )

    # Denoise (phone photos of glossy ID cards are noisy)
    img = cv2.fastNlMeansDenoisingColored(img, None, 6, 6, 7, 21)

    # Grayscale + CLAHE contrast boost - helps faint printed dates/numbers
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Unsharp mask
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    sharp = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)

    result = cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)

    cv2.imwrite(output_path, result)

    print(f"Preprocessed image saved -> {output_path} ({w*scale}x{h*scale})")

    return output_path


# ============================================================
# OCR
# ============================================================

print("Loading PaddleOCR...")

ocr = PaddleOCR(
    lang="ar",
    ocr_version="PP-OCRv5",
    # Lower detection thresholds + larger box expansion = higher
    # recall on small/faint text. If your installed paddleocr
    # version rejects these kwargs (API changed between versions),
    # just delete these three lines - preprocessing alone still helps.
    text_det_thresh=0.2,
    text_det_box_thresh=0.4,
    text_det_unclip_ratio=2.0,
)

print("PaddleOCR loaded.")


def run_ocr(image_path):

    print("\nRunning OCR...")

    result = ocr.predict(image_path)

    extracted = []

    for page in result:

        data = page.json

        if callable(data):
            data = data()

        if isinstance(data, str):
            data = json.loads(data)

        res = data.get("res", data)

        texts = res.get("rec_texts", [])
        scores = res.get("rec_scores", [])
        boxes = res.get("rec_polys", [])

        for i, text in enumerate(texts):

            confidence = None

            if i < len(scores):
                confidence = float(scores[i])

            box = None

            if i < len(boxes):

                box = boxes[i]

                if hasattr(box, "tolist"):
                    box = box.tolist()

            extracted.append({
                "text": str(text),
                "confidence": confidence,
                "bbox": box
            })

    return extracted


# ============================================================
# SPATIAL ROW GROUPING
# ============================================================
# Instead of dumping OCR fragments as a flat list (which loses all
# spatial context and forces the LLM to guess which value belongs
# to which label), group fragments into rows by y-position, then
# order right-to-left within each row (Arabic reading order). This
# turns messy fragments into clean "label | value" lines.

def group_into_rows(ocr_results, y_tolerance=14):

    items = []

    for item in ocr_results:

        box = item["bbox"]

        if not box:
            continue

        ys = [p[1] for p in box]
        xs = [p[0] for p in box]

        items.append({
            **item,
            "y_center": sum(ys) / len(ys),
            "x_center": sum(xs) / len(xs),
        })

    items.sort(key=lambda i: i["y_center"])

    rows = []

    for item in items:

        placed = False

        for row in rows:
            if abs(row["y_center"] - item["y_center"]) <= y_tolerance:
                row["items"].append(item)
                row["y_center"] = sum(
                    i["y_center"] for i in row["items"]
                ) / len(row["items"])
                placed = True
                break

        if not placed:
            rows.append({"y_center": item["y_center"], "items": [item]})

    rows.sort(key=lambda r: r["y_center"])

    row_texts = []

    for row in rows:
        # Right-to-left within a row, matching Arabic card layout
        row["items"].sort(key=lambda i: -i["x_center"])
        row_texts.append(" | ".join(i["text"] for i in row["items"]))

    return row_texts


def build_ocr_text(ocr_results):
    rows = group_into_rows(ocr_results)
    return "\n".join(rows)


# ============================================================
# LLM EXTRACTION (Groq)
# ============================================================

def ask_groq(ocr_results):

    ocr_text = build_ocr_text(ocr_results)

    prompt = f"""You are a JSON extraction engine for Algerian national ID cards. Output ONLY a single valid JSON object, nothing else - no markdown, no explanation.

The OCR text below is grouped into rows. Within each row, segments are
separated by " | " and ordered right-to-left, matching the card's Arabic
layout - so the RIGHTMOST segment in a row is usually the field's Arabic
label, and segments to its left are usually the field's value.

Label -> JSON field glossary (OCR sometimes misreads these labels slightly):
سلطة الإصدار -> issuing_authority
تاريخ الإصدار -> issue_date
تاريخ الإنتهاء / تاريخ الإلتها -> expiry_date
رقم التعريف الوطني / رقم التعريف الوطلي -> national_id_number (long ~18-digit number)
اللقب / القب -> surname
الإسم -> given_names
تاريخ الميلاد / تاريخ المياد -> birth_date
الجنس -> gender
مكان الميلاد / مكان المباد -> birth_place
Rh -> blood_type

The standalone number near the top of the card (before the "سلطة الإصدار"
row) is the document_number - a shorter number, different from the
national_id_number.

Rules:
- Use null for any field with no OCR support. Never invent a value.
- Normalize dates to YYYY-MM-DD where the OCR text makes the original format clear.
- OCR frequently confuses similar Arabic letters (e.g. "نكر" is almost
  certainly a misread of "ذكر" [male], "موراد" is likely "مراد"). Use the
  label glossary and card-domain context to pick the most plausible
  correct reading, but only when the OCR text is clearly a near-miss of
  a real value - do not invent data that has no OCR basis at all.

OCR TEXT (grouped by row, right-to-left):
{ocr_text}

JSON:"""

    api_key = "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"

    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not set as an environment variable.")

    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"}
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    print("\nSending OCR result to Groq...")

    response = requests.post(
        GROQ_API_URL,
        json=payload,
        headers=headers,
        timeout=(10, 60)
    )

    response.raise_for_status()

    result = response.json()

    raw = result["choices"][0]["message"]["content"]

    return parse_model_json(raw)


def parse_model_json(raw_text):
    """Robustly parse JSON out of a model response, even if it's
    wrapped in markdown fences or has stray text around it."""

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

    print("\n⚠ No JSON object found in model output.")
    print("---- RAW MODEL OUTPUT ----")
    print(raw_text)
    print("---------------------------")
    raise ValueError("Model did not return valid JSON")


# ============================================================
# FIELD NORMALIZATION
# ============================================================
# For small fixed-vocabulary fields (gender, blood type), a
# deterministic correction dictionary is far more reliable than
# hoping the LLM guesses right. Extend this as you encounter more
# recurring OCR misreads.

GENDER_CORRECTIONS = {
    "نكر": "ذكر",
    "دكر": "ذكر",
    "انتى": "أنثى",
    "أنتي": "أنثى",
}


def normalize_fields(data):

    if data.get("gender"):
        cleaned = data["gender"].strip()
        data["gender"] = GENDER_CORRECTIONS.get(cleaned, cleaned)

    return data


# ============================================================
# VALIDATION
# ============================================================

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


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Preprocess + check image
    # --------------------------------------------------------

    preprocessed_path = preprocess_image(IMAGE_PATH)

    image = cv2.imread(preprocessed_path)

    print(f"Preprocessed image: {image.shape[1]} x {image.shape[0]}")

    # --------------------------------------------------------
    # OCR (on the preprocessed image, not the raw upload)
    # --------------------------------------------------------

    ocr_results = run_ocr(preprocessed_path)

    print("\n" + "=" * 60)
    print("RAW OCR")
    print("=" * 60)

    for item in ocr_results:
        print(f"{item['text']}    confidence={item['confidence']}")

    print("\n" + "=" * 60)
    print("GROUPED ROWS (what the LLM actually sees)")
    print("=" * 60)
    print(build_ocr_text(ocr_results))

    # --------------------------------------------------------
    # LLM extraction
    # --------------------------------------------------------

    extracted_data = ask_groq(ocr_results)
    extracted_data = normalize_fields(extracted_data)

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    errors = validate_data(extracted_data)

    print("\n" + "=" * 60)
    print("EXTRACTED DATA")
    print("=" * 60)
    print(json.dumps(extracted_data, ensure_ascii=False, indent=4))

    print("\n" + "=" * 60)
    print("VALIDATION")
    print("=" * 60)

    if errors:
        print("⚠ Problems found:")
        for error in errors:
            print("-", error)
    else:
        print("✓ All required fields found")

    # --------------------------------------------------------
    # Save result
    # --------------------------------------------------------

    output = {
        "ocr": ocr_results,
        "grouped_rows": build_ocr_text(ocr_results).split("\n"),
        "data": extracted_data,
        "validation_errors": errors
    }

    with open("result.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=4)

    print("\nSaved -> result.json")


if __name__ == "__main__":
    main()