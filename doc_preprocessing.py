import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
import os


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_PATH = "id_card.jpg"

# Standardized output size
CARD_WIDTH = 1012
CARD_HEIGHT = 638

# ID-1 card aspect ratio
CARD_RATIO = 85.60 / 53.98


# ============================================================
# FIELD REGIONS
#
# Coordinates are NORMALIZED:
#
# x1, y1, x2, y2
#
# Example:
# (0.60, 0.40, 0.95, 0.50)
#
# means:
# x = 60% -> 95% of card width
# y = 40% -> 50% of card height
#
# You WILL need to tune these coordinates using your
# particular ID-card version.
# ============================================================

FIELDS = {

    "document_number": {
        "roi": (0.30, 0.14, 0.50, 0.24),
        "type": "number"
    },

    "issuing_authority": {
        "roi": (0.62, 0.19, 0.96, 0.28),
        "type": "text"
    },

    "issue_date": {
        "roi": (0.68, 0.25, 0.96, 0.32),
        "type": "date"
    },

    "expiry_date": {
        "roi": (0.68, 0.30, 0.96, 0.38),
        "type": "date"
    },

    "national_id_number": {
        "roi": (0.48, 0.35, 0.96, 0.44),
        "type": "number"
    },

    "surname": {
        "roi": (0.65, 0.42, 0.96, 0.50),
        "type": "text"
    },

    "given_names": {
        "roi": (0.65, 0.49, 0.96, 0.57),
        "type": "text"
    },

    "birth_date": {
        "roi": (0.65, 0.56, 0.96, 0.66),
        "type": "date"
    },

    "birth_place": {
        "roi": (0.65, 0.65, 0.96, 0.77),
        "type": "text"
    },

    "gender": {
        "roi": (0.40, 0.72, 0.63, 0.82),
        "type": "text"
    }
}


# ============================================================
# UTILITY
# ============================================================

def order_points(points):

    points = np.array(points, dtype=np.float32)

    s = points.sum(axis=1)

    d = np.diff(points, axis=1).flatten()

    top_left = points[np.argmin(s)]
    bottom_right = points[np.argmax(s)]

    top_right = points[np.argmin(d)]
    bottom_left = points[np.argmax(d)]

    return np.array([
        top_left,
        top_right,
        bottom_right,
        bottom_left
    ], dtype=np.float32)


# ============================================================
# IMAGE QUALITY
# ============================================================

def calculate_quality(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Blur detection
    blur = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    # Brightness
    brightness = np.mean(gray)

    # Contrast
    contrast = np.std(gray)

    return {
        "blur": float(blur),
        "brightness": float(brightness),
        "contrast": float(contrast)
    }


def print_quality(quality):

    print("\n==============================")
    print("IMAGE QUALITY")
    print("==============================")

    print(
        f"Blur       : {quality['blur']:.2f}"
    )

    print(
        f"Brightness : {quality['brightness']:.2f}"
    )

    print(
        f"Contrast   : {quality['contrast']:.2f}"
    )

    if quality["blur"] < 50:
        print("⚠ Very blurry")

    elif quality["blur"] < 120:
        print("⚠ Moderate blur")

    else:
        print("✓ Sharpness OK")

    if quality["brightness"] < 60:
        print("⚠ Too dark")

    elif quality["brightness"] > 210:
        print("⚠ Too bright")

    else:
        print("✓ Brightness OK")


# ============================================================
# CARD DETECTION
# ============================================================

def create_color_mask(image):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # Light/cyan regions of the ID card
    lower = np.array([
        30,
        5,
        100
    ])

    upper = np.array([
        120,
        190,
        255
    ])

    mask = cv2.inRange(
        hsv,
        lower,
        upper
    )

    # Fill gaps
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (15, 15)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        (5, 5)
    )

    return mask


def create_edge_mask(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        gray,
        40,
        140
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (7, 7)
    )

    edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
    )

    return edges


def detect_card(image):

    color_mask = create_color_mask(image)

    edge_mask = create_edge_mask(image)

    contours_color, _ = cv2.findContours(
        color_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours_edge, _ = cv2.findContours(
        edge_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = contours_color + contours_edge

    image_area = image.shape[0] * image.shape[1]

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        area_ratio = area / image_area

        # Ignore tiny objects
        if area_ratio < 0.15:
            continue

        # Ignore almost entire image
        if area_ratio > 0.95:
            continue

        rect = cv2.minAreaRect(contour)

        width, height = rect[1]

        if width == 0 or height == 0:
            continue

        ratio = max(width, height) / min(width, height)

        # Similarity to ID-card ratio
        ratio_score = max(
            0,
            1 -
            abs(ratio - CARD_RATIO) / CARD_RATIO
        )

        # Prefer large cards
        area_score = min(
            area_ratio / 0.65,
            1
        )

        # Rectangle approximation
        perimeter = cv2.arcLength(
            contour,
            True
        )

        approx = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True
        )

        rectangle_score = (
            1 if len(approx) == 4
            else 0.5
        )

        score = (
            ratio_score * 0.5 +
            area_score * 0.3 +
            rectangle_score * 0.2
        )

        candidates.append({
            "score": score,
            "contour": contour,
            "ratio": ratio,
            "area_ratio": area_ratio
        })

    if not candidates:

        return None, color_mask, edge_mask

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    best = candidates[0]

    rect = cv2.minAreaRect(
        best["contour"]
    )

    box = cv2.boxPoints(rect)

    box = np.float32(box)

    best["box"] = box

    return best, color_mask, edge_mask


# ============================================================
# PERSPECTIVE CORRECTION
# ============================================================

def rectify_card(image, box):

    ordered = order_points(box)

    destination = np.array([
        [0, 0],
        [CARD_WIDTH - 1, 0],
        [CARD_WIDTH - 1, CARD_HEIGHT - 1],
        [0, CARD_HEIGHT - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(
        ordered,
        destination
    )

    card = cv2.warpPerspective(
        image,
        matrix,
        (
            CARD_WIDTH,
            CARD_HEIGHT
        )
    )

    return card


# ============================================================
# FIELD ROI EXTRACTION
# ============================================================

def normalized_roi_to_pixels(
    roi,
    width,
    height
):

    x1, y1, x2, y2 = roi

    x1 = int(x1 * width)
    y1 = int(y1 * height)

    x2 = int(x2 * width)
    y2 = int(y2 * height)

    return x1, y1, x2, y2


def extract_fields(card):

    height, width = card.shape[:2]

    fields = {}

    for name, config in FIELDS.items():

        roi = config["roi"]

        x1, y1, x2, y2 = (
            normalized_roi_to_pixels(
                roi,
                width,
                height
            )
        )

        crop = card[
            y1:y2,
            x1:x2
        ]

        fields[name] = {
            "image": crop,
            "bbox": [
                x1,
                y1,
                x2,
                y2
            ],
            "type": config["type"]
        }

    return fields


# ============================================================
# FIELD PREPROCESSING
# ============================================================

def preprocess_field(
    image,
    field_type
):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Upscale OCR input
    gray = cv2.resize(
        gray,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    # Improve local contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    gray = clahe.apply(gray)

    # Slight denoising
    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    # Different processing for numbers
    if field_type in [
        "number",
        "date"
    ]:

        processed = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY +
            cv2.THRESH_OTSU
        )[1]

    else:

        processed = gray

    return processed


# ============================================================
# DRAW FIELD BOXES
# ============================================================

def draw_fields(
    card,
    fields
):

    result = card.copy()

    for name, field in fields.items():

        x1, y1, x2, y2 = field["bbox"]

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            result,
            name,
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )

    return result


# ============================================================
# SAVE FIELD IMAGES
# ============================================================

def save_fields(fields):

    os.makedirs(
        "output/fields",
        exist_ok=True
    )

    for name, field in fields.items():

        original = field["image"]

        processed = preprocess_field(
            original,
            field["type"]
        )

        cv2.imwrite(
            f"output/fields/{name}.png",
            original
        )

        cv2.imwrite(
            f"output/fields/{name}_processed.png",
            processed
        )


# ============================================================
# MAIN
# ============================================================

def main():

    os.makedirs(
        "output",
        exist_ok=True
    )

    image = cv2.imread(
        IMAGE_PATH
    )

    if image is None:

        raise FileNotFoundError(
            f"Cannot read: {IMAGE_PATH}"
        )

    print(
        f"Input resolution: "
        f"{image.shape[1]} x {image.shape[0]}"
    )

    # --------------------------------------------------------
    # QUALITY
    # --------------------------------------------------------

    quality = calculate_quality(
        image
    )

    print_quality(
        quality
    )

    # --------------------------------------------------------
    # DETECT CARD
    # --------------------------------------------------------

    detection, color_mask, edge_mask = (
        detect_card(image)
    )

    if detection is None:

        print(
            "\n❌ No ID card detected."
        )

        return

    print("\n==============================")
    print("CARD DETECTION")
    print("==============================")

    print(
        f"Score       : "
        f"{detection['score']:.3f}"
    )

    print(
        f"Ratio       : "
        f"{detection['ratio']:.3f}"
    )

    print(
        f"Expected    : "
        f"{CARD_RATIO:.3f}"
    )

    print(
        f"Area ratio  : "
        f"{detection['area_ratio']:.3f}"
    )

    # --------------------------------------------------------
    # DRAW CARD
    # --------------------------------------------------------

    detected = image.copy()

    box = detection["box"].astype(
        np.int32
    )

    cv2.polylines(
        detected,
        [box],
        True,
        (0, 255, 0),
        4
    )

    # --------------------------------------------------------
    # RECTIFY
    # --------------------------------------------------------

    card = rectify_card(
        image,
        detection["box"]
    )

    # --------------------------------------------------------
    # EXTRACT FIXED FIELDS
    # --------------------------------------------------------

    fields = extract_fields(
        card
    )

    # --------------------------------------------------------
    # DRAW FIELD REGIONS
    # --------------------------------------------------------

    fields_visualization = draw_fields(
        card,
        fields
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    cv2.imwrite(
        "output/card_detected.png",
        detected
    )

    cv2.imwrite(
        "output/card_rectified.png",
        card
    )

    cv2.imwrite(
        "output/card_fields.png",
        fields_visualization
    )

    cv2.imwrite(
        "output/color_mask.png",
        color_mask
    )

    cv2.imwrite(
        "output/edge_mask.png",
        edge_mask
    )

    save_fields(
        fields
    )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    plt.figure(
        figsize=(16, 10)
    )

    plt.subplot(2, 3, 1)

    plt.imshow(
        cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )
    )

    plt.title("Input")

    plt.axis("off")

    plt.subplot(2, 3, 2)

    plt.imshow(
        color_mask,
        cmap="gray"
    )

    plt.title("Color segmentation")

    plt.axis("off")

    plt.subplot(2, 3, 3)

    plt.imshow(
        edge_mask,
        cmap="gray"
    )

    plt.title("Edges")

    plt.axis("off")

    plt.subplot(2, 3, 4)

    plt.imshow(
        cv2.cvtColor(
            detected,
            cv2.COLOR_BGR2RGB
        )
    )

    plt.title("Detected card")

    plt.axis("off")

    plt.subplot(2, 3, 5)

    plt.imshow(
        cv2.cvtColor(
            card,
            cv2.COLOR_BGR2RGB
        )
    )

    plt.title("Rectified card")

    plt.axis("off")

    plt.subplot(2, 3, 6)

    plt.imshow(
        cv2.cvtColor(
            fields_visualization,
            cv2.COLOR_BGR2RGB
        )
    )

    plt.title("Fixed field ROIs")

    plt.axis("off")

    plt.tight_layout()

    plt.show()

    print("\n==============================")
    print("OUTPUT")
    print("==============================")

    print(
        "output/card_detected.png"
    )

    print(
        "output/card_rectified.png"
    )

    print(
        "output/card_fields.png"
    )

    print(
        "output/fields/"
    )


if __name__ == "__main__":

    main()