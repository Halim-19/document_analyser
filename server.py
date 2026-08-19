"""
Flask server for the vision-LLM ID card extraction pipeline.

Run:
    pip install -r requirements.txt
    export GROQ_API_KEY=your_key_here
    python server.py

No local OCR runtime required - just Flask, Pillow/OpenCV for the
light preprocessing step, and an HTTPS call to Groq per request.

Endpoints:
    GET  /health           -> {"status": "ok"}
    POST /api/scan-id      -> multipart/form-data, field name "image"
                               returns extracted fields (same response
                               shape as the PaddleOCR version, minus
                               debug_overlay which doesn't apply here)
"""

import os
import tempfile
import traceback

from flask import Flask, request, jsonify
from flask_cors import CORS

import vision_analyzer as analyzer

app = Flask(__name__)
CORS(app)

MAX_UPLOAD_MB = 12
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/scan-id", methods=["POST"])
def scan_id():
    if "image" not in request.files:
        return jsonify({"error": "No 'image' file in request (expected form field 'image')"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    with tempfile.TemporaryDirectory() as tmp:
        raw_path = os.path.join(tmp, "upload.jpg")
        file.save(raw_path)

        try:
            preprocessed_path = analyzer.preprocess_image(
                raw_path, os.path.join(tmp, "preprocessed.jpg")
            )

            extracted = analyzer.extract_with_vision(preprocessed_path)
            extracted = analyzer.normalize_fields(extracted)
            errors = analyzer.validate_data(extracted)

            return jsonify({
                "data": extracted,
                "validation_errors": errors,
                "grouped_rows": [],       # not applicable - no OCR row grouping in this pipeline
                "debug_overlay": None,    # not applicable - no per-token bounding boxes here
            })

        except EnvironmentError as e:
            return jsonify({"error": str(e)}), 500

        except Exception as e:
            app.logger.error("scan-id failed:\n%s", traceback.format_exc())
            return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting on http://localhost:{port}  (CORS enabled for all origins)")
    app.run(host="0.0.0.0", port=port, debug=False)