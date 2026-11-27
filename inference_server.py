"""
Standalone AI Waste Inference Microservice for EcoSort.
Deploy this lightweight server (with waste_classifier.keras) to Hugging Face Spaces,
Render, or Railway, then set ECOSORT_INFERENCE_URL on Vercel to its URL.
"""

import os
import tempfile
from pathlib import Path

from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename

from ai_engine import classify_waste_image, load_models

app = Flask(__name__)
load_models()


@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": "EcoSort AI Inference Server"})


@app.route("/classify", methods=["POST"])
def classify():
    expected_token = os.environ.get("ECOSORT_INFERENCE_TOKEN", "").strip()
    if expected_token:
        auth = request.headers.get("Authorization", "")
        if auth != f"Bearer {expected_token}":
            return jsonify({"message": "Unauthorized"}), 401

    if "image" not in request.files:
        return jsonify({"message": "Image file is required"}), 400

    file = request.files["image"]
    ext = Path(secure_filename(file.filename) or "image.jpg").suffix.lower() or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        file.save(tmp.name)
        tmp_path = Path(tmp.name)

    try:
        result = classify_waste_image(tmp_path)
        return jsonify(result)
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
