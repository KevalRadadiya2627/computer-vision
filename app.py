from pathlib import Path
from uuid import uuid4

import cv2
from flask import Flask, render_template, request, url_for, send_from_directory
from werkzeug.utils import secure_filename
from src.face_detection import detect_faces, MODEL_PATH

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "output" / "uploads"
RESULT_DIR = BASE_DIR / "output" / "web"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

@app.after_request
def disable_page_caching(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


def detect_and_save(image_path: Path, result_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Could not read image")

    height, width = image.shape[:2]
    faces = detect_faces(image)
    for (x, y, box_width, box_height), _confidence in faces:
        cv2.rectangle(image, (x, y), (x + box_width, y + box_height), (38, 190, 120), 4)

    result_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(result_path), image):
        raise ValueError("Could not save result image")
    return len(faces), width, height


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    if request.method == "POST":
        photo = request.files.get("photo")
        if not photo or not photo.filename:
            error = "Choose an image"
        elif Path(photo.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
            error = "Unsupported image"
        elif not MODEL_PATH.is_file():
            error = "Model file missing"
        else:
            image_id = uuid4().hex
            safe_name = secure_filename(photo.filename) or "photo.jpg"
            input_path = UPLOAD_DIR / f"{image_id}_{safe_name}"
            result_path = RESULT_DIR / f"{image_id}.jpg"
            photo.save(input_path)
            try:
                count, width, height = detect_and_save(input_path, result_path)
                result = {
                    "count": count,
                    "dimensions": f"{width:,} × {height:,}",
                    "pixels": f"{width * height:,}",
                    "image_url": url_for("result_image", name=result_path.name),
                }
            except (ValueError, cv2.error, FileNotFoundError):
                error = "Could not process image"
    return render_template("index.html", result=result, error=error)


@app.route("/result/<name>")
def result_image(name):
    return send_from_directory(RESULT_DIR, name)


if __name__ == "__main__":
    if not MODEL_PATH.is_file():
        raise SystemExit(f"Missing model file: {MODEL_PATH}")
    app.run(host="127.0.0.1", port=5000, debug=False)

