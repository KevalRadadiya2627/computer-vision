from pathlib import Path

import cv2

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"
TILE_SIZE = 1280
TILE_OVERLAP = 256
CONFIDENCE = 0.55


def _tile_starts(length):
    if length <= TILE_SIZE:
        return [0]
    step = TILE_SIZE - TILE_OVERLAP
    starts = list(range(0, length - TILE_SIZE + 1, step))
    final_start = length - TILE_SIZE
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def detect_faces(image):
    """Detect faces in overlapping full-resolution tiles; merge overlap duplicates."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"YuNet model not found: {MODEL_PATH}")

    height, width = image.shape[:2]
    candidates = []
    scores = []

    for top in _tile_starts(height):
        for left in _tile_starts(width):
            tile = image[top:min(top + TILE_SIZE, height), left:min(left + TILE_SIZE, width)]
            tile_height, tile_width = tile.shape[:2]
            detector = cv2.FaceDetectorYN.create(
                str(MODEL_PATH), "", (tile_width, tile_height), CONFIDENCE, 0.3, 10000
            )
            _, detections = detector.detect(tile)
            if detections is None:
                continue
            for face in detections:
                x, y, box_width, box_height = face[:4]
                candidates.append([
                    max(0, round(x + left)),
                    max(0, round(y + top)),
                    round(box_width),
                    round(box_height),
                ])
                scores.append(float(face[14]))

    if not candidates:
        return []

    kept = cv2.dnn.NMSBoxes(candidates, scores, CONFIDENCE, 0.35)
    if len(kept) == 0:
        return []
    indices = [int(index) for index in kept.flatten()]
    return [(candidates[i], scores[i]) for i in indices]
