import argparse
from pathlib import Path
import cv2
from face_detection import detect_faces


def main():
    parser = argparse.ArgumentParser(description="Count faces and report image pixel dimensions.")
    parser.add_argument("image", help="Path to the input image")
    args = parser.parse_args()

    image_path = Path(args.image)
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"Could not open image: {image_path}")

    height, width = image.shape[:2]
    print(f"Image size: {width} x {height} pixels")
    print(f"Total pixels: {width * height:,}")

    faces = detect_faces(image)
    for (x, y, box_width, box_height), confidence in faces:
        cv2.rectangle(image, (x, y), (x + box_width, y + box_height), (0, 200, 0), 3)
        cv2.putText(image, f"{confidence:.0%}", (x, max(24, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 120, 0), 2)

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"{image_path.stem}_faces{image_path.suffix}"
    if not cv2.imwrite(str(output_path), image):
        raise SystemExit(f"Could not save result: {output_path}")
    print(f"Detected {len(faces)} face(s). Saved marked image to {output_path}")
    print("Review the marked image to confirm the count.")


if __name__ == "__main__":
    main()
