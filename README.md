# Face Detection Mini Project

Detect faces in an image with YuNet, a pretrained face detector from OpenCV Zoo. The program also reports the image dimensions and total pixel count, and saves an annotated copy to `output`.

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download the YuNet ONNX model from the official OpenCV model source:
[Download face_detection_yunet_2023mar.onnx](https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)

Save the downloaded file into this project's `models` folder as:

```text
models\face_detection_yunet_2023mar.onnx
```

## Run

```powershell
python src\main.py data\photo2.jpg
```

The output image is saved as `output\photo2_faces.jpg`. The default confidence threshold is 75%. To make the detector more selective, raise it (this can miss real faces); to include weaker detections, lower it:

```powershell
python src\main.py data\photo2.jpg --confidence 0.85
```

YuNet is generally a stronger choice than the old Haar cascade for face detection, but no detector is guaranteed to count every person correctly. Review the marked image, especially in crowded or blurry photos.

