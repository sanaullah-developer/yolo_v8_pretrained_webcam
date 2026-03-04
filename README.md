# Object Detection with YOLOv8 (Image, Video, Webcam)

This project uses a pretrained Ultralytics YOLOv8 model in a Jupyter notebook for:

- Image detection
- Video detection
- Webcam real-time detection

## Files

- `app.ipynb`
- `download.jpg`
- `yolov8n.pt`
- `yolov8l.pt`

## Requirements

```bash
pip install ultralytics opencv-python matplotlib jupyter
```

## Run Notebook

```bash
jupyter notebook app.ipynb
```

Load model:

```python
from ultralytics import YOLO
model = YOLO("yolov8l.pt")  # or YOLO("yolov8n.pt")
```

## 1) Image Detection

```python
import cv2
import matplotlib.pyplot as plt

results = model("download.jpg", save=True)
annotated = results[0].plot(line_width=1)

plt.figure(figsize=(10, 6))
plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
```

## 2) Video Detection

```python
from pathlib import Path
from IPython.display import Video, display

video_path = "input_video.mp4"  # replace with your video path

model.predict(source=video_path, save=True, conf=0.25, line_width=1)

pred_dir = sorted(Path("runs/detect").glob("predict*"), key=lambda p: p.stat().st_mtime)[-1]
video_files = [p for p in pred_dir.iterdir() if p.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]]
out_video = sorted(video_files, key=lambda p: p.stat().st_mtime)[-1]

print("Saved video:", out_video)
display(Video(str(out_video), embed=True))
```

## 3) Webcam Detection

```python
import cv2

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    results = model(frame)
    annotated = results[0].plot(line_width=1)

    cv2.imshow("YOLOv8 Webcam Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```

Press `q` to close webcam detection.

## Output Folder

Saved predictions are written to:

- `runs/detect/predict`
- or incremented folders like `runs/detect/predict2`, `predict3`, etc.
