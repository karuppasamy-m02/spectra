# SPECTRA AI Model Weights

Place pretrained YOLO model weights in this directory (for example `yolov8n.pt`).

## Download Procedure

Install Ultralytics first:
```bash
pip install ultralytics
```

Then download a lightweight CPU-friendly model:
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```
Move or configure `SPECTRA_MODEL_PATH=models/yolov8n.pt` in your `.env` file (or via the dashboard Settings page).

If the model file is missing or `ultralytics` is not installed, `YOLOModelManager` reports `NOT_LOADED` / `UNAVAILABLE` and never produces fake detections.
