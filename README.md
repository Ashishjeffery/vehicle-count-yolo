# Vehicle Counting System using YOLO and Streamlit

This project detects, tracks, and counts vehicles in uploaded traffic videos using a pre-trained YOLOv8 model.

## Features
- Upload video through Streamlit UI
- Real-time vehicle detection and counting
- Uses YOLOv8 (pre-trained on COCO dataset)
- Counts vehicles using tracking logic

## Tech Stack
- Python
- YOLOv8 (Ultralytics)
- OpenCV
- Streamlit

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
