# -------------------------------
# Import required libraries
# -------------------------------

import streamlit as st              # For web interface
import cv2                          # For video processing
import numpy as np                  # For numerical operations
import pandas as pd                 # For handling YOLO output
import tempfile                     # To store uploaded video temporarily
from ultralytics import YOLO        # YOLO model
from tracker import Tracker         # Our custom tracker


# -------------------------------
# Function to read video frame by frame
# -------------------------------
def read_frames(video_path):
    cap = cv2.VideoCapture(video_path)   # Open the video file

    while True:
        ret, frame = cap.read()          # Read one frame
        if not ret:                      # If no frame is left
            break
        yield frame                      # Send frame one by one

    cap.release()                        # Release video resource


# -------------------------------
# Main Streamlit Application
# -------------------------------
def main():

    # Streamlit page settings
    st.set_page_config(
        page_title="Vehicle Counting using YOLO",
        layout="wide"
    )

    # Title on browser
    st.title("🚗 Vehicle Counting System using YOLO")

    # Short description
    st.write(
        "This application detects and counts vehicles from an uploaded video "
        "using a pre-trained YOLO model."
    )

    # Upload video file
    video_file = st.file_uploader(
        "Upload a video file",
        type=["mp4"]
    )

    # If user uploads a video
    if video_file is not None:

        # Save uploaded video temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
            temp_video.write(video_file.read())
            video_path = temp_video.name

        # Load pre-trained YOLOv8 model
        model = YOLO("yolov8s.pt")

        # Load COCO class names
        with open("coco.txt", "r") as f:
            class_list = f.read().splitlines()

        # Initialize tracker
        tracker = Tracker()

        # Sets to store unique vehicle IDs
        area_in = set()
        area_out = set()

        # Define polygon regions for counting
        region_out = [(207, 279), (57, 339), (447, 339), (467, 279)]
        region_in  = [(555, 302), (576, 367), (956, 367), (837, 302)]

        # Placeholder for displaying frames in Streamlit
        stframe = st.empty()

        # Button to start processing
        start = st.button("▶ Start Processing")

        if start:

            # Read video frame by frame
            for frame in read_frames(video_path):

                # Resize frame for consistency
                frame = cv2.resize(frame, (1020, 500))

                # YOLO prediction on frame
                results = model.predict(frame, verbose=False)

                # Extract bounding box data
                boxes = results[0].boxes.data
                df = pd.DataFrame(boxes).astype("float")

                detections = []

                # Loop through detections
                for _, row in df.iterrows():
                    x1, y1, x2, y2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                    class_id = int(row[5])
                    label = class_list[class_id]

                    # Count only vehicles
                    if label in ["car", "truck", "bus", "motorcycle"]:
                        detections.append([x1, y1, x2, y2])

                # Update tracker with detections
                tracked_objects = tracker.update(detections)

                # Loop through tracked vehicles
                for x1, y1, x2, y2, obj_id in tracked_objects:

                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Display vehicle ID
                    cv2.putText(
                        frame,
                        str(obj_id),
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 0, 0),
                        2
                    )

                    # Check if vehicle crosses OUT region
                    if cv2.pointPolygonTest(
                        np.array(region_out, np.int32),
                        (x2, y2),
                        False
                    ) >= 0:
                        area_out.add(obj_id)

                    # Check if vehicle crosses IN region
                    if cv2.pointPolygonTest(
                        np.array(region_in, np.int32),
                        (x2, y2),
                        False
                    ) >= 0:
                        area_in.add(obj_id)

                # Draw counting regions
                cv2.polylines(frame, [np.array(region_out)], True, (255, 0, 0), 2)
                cv2.polylines(frame, [np.array(region_in)], True, (255, 0, 0), 2)

                # Calculate counts
                out_count = len(area_out)
                in_count = len(area_in)
                total = out_count + in_count

                # Display counts on frame
                cv2.putText(frame, f"OUT: {out_count}", (20, 40),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 0), 2)

                cv2.putText(frame, f"IN: {in_count}", (880, 40),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 0), 2)

                cv2.putText(frame, f"TOTAL: {total}", (400, 470),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 0), 2)

                # Show frame in Streamlit
                stframe.image(frame, channels="BGR", use_column_width=True)


# Run the app
if __name__ == "__main__":
    main()
