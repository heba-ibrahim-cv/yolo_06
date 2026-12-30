
# ============================================================
# YOLO Traffic Monitoring System
# Slow Frame-by-Frame Execution
# Assignment 06
# ============================================================

from ultralytics import YOLO
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import os

# ============================================================
# 1. Project Paths
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Unified Model Path
MODEL_PATH = os.path.join(
    BASE_DIR, "03_الكود", "yolo11n.pt"
)

VIDEO_PATH = os.path.join(
    BASE_DIR, "04_الفيديوهات_المرجعية", "traffic.mp4"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "Output", "Run_02_Slow"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR, "traffic_slow_output.mp4"
)

OUTPUT_LOG = os.path.join(
    OUTPUT_DIR, "traffic_detection_log_slow.csv"
)

# ============================================================
# 2. Check Files
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not os.path.exists(VIDEO_PATH):
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

# ============================================================
# 3. Load YOLO Model
# ============================================================

model = YOLO(MODEL_PATH)

# ============================================================
# 4. Open Original Video
# ============================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Cannot open video!")
    raise SystemExit

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 25

print("Video opened successfully")
print("FPS:", fps)
print("Total Frames:", total_frames)

# ============================================================
# 5. Initialize Output Video Writer
# ============================================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video_writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

if not video_writer.isOpened():
    cap.release()
    raise SystemExit("ERROR: Cannot create output video!")

# ============================================================
# 6. Initialize Variables
# ============================================================

line_y = 300

vehicle_count = 0
previous_positions = {}
counted_ids = set()

frame_number = 0

frame_numbers = []
density_history = []
count_history = []
road_status_history = []

detection_log = []

# ============================================================
# 7. Process Video Frame by Frame
# ============================================================

try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        results = model.track(
            frame,
            persist=True,
            classes=[2, 3, 5, 7]
        )

        annotated_frame = results[0].plot()
        boxes = results[0].boxes

        vehicle_density = 0

        if boxes is not None and len(boxes) > 0:

            vehicle_density = len(boxes)

            coordinates = boxes.xyxy.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy().astype(int)
            confidences = boxes.conf.cpu().numpy()

            if boxes.id is not None:
                ids = boxes.id.cpu().numpy().astype(int)
            else:
                ids = [None] * len(boxes)

            for track_id, box, class_id, confidence in zip(
                ids, coordinates, class_ids, confidences
            ):

                x1, y1, x2, y2 = box

                class_name = model.names[int(class_id)]

                # Save Detection Log

                detection_log.append({
                    "Frame": frame_number,
                    "Timestamp": (frame_number - 1) / fps,
                    "Track_ID": track_id,
                    "Class_ID": int(class_id),
                    "Class_Name": class_name,
                    "Confidence": float(confidence),
                    "X1": float(x1),
                    "Y1": float(y1),
                    "X2": float(x2),
                    "Y2": float(y2)
                })

                # Vehicle Counting

                if track_id is not None:

                    center_y = int((y1 + y2) / 2)

                    if track_id in previous_positions:

                        previous_y = previous_positions[track_id]

                        crossed_line = (
                            (previous_y < line_y and center_y >= line_y)
                            or
                            (previous_y > line_y and center_y <= line_y)
                        )

                        if (
                            crossed_line
                            and track_id not in counted_ids
                        ):
                            vehicle_count += 1
                            counted_ids.add(track_id)

                    previous_positions[track_id] = center_y

        # ====================================================
        # 8. Traffic Density Analysis
        # ====================================================

        if vehicle_density <= 5:
            road_status = "Free Road"

        elif vehicle_density <= 15:
            road_status = "Moderate Traffic"

        else:
            road_status = "Congested Road"

        # ====================================================
        # 9. Draw Counting Line and Statistics
        # ====================================================

        cv2.line(
            annotated_frame,
            (0, line_y),
            (annotated_frame.shape[1], line_y),
            (0, 0, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Vehicle Count: {vehicle_count}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Density: {vehicle_density}",
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Road Status: {road_status}",
            (30, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        # ====================================================
        # 10. Save Frame Statistics and Video
        # ====================================================

        frame_numbers.append(frame_number)
        density_history.append(vehicle_density)
        count_history.append(vehicle_count)
        road_status_history.append(road_status)

        video_writer.write(annotated_frame)

        # ====================================================
        # 11. Display Frame Automatically
        # ====================================================

        cv2.imshow(
            "YOLO Traffic Monitoring - Slow Mode",
            annotated_frame
        )

        print(
            f"Frame: {frame_number} | "
            f"Density: {vehicle_density} | "
            f"Count: {vehicle_count} | "
            f"Status: {road_status}"
        )

        # Wait 100 milliseconds between frames
        # Press q to stop

        key = cv2.waitKey(100) & 0xFF

        if key == ord('q'):
            print("Processing stopped by user.")
            break

finally:

    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()

# ============================================================
# 12. Save Detection Log
# ============================================================

log_columns = [
    "Frame",
    "Timestamp",
    "Track_ID",
    "Class_ID",
    "Class_Name",
    "Confidence",
    "X1",
    "Y1",
    "X2",
    "Y2"
]

log_df = pd.DataFrame(
    detection_log,
    columns=log_columns
)

log_df.to_csv(
    OUTPUT_LOG,
    index=False
)

# ============================================================
# 13. Save Statistics CSV
# ============================================================

data = pd.DataFrame({
    "Frame": frame_numbers,
    "Vehicle Density": density_history,
    "Vehicle Count": count_history,
    "Road Status": road_status_history
})

data.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "traffic_statistics_slow.csv"
    ),
    index=False
)

# ============================================================
# 14. Create Charts
# ============================================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(frame_numbers, density_history)
plt.title("Traffic Density")
plt.xlabel("Frame Number")
plt.ylabel("Number of Vehicles")
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(frame_numbers, count_history)
plt.title("Vehicle Counting")
plt.xlabel("Frame Number")
plt.ylabel("Total Vehicles")
plt.grid()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "traffic_statistics_slow.png"
    )
)

plt.show()

# ============================================================
# 15. Final Results
# ============================================================

print("\n========== FINAL RESULTS ==========")

print("Total Vehicles:", vehicle_count)
print("Processed Frames:", frame_number)
print("Expected Frames:", total_frames)
print("Detection Records:", len(detection_log))

print("Output Video:", OUTPUT_VIDEO)
print("Detection Log:", OUTPUT_LOG)

print("Traffic Monitoring Completed!")
