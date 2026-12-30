
# ============================================================
# نظام مراقبة حركة المرور باستخدام خوارزمية YOLO
# FAST EXECUTION - CONF 0.25
# Assignment 06
# ============================================================

from ultralytics import YOLO
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import os
from datetime import datetime


# ============================================================
# الخطوة 1: مسارات المشروع وحفظ النتائج
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "03_الكود",
    "yolo11n.pt"
)

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "04_الفيديوهات_المرجعية",
    "traffic.mp4"
)

# إنشاء مجلد مستقل لكل تشغيل تجريبي
RUN_NAME = "Run_Conf_025_" + datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "Output",
    RUN_NAME
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

VIDEO_OUTPUT_PATH = os.path.join(
    OUTPUT_DIR, "traffic_output_fast.mp4"
)

DETECTION_LOG_PATH = os.path.join(
    OUTPUT_DIR, "detection_log_fast.csv"
)

STATISTICS_PATH = os.path.join(
    OUTPUT_DIR, "traffic_statistics_fast.csv"
)

GRAPH_PATH = os.path.join(
    OUTPUT_DIR, "traffic_statistics_fast.png"
)


# ============================================================
# الخطوة 2: التحقق من وجود الملفات
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

if not os.path.exists(VIDEO_PATH):
    raise FileNotFoundError(f"Video file not found: {VIDEO_PATH}")


# ============================================================
# الخطوة 3: تحميل نموذج YOLO
# ============================================================

model = YOLO(MODEL_PATH)


# ============================================================
# الخطوة 4: فتح الفيديو وتجهيز حفظ الفيديو الناتج
# ============================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Error: Cannot open video!")

fps = cap.get(cv2.CAP_PROP_FPS)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 20.0

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video_writer = cv2.VideoWriter(
    VIDEO_OUTPUT_PATH,
    fourcc,
    fps,
    (frame_width, frame_height)
)

if not video_writer.isOpened():
    cap.release()
    raise RuntimeError("Error: Cannot create output video!")


# ============================================================
# الخطوة 5: تهيئة المتغيرات الأساسية
# ============================================================

line_y = 300

vehicle_count = 0

previous_positions = {}

counted_ids = set()

vehicle_density = 0

road_status = ""

frame_number = 0

frame_numbers = []

density_history = []

count_history = []

road_status_history = []

detection_records = []


# ============================================================
# الخطوة 6: معالجة إطارات الفيديو
# ============================================================

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    # --------------------------------------------------------
    # 6.1 اكتشاف المركبات وتتبعها
    # --------------------------------------------------------

    results = model.track(
        frame,
        persist=True,
        classes=[2, 3, 5, 7],
        conf=0.25
    )

    annotated_frame = results[0].plot()

    boxes = results[0].boxes

    # --------------------------------------------------------
    # 6.2 حساب كثافة المركبات وتسجيل الاكتشافات
    # --------------------------------------------------------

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

        # تسجيل بيانات كل اكتشاف
        for box, track_id, class_id, confidence in zip(
            coordinates, ids, class_ids, confidences
        ):

            x1, y1, x2, y2 = box

            class_name = model.names[int(class_id)]

            detection_records.append({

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

        # ----------------------------------------------------
        # 6.3 تتبع مواقع المركبات
        # ----------------------------------------------------

        if boxes.id is not None:

            for id, box in zip(ids, coordinates):

                x1, y1, x2, y2 = box

                center_y = int((y1 + y2) / 2)

                # --------------------------------------------
                # 6.4 اكتشاف عبور خط العد
                # --------------------------------------------

                if id in previous_positions:

                    previous_y = previous_positions[id]

                    crossed_line = (
                        (previous_y < line_y and center_y >= line_y)
                        or
                        (previous_y > line_y and center_y <= line_y)
                    )

                    if crossed_line and id not in counted_ids:

                        vehicle_count += 1

                        counted_ids.add(id)

                previous_positions[id] = center_y

    # ========================================================
    # الخطوة 7: تحليل كثافة حركة المرور
    # ========================================================

    if vehicle_density <= 5:

        road_status = "Free Road"

    elif vehicle_density <= 15:

        road_status = "Moderate Traffic"

    else:

        road_status = "Congested Road"

    # ========================================================
    # الخطوة 8: رسم خط العد
    # ========================================================

    cv2.line(
        annotated_frame,
        (0, line_y),
        (annotated_frame.shape[1], line_y),
        (0, 0, 255),
        2
    )

    # ========================================================
    # الخطوة 9: عرض إحصائيات المرور
    # ========================================================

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

    # ========================================================
    # الخطوة 10: تسجيل إحصائيات كل إطار
    # ========================================================

    frame_numbers.append(frame_number)

    density_history.append(vehicle_density)

    count_history.append(vehicle_count)

    road_status_history.append(road_status)

    # ========================================================
    # الخطوة 11: حفظ الفيديو الناتج وعرضه
    # ========================================================

    video_writer.write(annotated_frame)

    cv2.imshow("Traffic Monitoring System - CONF 0.25", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):

        print("Processing stopped by user.")

        break


# ============================================================
# الخطوة 12: تحرير موارد الفيديو
# ============================================================

cap.release()

video_writer.release()

cv2.destroyAllWindows()


# ============================================================
# الخطوة 13: حفظ Detection Log
# ============================================================

detection_columns = [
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

detection_data = pd.DataFrame(
    detection_records,
    columns=detection_columns
)

detection_data.to_csv(
    DETECTION_LOG_PATH,
    index=False
)

print(detection_data)


# ============================================================
# الخطوة 14: إنشاء وحفظ جدول الإحصائيات
# ============================================================

data = pd.DataFrame({

    "Frame": frame_numbers,

    "Vehicle Density": density_history,

    "Vehicle Count": count_history,

    "Road Status": road_status_history

})

print(data)

data.to_csv(STATISTICS_PATH, index=False)


# ============================================================
# الخطوة 15: إنشاء الرسوم البيانية وحفظها
# ============================================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    frame_numbers,
    density_history,
    color="blue"
)

plt.title("Traffic Density")

plt.xlabel("Frame Number")

plt.ylabel("Number of Vehicles")

plt.grid()

plt.subplot(1, 2, 2)

plt.plot(
    frame_numbers,
    count_history,
    color="green"
)

plt.title("Vehicle Counting")

plt.xlabel("Frame Number")

plt.ylabel("Total Vehicles")

plt.grid()

plt.tight_layout()

plt.savefig(GRAPH_PATH)

plt.show()


# ============================================================
# الخطوة 16: عرض النتائج النهائية
# ============================================================

print("Traffic Monitoring Completed!")

print("Total Vehicles:", vehicle_count)

print("Processed Frames:", frame_number)

print("Detection Records:", len(detection_records))

print("Records without Track_ID:",
      detection_data["Track_ID"].isna().sum())

print("Video saved:", VIDEO_OUTPUT_PATH)

print("Detection Log saved:", DETECTION_LOG_PATH)

print("Statistics saved:", STATISTICS_PATH)

print("Graph saved:", GRAPH_PATH)

print("Results saved in:", OUTPUT_DIR)


# ============================================================
# نهاية برنامج التشغيل السريع
# ============================================================
