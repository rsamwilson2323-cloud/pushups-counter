import cv2
import numpy as np
from ultralytics import YOLO

# ================= CONFIG =================
SMOOTHING = 0.7   # 0 = no smoothing, 0.6–0.8 = best
IOU_THRESH = 0.1

# ================= LOAD MODEL =================
model = YOLO("yolov8n-pose.pt")

# ================= TRACKING STORAGE =================
persons = {}
next_id = 0

# ================= COLOR =================
def get_color(i):
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 255, 255),
        (255, 0, 255), (255, 150, 0), (0, 150, 255)
    ]
    return colors[i % len(colors)]

# ================= IOU =================
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    if areaA + areaB - interArea == 0:
        return 0

    return interArea / (areaA + areaB - interArea)

# ================= SHOULDER =================
def get_shoulder_y(kp):
    return (kp[5][1] + kp[6][1]) / 2

# ================= PUSHUP LOGIC =================
def update_pushups(pid, y):
    p = persons[pid]

    if "last_y" not in p:
        p["last_y"] = y

    diff = y - p["last_y"]

    if p["state"] == "up" and diff > 10:
        p["state"] = "down"

    elif p["state"] == "down" and diff < -10:
        p["state"] = "up"
        p["count"] += 1

    p["last_y"] = y

# ================= CAMERA =================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cv2.namedWindow("Pushup Counter", cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    "Pushup Counter",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# ================= SKELETON =================
SKELETON = [
    (5, 6), (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16)
]

# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else []
        kpts_list = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else []

        for box, kpts in zip(boxes, kpts_list):

            # -------- MATCH PERSON --------
            best_id = None
            best_score = 0

            for pid, pdata in persons.items():
                score = iou(box, pdata["box"])
                if score > best_score and score > IOU_THRESH:
                    best_score = score
                    best_id = pid

            if best_id is None:
                best_id = next_id
                persons[best_id] = {
                    "box": box,
                    "state": "up",
                    "count": 0,
                    "color": get_color(next_id),
                    "kpts": kpts.copy()
                }
                next_id += 1
            else:
                # -------- SMOOTH KEYPOINTS --------
                prev = persons[best_id]["kpts"]
                kpts = SMOOTHING * prev + (1 - SMOOTHING) * kpts
                persons[best_id]["kpts"] = kpts

            persons[best_id]["box"] = box
            color = persons[best_id]["color"]
            kpts = persons[best_id]["kpts"]

            # -------- DRAW KEYPOINTS --------
            for (x, y) in kpts:
                cv2.circle(frame, (int(x), int(y)), 5, color, -1)

            # -------- DRAW SKELETON --------
            for a, b in SKELETON:
                x1, y1 = kpts[a]
                x2, y2 = kpts[b]
                cv2.line(
                    frame,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    color,
                    2
                )

            # -------- PUSHUP COUNT --------
            y_s = get_shoulder_y(kpts)
            update_pushups(best_id, y_s)

            cv2.putText(
                frame,
                f"Pushups: {persons[best_id]['count']}",
                (int(kpts[5][0]), int(kpts[5][1]) - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                2
            )

    cv2.imshow("Pushup Counter", frame)

    key = cv2.waitKey(1)
    if key == 13 or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
