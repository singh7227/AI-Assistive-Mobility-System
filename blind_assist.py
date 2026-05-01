import cv2
import pyttsx3
import numpy as np
from ultralytics import YOLO

# ------------------- Initialize Text-to-Speech -------------------
engine = pyttsx3.init()
engine.setProperty('rate', 160)   # speed
engine.setProperty('volume', 1.0) # volume

# ------------------- Load YOLO Models -------------------
model_coco = YOLO("yolov8n.pt")     # COCO model for cars, people, traffic lights
model_zebra = YOLO("best.pt")       # Your trained model for zebra crossings

# ------------------- Open Input Video -------------------
cap = cv2.VideoCapture("trafficvideo.mp4")   # <-- Your video filename here

# ------------------- Save Output Video -------------------
fourcc = cv2.VideoWriter_fourcc(*'XVID')   # codec for .mp4
out = cv2.VideoWriter("output.avi", fourcc, 20.0,
                      (int(cap.get(3)), int(cap.get(4))))

# ------------------- Helper: Detect Light Color -------------------
def detect_light_color(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # HSV ranges
    red_lower1, red_upper1 = np.array([0, 100, 100]), np.array([10, 255, 255])
    red_lower2, red_upper2 = np.array([160, 100, 100]), np.array([179, 255, 255])
    green_lower, green_upper = np.array([40, 50, 50]), np.array([90, 255, 255])
    yellow_lower, yellow_upper = np.array([15, 100, 100]), np.array([35, 255, 255])

    # Masks
    red_mask = cv2.inRange(hsv, red_lower1, red_upper1) | cv2.inRange(hsv, red_lower2, red_upper2)
    green_mask = cv2.inRange(hsv, green_lower, green_upper)
    yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)

    # Count pixels
    red_pixels = cv2.countNonZero(red_mask)
    green_pixels = cv2.countNonZero(green_mask)
    yellow_pixels = cv2.countNonZero(yellow_mask)

    if max(red_pixels, green_pixels, yellow_pixels) < 50:
        return None
    if red_pixels > green_pixels and red_pixels > yellow_pixels:
        return "Red"
    elif green_pixels > red_pixels and green_pixels > yellow_pixels:
        return "Green"
    else:
        return "Yellow"

# ------------------- Main Loop -------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run both models
    results_coco = model_coco(frame)
    results_zebra = model_zebra(frame)

    # Annotated frame from COCO model
    annotated = results_coco[0].plot()

    # --- Process COCO detections (cars, people, lights) ---
    for box in results_coco[0].boxes:
        cls = int(box.cls[0])
        label = model_coco.names[cls]
        conf = float(box.conf[0])

        if conf > 0.6:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

            if label == "traffic light":
                roi = frame[y1:y2, x1:x2]
                if roi.size > 0:
                    color = detect_light_color(roi)
                    if color:
                        cv2.putText(annotated, f"Traffic Light: {color}", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                    (0, 0, 255) if color == "Red" else (0, 255, 0), 2)

                        if color == "Red":
                            engine.say("Stop! Red light ahead")
                        elif color == "Green":
                            engine.say("Go! Green light ahead")
                        elif color == "Yellow":
                            engine.say("Wait! Yellow light ahead")
                        engine.runAndWait()

            elif label in ["car", "bus", "truck", "motorbike", "person"]:
                cv2.putText(annotated, f"{label} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                engine.say(f"{label} ahead")
                engine.runAndWait()

    # --- Process Zebra Crossing detections ---
    for box in results_zebra[0].boxes:
        conf = float(box.conf[0])
        if conf > 0.3:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cv2.putText(annotated, f"Zebra Crossing {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            engine.say("Zebra crossing ahead, be cautious")
            engine.runAndWait()

    # Show and save
    cv2.imshow("Blind Assist - Video", annotated)
    out.write(annotated)

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ------------------- Release Resources -------------------
cap.release()
out.release()
cv2.destroyAllWindows()
