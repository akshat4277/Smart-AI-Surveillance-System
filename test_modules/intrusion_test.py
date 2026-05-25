import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open video
video = cv2.VideoCapture("test.mp4")

# Restricted Zone Coordinates
zone_x1 = 200
zone_y1 = 100
zone_x2 = 500
zone_y2 = 400

while True:
    ret, frame = video.read()

    if not ret:
        break

    # Run YOLO detection
    results = model(frame)

    # Draw restricted zone
    cv2.rectangle(frame,
                  (zone_x1, zone_y1),
                  (zone_x2, zone_y2),
                  (0, 0, 255),
                  2)

    # Process detections
    for box in results[0].boxes:

        class_id = int(box.cls[0])

        # Check only PERSON class
        if class_id == 0:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw person box
            cv2.rectangle(frame,
                          (x1, y1),
                          (x2, y2),
                          (0, 255, 0),
                          2)

            # Intrusion Check
            if x1 > zone_x1 and y1 > zone_y1 and x2 < zone_x2 and y2 < zone_y2:

                cv2.putText(frame,
                            "INTRUSION DETECTED!",
                            (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 0, 255),
                            3)

    cv2.imshow("Intrusion Detection", frame)

    if cv2.waitKey(25) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()