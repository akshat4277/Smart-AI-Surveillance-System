import cv2
import winsound
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Variables for drawing zone
drawing = False
x1, y1 = -1, -1
x2, y2 = -1, -1

# Mouse callback function
def draw_rectangle(event, x, y, flags, param):
    global x1, y1, x2, y2, drawing

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        x1, y1 = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            x2, y2 = x, y

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        x2, y2 = x, y

# Open video
video = cv2.VideoCapture("test.mp4")

# Create window
cv2.namedWindow("AI Intrusion Detection")

# Mouse callback
cv2.setMouseCallback("AI Intrusion Detection", draw_rectangle)

while True:

    ret, frame = video.read()

    if not ret:
        break

    # Run YOLO
    results = model(frame)

    # Draw restricted zone
    if x1 != -1 and y1 != -1:
        cv2.rectangle(frame,
                      (x1, y1),
                      (x2, y2),
                      (0, 0, 255),
                      2)

    # Process detections
    for box in results[0].boxes:

        class_id = int(box.cls[0])

        # Detect PERSON only
        if class_id == 0:

            px1, py1, px2, py2 = map(int, box.xyxy[0])

            # Draw person box
            cv2.rectangle(frame,
                          (px1, py1),
                          (px2, py2),
                          (0, 255, 0),
                          2)

            # Calculate center point
            center_x = (px1 + px2) // 2
            center_y = (py1 + py2) // 2

            # Draw center point
            cv2.circle(frame,
                       (center_x, center_y),
                       5,
                       (255, 0, 0),
                       -1)

            # Intrusion detection
            if (min(x1, x2) < center_x < max(x1, x2) and
                min(y1, y2) < center_y < max(y1, y2)):

                # Alert text
                cv2.putText(frame,
                            "INTRUSION DETECTED!",
                            (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 0, 255),
                            3)

                # Beep sound
                winsound.Beep(1000, 500)

    cv2.imshow("AI Intrusion Detection", frame)

    # ESC to exit
    if cv2.waitKey(25) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()