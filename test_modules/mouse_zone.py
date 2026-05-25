import cv2

# Variables
drawing = False
x1, y1 = -1, -1
x2, y2 = -1, -1

# Mouse callback function
def draw_rectangle(event, x, y, flags, param):
    global x1, y1, x2, y2, drawing

    # Mouse button pressed
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        x1, y1 = x, y

    # Mouse movement
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            x2, y2 = x, y

    # Mouse button released
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        x2, y2 = x, y

# Open video
video = cv2.VideoCapture("test.mp4")

# Create window
cv2.namedWindow("Select Zone")

# Attach mouse callback
cv2.setMouseCallback("Select Zone", draw_rectangle)

while True:
    ret, frame = video.read()

    if not ret:
        break

    # Draw rectangle
    if x1 != -1 and y1 != -1:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

    cv2.imshow("Select Zone", frame)

    # ESC to exit
    if cv2.waitKey(25) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()