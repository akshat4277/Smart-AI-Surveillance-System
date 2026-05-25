import cv2

video = cv2.VideoCapture("test.mp4")

while True:
    ret, frame = video.read()

    if not ret:
        break

    cv2.imshow("CCTV Feed", frame)

    if cv2.waitKey(100) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()