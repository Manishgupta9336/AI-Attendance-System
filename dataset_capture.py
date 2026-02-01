import cv2
import os

name = input("Enter Name: ")
path = f"dataset/{name}"
os.makedirs(path, exist_ok=True)

cam = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

count = 0

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    cv2.imshow("Capture Face", frame)

    for (x, y, w, h) in faces:
        if w < 100 or h < 100:
            continue

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        if cv2.waitKey(1) & 0xFF == ord('c'):
            cv2.imwrite(f"{path}/{count}.jpg", face)
            count += 1
            print("Image Captured:", count)

    if count >= 60:
        break

cam.release()
cv2.destroyAllWindows()
