import cv2
import pandas as pd
from datetime import datetime
import pickle
from collections import deque

# Load model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("model/face_model.yml")

# Load labels
with open("model/labels.pkl", "rb") as f:
    label_map = pickle.load(f)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

attendance_file = "attendance_record/attendance.csv"

cam = cv2.VideoCapture(0)

# Store last 5 predictions
predictions = deque(maxlen=5)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    display_name = "Unknown"

    for (x, y, w, h) in faces:

        if w < 100 or h < 100:
            continue

        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (200, 200))

        label, confidence = recognizer.predict(face_img)

        if confidence < 45:
            predictions.append(label_map.get(label, "Unknown"))
        else:
            predictions.append("Unknown")

        # Majority voting
        if predictions.count(predictions[0]) >= 3:
            display_name = predictions[0]
        else:
            display_name = "Unknown"

        # Attendance only if stable
        if display_name != "Unknown":
            df = pd.read_csv(attendance_file)
            today = datetime.now().strftime("%d-%m-%Y")

            if not ((df["Name"] == display_name) & (df["Date"] == today)).any():
                time_now = datetime.now().strftime("%H:%M:%S")
                df.loc[len(df)] = [display_name, today, time_now]
                df.to_csv(attendance_file, index=False)

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(
            frame,
            f"{display_name} ({int(confidence)})",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0,255,0),
            2
)


    cv2.imshow("AI Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cam.release()
cv2.destroyAllWindows()
