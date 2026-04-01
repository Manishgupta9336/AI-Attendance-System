import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import pickle
import os

# Load trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("model/face_model.yml")

# Load labels
with open("model/labels.pkl", "rb") as f:
    labels = pickle.load(f)

# Reverse labels (id → name)

print("Labels:", labels)  # DEBUG

# Load cascade
base_dir = os.path.dirname(__file__)
cascade_path = os.path.join(base_dir, "backend", "haarcascade_frontalface_default.xml")

face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    print("Error loading cascade file")
    exit()

# Attendance function
def markAttendance(name):
    try:
        df = pd.read_csv("attendance.csv")
    except:
        df = pd.DataFrame(columns=["Name", "Time", "Date"])

    if name not in df["Name"].values:
        now = datetime.now()
        new_entry = {
            "Name": name,
            "Time": now.strftime("%H:%M:%S"),
            "Date": now.strftime("%Y-%m-%d")
        }

        df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
        df.to_csv("attendance.csv", index=False)

        print(f"{name} marked present")


# Start camera
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # 🔥 IMPORTANT FIX: resize face
        roi_gray = cv2.resize(gray[y:y+h, x:x+w], (200, 200))

        id_, confidence = recognizer.predict(roi_gray)

        print("ID:", id_, "Confidence:", confidence)  # DEBUG

        # 🔥 FIXED LOGIC
        id_, confidence = recognizer.predict(roi_gray)

        print("ID:", id_, "Confidence:", confidence)

        if confidence < 80:
            if id_ in labels:
                name = labels[id_]
                markAttendance(name)
            else:
                name = "UNKNOWN"
        else:
            name = "UNKNOWN"

        # Draw box
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, name, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()