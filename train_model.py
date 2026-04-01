import os
import cv2
import numpy as np
import pickle

dataset_path = "dataset"

faces = []
labels = []
label_ids = {}
current_id = 0

for root, dirs, files in os.walk(dataset_path):
    for dir_name in dirs:
        label = dir_name
        label_ids[label] = current_id
        path = os.path.join(dataset_path, dir_name)

        for file in os.listdir(path):
            img_path = os.path.join(path, file)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, (200, 200))

            faces.append(img)
            labels.append(current_id)

        current_id += 1

# Train model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))

# Save model
os.makedirs("model", exist_ok=True)
recognizer.save("model/face_model.yml")

with open("model/labels.pkl", "wb") as f:
    pickle.dump(label_ids, f)

print("Training Complete")
print("Labels:", label_ids)