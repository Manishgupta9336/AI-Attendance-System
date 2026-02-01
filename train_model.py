import cv2
import os
import numpy as np
import pickle

dataset_path = "dataset"
model_path = "model/face_model.yml"
label_map_path = "model/labels.pkl"

faces = []
labels = []
label_map = {}

current_label = 0

for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)

    if not os.path.isdir(person_folder):
        continue

    label_map[current_label] = person_name

    for image_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, image_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (200, 200))


        if img is None:
            continue

        faces.append(img)
        labels.append(current_label)

    current_label += 1

faces = np.array(faces)
labels = np.array(labels)

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, labels)

os.makedirs("model", exist_ok=True)
recognizer.save(model_path)

# save label map
with open(label_map_path, "wb") as f:
    pickle.dump(label_map, f)

print("✅ Model trained for multiple users")
print("Label Map:", label_map)
