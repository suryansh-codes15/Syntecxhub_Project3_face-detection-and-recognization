import os
import cv2
import numpy as np
import pickle

dataset_dir = "dataset"
model_path = "lbph_model.yml"
labels_path = "labels.pkl"

# Create lists for faces and labels
faces = []
labels = []
label_ids = {}
current_id = 0

# Use Haar cascade to detect faces to crop
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

for person in os.listdir(dataset_dir):
    person_dir = os.path.join(dataset_dir, person)
    if not os.path.isdir(person_dir):
        continue
    if person not in label_ids:
        label_ids[person] = current_id
        current_id += 1
    label_id = label_ids[person]

    for img_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces_rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
        for (x,y,w,h) in faces_rects:
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (200,200))
            faces.append(roi)
            labels.append(label_id)

if len(faces) == 0:
    print("No faces found in dataset. Run capture_faces.py first.")
    exit(1)

# Train LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))
recognizer.save(model_path)

with open(labels_path, "wb") as f:
    pickle.dump(label_ids, f)

print("Training complete. Model saved to", model_path)
