from PIL import Image
import numpy as np
import face_recognition
import os
import pickle

DATASET_DIR = "dataset"
ENCODINGS_PATH = "encodings/faces.pkl"
os.makedirs("encodings", exist_ok=True)

known_encodings = []
known_names = []

for person_name in os.listdir(DATASET_DIR):
    person_path = os.path.join(DATASET_DIR, person_name)
    if not os.path.isdir(person_path):
        continue

    print(f"[INFO] Processing {person_name}...")

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        try:
            pil_image = Image.open(img_path).convert('RGB')
            image = np.array(pil_image.copy(), dtype=np.uint8)  # <--- copy ensures 8-bit contiguous array
        except Exception as e:
            print(f"[WARNING] Could not open {img_path}: {e}")
            continue

        try:
            encodings = face_recognition.face_encodings(image)
            if len(encodings) == 0:
                print(f"[WARNING] No face found in {img_path}")
                continue
        except Exception as e:
            print(f"[WARNING] Face recognition failed for {img_path}: {e}")
            continue

        known_encodings.append(encodings[0])
        known_names.append(person_name)

print("[INFO] Encoding completed")

with open(ENCODINGS_PATH, "wb") as f:
    pickle.dump((known_encodings, known_names), f)

print(f"[INFO] Encodings saved to {ENCODINGS_PATH}")
