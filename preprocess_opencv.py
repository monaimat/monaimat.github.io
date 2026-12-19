import os
import cv2

DATASET_DIR = "dataset"

for person_name in os.listdir(DATASET_DIR):
    person_path = os.path.join(DATASET_DIR, person_name)
    if not os.path.isdir(person_path):
        continue

    print(f"[INFO] Processing folder: {person_name}")

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        try:
            img = cv2.imread(img_path)
            if img is None:
                print(f"[WARNING] Could not read {img_path}")
                continue
            # Convert BGR → RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Save back as standard 8-bit JPEG
            cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        except Exception as e:
            print(f"[WARNING] Failed {img_path}: {e}")
            continue

print("[INFO] OpenCV preprocessing done. Images are now standard JPEGs.")
