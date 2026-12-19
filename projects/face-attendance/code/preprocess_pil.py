import os
from PIL import Image

DATASET_DIR = "dataset"

# Loop through each person folder
for person_name in os.listdir(DATASET_DIR):
    person_path = os.path.join(DATASET_DIR, person_name)
    if not os.path.isdir(person_path):
        continue

    print(f"[INFO] Processing folder: {person_name}")

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        try:
            # Open image, convert to RGB, ensure 8-bit, and save as .jpg
            with Image.open(img_path) as img:
                rgb_image = img.convert("RGB")  # Convert to RGB
                new_path = os.path.splitext(img_path)[0] + ".jpg"  # Force .jpg extension
                rgb_image.save(new_path, format="JPEG", quality=95)
                # Optional: remove old file if extension changed
                if new_path != img_path:
                    os.remove(img_path)
        except Exception as e:
            print(f"[WARNING] Failed to process {img_path}: {e}")
            continue

print("[INFO] Preprocessing completed. All images are now clean 8-bit RGB JPEGs.")
