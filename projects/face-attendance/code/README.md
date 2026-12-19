# Face Recognition Attendance System (CE461)

| File | Purpose |
|---|---|
| `preprocess_pil.py` | Converts every image in `dataset/` to 8-bit RGB JPEG (Pillow) |
| `preprocess_opencv.py` | Same normalisation using OpenCV |
| `encode_faces.py` | Computes a face encoding per image and saves `encodings/faces.pkl` |
| `main.py` | Live webcam recognition; logs each person once per day to `attendance.csv` |

## Setup

```
dataset/
  alice/  alice1.jpg  alice2.jpg
  bob/    bob1.jpg    bob2.jpg
```

```bash
pip install face_recognition opencv-python pillow numpy
python preprocess_pil.py
python encode_faces.py
python main.py            # press q to quit; --tolerance 0.5 for stricter matching
```

Face photos and encodings are intentionally not committed (see `.gitignore`).

Team: Mohammad Alnaimat, Ahmad AbuMailish, Anas Abdullah.
