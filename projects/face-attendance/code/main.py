"""
Face Recognition Attendance System - live recognition.

Loads the encodings produced by encode_faces.py, reads frames from the
webcam, recognises enrolled faces and logs each person once per day to
attendance.csv.

Usage:
    python main.py                 # default webcam (index 0)
    python main.py --camera 1      # another camera
    python main.py --tolerance 0.5 # stricter matching

Press 'q' in the video window to quit.
"""

import argparse
import csv
import os
import pickle
from datetime import datetime

import cv2
import face_recognition
import numpy as np

ENCODINGS_PATH = "encodings/faces.pkl"
ATTENDANCE_PATH = "attendance.csv"

FRAME_SCALE = 0.25      # downscale factor for detection (speed)
PROCESS_EVERY_N = 2     # only run recognition on every Nth frame


def load_encodings(path):
    if not os.path.exists(path):
        raise SystemExit(f"[ERROR] {path} not found. Run encode_faces.py first.")
    with open(path, "rb") as f:
        known_encodings, known_names = pickle.load(f)
    if len(known_encodings) == 0:
        raise SystemExit("[ERROR] No encodings found. Check your dataset folder.")
    print(f"[INFO] Loaded {len(known_encodings)} encodings "
          f"for {len(set(known_names))} people")
    return np.array(known_encodings), known_names


def load_today_attendance(path):
    """Return the set of names already marked present today."""
    today = datetime.now().strftime("%Y-%m-%d")
    present = set()
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("Date") == today:
                    present.add(row["Name"])
    return present


def mark_attendance(name, present, path):
    """Append name to the CSV once per day."""
    if name in present:
        return False
    now = datetime.now()
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["Name", "Date", "Time"])
        writer.writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])
    present.add(name)
    print(f"[ATTENDANCE] {name} marked present at {now.strftime('%H:%M:%S')}")
    return True


def recognise(frame, known_encodings, known_names, tolerance):
    """Detect and identify faces in a BGR frame.
    Returns a list of (name, (top, right, bottom, left)) in full-frame coordinates."""
    small = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
    rgb_small = np.ascontiguousarray(small[:, :, ::-1])  # BGR -> RGB, 8-bit contiguous

    locations = face_recognition.face_locations(rgb_small, model="hog")
    encodings = face_recognition.face_encodings(rgb_small, locations)

    results = []
    scale = int(1 / FRAME_SCALE)
    for encoding, (top, right, bottom, left) in zip(encodings, locations):
        distances = face_recognition.face_distance(known_encodings, encoding)
        best = int(np.argmin(distances))
        name = known_names[best] if distances[best] <= tolerance else "Unknown"
        results.append((name, (top * scale, right * scale, bottom * scale, left * scale)))
    return results


def draw(frame, results, present):
    for name, (top, right, bottom, left) in results:
        color = (0, 0, 255) if name == "Unknown" else (0, 200, 0)  # red / green
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom - 28), (right, bottom), color, cv2.FILLED)
        cv2.putText(frame, name, (left + 6, bottom - 8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

    cv2.putText(frame, f"Present today: {len(present)}   (q to quit)", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def main():
    parser = argparse.ArgumentParser(description="Face recognition attendance")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument("--tolerance", type=float, default=0.6,
                        help="max face distance for a match (lower = stricter)")
    args = parser.parse_args()

    known_encodings, known_names = load_encodings(ENCODINGS_PATH)
    present = load_today_attendance(ATTENDANCE_PATH)
    if present:
        print(f"[INFO] Already present today: {', '.join(sorted(present))}")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] Could not open camera {args.camera}")

    print("[INFO] Starting video stream. Press 'q' to quit.")
    frame_count = 0
    results = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARNING] Failed to read frame")
                break

            if frame_count % PROCESS_EVERY_N == 0:
                results = recognise(frame, known_encodings, known_names, args.tolerance)
                for name, _ in results:
                    if name != "Unknown":
                        mark_attendance(name, present, ATTENDANCE_PATH)
            frame_count += 1

            draw(frame, results, present)
            cv2.imshow("Face Recognition Attendance", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"[INFO] Session ended. {len(present)} present today: "
          f"{', '.join(sorted(present)) or 'none'}")


if __name__ == "__main__":
    main()
