"""Record webcam frames for the gesture dataset.

Usage (run from the emoji-cam folder):
    python src/collect_data.py --split train
    python src/collect_data.py --split test

Keys: f = flex, h = heart, n = none, q = quit
"""


import argparse
import time
from pathlib import Path
import cv2

COOLDOWN = 0.25

DATA_DIR = Path("data_gestures")
KEYS = {ord("f"): "flex", ord("h"): "heart", ord("n"): "none"}

def count_images(folder):
    return len(list(folder.glob("*.jpg")))

def draw_overlay(display,split, counts, message):
    cv2.putText(display, f"split: {split} (q = quit)", (10,25), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,(255,255,255),2)
    y = 55

    for key, name in KEYS.items():
        text = f"[{chr(key)}] {name}: {counts[name]}"
        cv2.putText(display, text, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y += 28
    if message:
        cv2.putText(display, message, (10, display.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    args = parser.parse_args()

    split_dir = DATA_DIR / args.split
    for name in KEYS.values():
        (split_dir / name).mkdir(parents=True, exist_ok=True)
    counts = {name: count_images(split_dir / name) for name in KEYS.values()}

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Could not open the webcam. Try --camera 1, or close other apps using it.")
        return

    last_save = 0.0
    message = ""

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost the webcam feed.")
            break

        # Mirror the frame so it feels like a mirror. camera.py must do the same.
        frame = cv2.flip(frame, 1)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in KEYS and time.time() - last_save > COOLDOWN:
            label = KEYS[key]
            path = split_dir / label / f"{int(time.time() * 1000)}.jpg"
            cv2.imwrite(str(path), frame)   # save the clean frame, no text on it
            counts[label] += 1
            last_save = time.time()
            message = f"saved {label}"

        display = frame.copy()
        draw_overlay(display, args.split, counts, message)
        cv2.imshow("Collect gestures", display)

    cap.release()
    cv2.destroyAllWindows()
    print("Final counts:", counts)

if __name__ == "__main__":
    main()