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

