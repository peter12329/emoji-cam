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
