from collections import deque, Counter
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "gesture.pt"
ASSETS_DIR = ROOT / "assets"
THRESHOLD = 0.5      # below this confidence, count the frame as "none"
EMOJI_SIZE = 120
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
NAMES = {"flex": "BICEP FLEX", "heart": "HEART", "none": "NONE"}

def load_gesture_model(path, device):
    # Rebuild the ResNet18 used in training and load the saved weights
    checkpoint = torch.load(path, map_location=device)
    classes = checkpoint["classes"]
    model = models.resnet18(weights = None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, classes

def preprocess(frame,device):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224))
    tensor = torch.from_numpy(rgb).float().div(255).permute(2,0,1)
    tensor = (tensor - MEAN) / STD
    return tensor.unsqueeze(0).to(device)

def predict(model, frame, classes, device):
    with torch.no_grad():
        probs = torch.softmax(model(preprocess(frame,device)), dim=1)[0]
    conf, idx = probs.max(dim=0)
    label = classes[idx.item()]
    if conf.item() < THRESHOLD:
        label = "none"
    return label, conf.item()

class Smoother:
    #show the most common label over the last N frames
    def __init__(self, window=7):
        self.recent = deque(maxlen=window)

    def update(self, label):
        self.recent.append(label)
        return Counter(self.recent).most_common(1)[0][0]

def load_emoji_images(classes):
    # load asset classes.png for every class that has one
    images = {}
    for name in classes:
        path = ASSETS_DIR / f"{name}.png"
        if not path.exists():
            continue
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is not None and image.ndim == 3 and image.shape[2] == 4:
            images[name] = cv2.resize(image, (EMOJI_SIZE, EMOJI_SIZE))
    return images

def overlay_png(frame, png, x, y):
    # Blend a transparent PNG onto the frame with its top-left corner at (x, y)
    h, w = png.shape[:2]
    if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
        return
    alpha = png[:, :, 3:4] / 255.0
    region = frame[y:y + h, x:x + w]
    frame[y:y + h, x:x + w] = (
        alpha * png[:, :, :3] + (1 - alpha) * region).astype(np.uint8)

def main(): 
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_gesture_model(MODEL_PATH, device)
    emoji_images = load_emoji_images(classes)
    smoother = Smoother(window=3)
    print("Classes:", classes)
    print("Emoji iamges found for:", list(emoji_images))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open the webcam.")
        return

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1) #same mirror flip as collect_data.py

        label, confidence = predict(model, frame, classes, device)
        shown = smoother.update(label)

        cv2.putText(frame, f"{NAMES.get(shown, shown)} ({confidence:.2f})", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if shown in emoji_images:
            overlay_png(frame, emoji_images[shown],
                        frame.shape[1] - EMOJI_SIZE - 10, 10)

        cv2.imshow("EmojiCam", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()