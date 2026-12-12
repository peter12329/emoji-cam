from collections import Counter, deque

EMOJI_MAP = {
    "angry": "😡",
    "disgust": "🤢",
    "fear": "😱",
    "happy": "😂",
    "neutral": "😐",
    "sad": "😭",
    "surprise": "😲",
}

DEFAULT_EMOJI = "❓"

def get_emoji(class_name):
        return EMOJI_MAP.get(class_name, DEFAULT_EMOJI)

class PredictionSmoother:

        def __init__(self,window=7):
            self.history = deque(maxlen=window)

        def update(self,class_name):
               self.history.append(class_name)
               return Counter(self.history).most_common(1)[0][0]

if __name__ == "__main__":
    for name in EMOJI_MAP:
          print(name, get_emoji(name))
    print("unknown", get_emoji("confused"))

    smoother = PredictionSmoother(window=5)
    stream = ["happy", "happy", "sad", "happy", "happy", "neutral", "happy"]
    for raw in stream: 
          print(f"raw {raw:8} -> smmothed {smoother.update(raw)}")