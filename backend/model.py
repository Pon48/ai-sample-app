import time

class SentimentModel:
    def __init__(self, weights_path: str):
        # Simulate loading heavy model weights into memory once
        print(f"Loading model weights from {weights_path}...")
        time.sleep(1)
        self.positive_words = {"good", "great", "awesome", "love", "excellent", "fast"}
        self.negative_words = {"bad", "slow", "terrible", "hate", "broken", "error"}
        print("Model ready!")

    def predict(self, text: str) -> dict:
        # 1. Preprocess
        words = set(text.lower().split())

        # 2. Inference
        pos_hits = len(words.intersection(self.positive_words))
        neg_hits = len(words.intersection(self.negative_words))

        if pos_hits > neg_hits:
            label, confidence = "POSITIVE", 0.92
        elif neg_hits > pos_hits:
            label, confidence = "NEGATIVE", 0.89
        else:
            label, confidence = "NEUTRAL", 0.75

        # 3. Postprocess
        return {
            "label": label,
            "confidence": confidence,
            "word_count": len(text.split())
        }
