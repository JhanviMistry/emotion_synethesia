import re

# Emotion → HEX color mapping
EMOTION_COLORS = {
    "joy": "#FFD166",
    "surprise": "#06D6A0",
    "love": "#EF476F",
    "anger": "#8E2A2A",
    "sadness": "#26547C",
    "fear": "#7C4DFF",
    "disgust": "#40916C",
    "neutral": "#B0B0B0",
}

# Consistent order for output tables/palettes
EMOTION_ORDER = ["joy", "love", "surprise", "neutral",
                 "sadness", "fear", "anger", "disgust"]

# Regex to split sentences
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
