import io, json
from typing import List
from PIL import Image
from scoring import SentenceEmotion

def save_image_and_json(gradient_img: Image.Image, timeline: List[SentenceEmotion]):
    # Image
    img_buf = io.BytesIO()
    gradient_img.save(img_buf, format='PNG')
    img_bytes = img_buf.getvalue()
    # JSON
    timeline_json = [{
        "sentence": se.sentence,
        "scores": se.scores,
        "top_label": se.top_label,
        "top_conf": se.top_conf,
    } for se in timeline]
    json_bytes = json.dumps({"timeline": timeline_json}, indent=2).encode("utf-8")
    return img_bytes, json_bytes
