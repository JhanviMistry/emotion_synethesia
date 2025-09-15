from typing import List, Tuple
import numpy as np
from PIL import Image, ImageDraw
from config import EMOTION_COLORS
from scoring import SentenceEmotion

def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    return tuple(int(hex_color[i:i+2], 16) for i in (1, 3, 5))

def blend_colors_hex(colors: List[str], weights: List[float]) -> str:
    w = np.array(weights) / max(sum(weights), 1e-6)
    rgbs = np.array([hex_to_rgb(c) for c in colors])
    mixed = (rgbs * w[:, None]).sum(axis=0).clip(0, 255).astype(int)
    return f'#{mixed[0]:02x}{mixed[1]:02x}{mixed[2]:02x}'

def render_gradient(sentences: List[SentenceEmotion], height=120, width_per_step=40) -> Image.Image:
    if not sentences:
        return Image.new('RGB', (600, height), color=(240, 240, 240))
    width = max(600, width_per_step * len(sentences))
    img = Image.new('RGB', (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    blended_hexes = [blend_colors_hex(
        [EMOTION_COLORS[e] for e in EMOTION_COLORS],
        [se.scores[e] for e in EMOTION_COLORS]
    ) for se in sentences]

    step = max(1, width // len(blended_hexes))
    last_rgb = None
    for i, hx in enumerate(blended_hexes):
        rgb = hex_to_rgb(hx)
        for x in range(i * step, (i + 1) * step):
            if last_rgb is None:
                draw.line([(x, 0), (x, height)], fill=rgb)
            else:
                t = (x - i * step) / max(1, step - 1)
                interp = tuple(int((1 - t) * last_rgb[c] + t * rgb[c]) for c in range(3))
                draw.line([(x, 0), (x, height)], fill=interp)
        last_rgb = rgb
    return img

def make_palette(sentences: List[SentenceEmotion], top_n=5) -> List[Tuple[str, float]]:
    agg = {e: 0.0 for e in EMOTION_COLORS}
    for se in sentences:
        for e, p in se.scores.items():
            agg[e] += p
    total = sum(agg.values())
    agg = {e: v / total for e, v in agg.items()} if total else agg
    ranked = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)
    return [(e, w) for e, w in ranked if w > 1e-3][:top_n]
