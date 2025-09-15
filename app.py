import streamlit as st
import pandas as pd
from config import EMOTION_COLORS, EMOTION_ORDER
from scoring import score_text
from visuals import render_gradient, make_palette
from export_utils import save_image_and_json

st.set_page_config(page_title="Emotion→Color Synesthesia", page_icon="🎨", layout="wide")
st.title("🎨 Emotion→Color Synesthesia")

with st.sidebar:
    st.header("Settings")
    smoothing = st.slider("Timeline smoothing", 1, 9, 3, step=2)
    top_n = st.slider("Palette size", 3, 8, 5)
    strip_width = st.slider("Resolution (px per step)", 10, 120, 40, step=5)
    gradient_height = st.slider("Gradient height (px)", 60, 240, 120, step=10)

sample = (
    "I woke to the warmth of sunlight and felt a quiet joy.\n"
    "But news arrived like a storm; fear crept in, then anger.\n"
    "Hours passed, and with a deep breath, I found a fragile calm.\n"
    "By night, hope returned—small, surprising, and bright."
)
text = st.text_area("Your text", value=sample, height=220)

if st.button("Generate"):
    with st.spinner("Analyzing emotions…"):
        timeline = score_text(text, smoothing=smoothing)
    if not timeline:
        st.warning("Please enter some text.")
        st.stop()

    # Palette
    ranked = make_palette(timeline, top_n=top_n)
    st.subheader("Palette")
    cols = st.columns(len(ranked))
    for col, (emo, w) in zip(cols, ranked):
        hex_color = EMOTION_COLORS[emo]
        col.markdown(f"<div style='background:{hex_color}; height:90px; border-radius:12px;'></div>", unsafe_allow_html=True)
        col.write(f"**{emo.title()}** — {hex_color}")
        col.caption(f"{w*100:.1f}% of total")

    # Gradient
    st.subheader("Emotional timeline")
    gradient_img = render_gradient(timeline, height=gradient_height, width_per_step=strip_width)
    st.image(gradient_img, use_column_width=True)

    # Breakdown table
    rows = []
    for i, se in enumerate(timeline, 1):
        row = {"#": i, "sentence": se.sentence, "top": se.top_label, "conf": round(se.top_conf, 3)}
        row.update({f"{e}": round(se.scores[e], 3) for e in EMOTION_ORDER if e in se.scores})
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Export
    img_bytes, json_bytes = save_image_and_json(gradient_img, timeline)
    c1, c2 = st.columns(2)
    c1.download_button("Download gradient PNG", data=img_bytes, file_name="emotional_gradient.png", mime="image/png")
    c2.download_button("Download timeline JSON", data=json_bytes, file_name="emotion_timeline.json", mime="application/json")
else:
    st.info("Tip: adjust smoothing for softer or sharper gradients.")
