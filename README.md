---
title: Dominant Colors
emoji: 🎨
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# 🎨 Dominant Colors: Image & Video Palette Extractor

**Drop in a photo or a video clip, get back the handful of colors that define it.**
A small web app that turns any image or video into a clean color palette and a table of HEX, RGB and percentage values.

**[▶ Try the live demo on Hugging Face](https://huggingface.co/spaces/yegermaster/Dominant_Colors)**

![Palette extracted from an image](barney_img.png)

---

## Why I built it

Designers, video editors and curious people often want to know *"what is the color mood of this shot?"*. Eyedropper tools give you one pixel at a time. This app answers the real question in one click: which few colors make up most of what you see, and in what proportion.

## What it does

| | |
|---|---|
| **Images** | Upload any picture and get its top colors, ranked by how much of the image they cover. |
| **Videos** | Samples frames across the clip and builds one palette for the whole video. |
| **Tunable** | Choose how many colors (K), how much to downsample, how often to sample frames, and whether to ignore near-black and near-white pixels. |
| **Two outputs** | A ready-to-share palette bar, plus a table with HEX, RGB and share of the image. |

## How it works

1. **Sample.** The image is downscaled (or video frames are sampled every *N* frames) so the app stays fast on free hosting.
2. **Filter.** Optionally drop near-black and near-white pixels, which tend to dominate backgrounds and drown out the "real" colors.
3. **Cluster.** Run **K-Means** on the RGB pixels. Each cluster center is one dominant color, and the cluster size gives its percentage.
4. **Render.** Draw the palette bar with Pillow and return a sorted table with pandas.

## Tech stack

Python · Gradio · scikit-learn (K-Means) · NumPy · OpenCV · Pillow · pandas · deployed on Hugging Face Spaces

## Run it locally

```bash
git clone https://github.com/yegermaster/dominant_color.git
cd dominant_color
pip install -r requirements.txt
python app.py
```

Then open http://localhost:7860.

## Project structure

```
app.py                  # Gradio entry point: wires the UI to the processing functions
ui.py                   # Layout of the web interface
dominant_colors/
  simple.py             # Image pipeline: load, filter, K-Means, render palette
  video.py              # Video pipeline: frame sampling + the same clustering
base_code/              # Earlier command-line prototypes (kept for reference)
```

---

Made by [Itamar Yeger](https://github.com/yegermaster).
