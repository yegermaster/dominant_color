---
title: Dominant Colors
emoji: 🎨
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# 🎨 Dominant Colors

**Which few colors make up this picture?** Drop in a photo or a short video and get its palette, with the exact HEX and RGB values and how much of the frame each color covers.

<p align="center">
  <a href="https://huggingface.co/spaces/yegermaster/Dominant_Colors"><img src="https://img.shields.io/badge/%E2%96%B6%20Try%20it%20live-Hugging%20Face-f2a65a?style=for-the-badge" alt="Try it live"/></a>
</p>

<p align="center"><img src="assets/app.webp" alt="The app: an image, its five dominant colors and their values" width="720"/></p>

| 1 · Drop in | 2 · Cluster | 3 · Read it |
|---|---|---|
| A photo or a video (the app samples frames across the clip). | K-Means groups similar pixels; each group's center is one dominant color. | A palette bar plus a table of HEX, RGB and percentage, ready to copy. |

**Who it's for:** designers, video editors and anyone asking *"what is the color mood of this shot?"*. An eyedropper gives you one pixel; this gives you the whole picture's answer in one click.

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
