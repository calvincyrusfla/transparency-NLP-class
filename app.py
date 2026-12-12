import cv2
import numpy as np
import streamlit as st

import processing as P

st.set_page_config(page_title="Flyer Prep", page_icon="🎛️", layout="wide")

st.title("🎛️ Flyer Prep")
st.caption(
    "Get artist photos, logos and cover art ready for gig flyers and release posts: "
    "fix the exposure, cut out the background, add a caption, and download a transparent PNG."
)

# ------------------------------------------------------------------ upload
up = st.file_uploader("Upload an image (JPG or PNG)", type=["jpg", "jpeg", "png"])
if up is not None:
    raw = np.frombuffer(up.read(), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    name = up.name.rsplit(".", 1)[0]
    if img is None:
        st.error("Couldn't read that file. Try a different JPG or PNG.")
        st.stop()
else:
    img = P.sample_image()
    name = "sample"
    st.info("No upload yet, so here's a sample image. Upload your own above.")

# Keep things snappy on huge phone photos
MAX_SIDE = 1600
h, w = img.shape[:2]
if max(h, w) > MAX_SIDE:
    s = MAX_SIDE / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

# ---------------------------------------------------------------- controls
sb = st.sidebar
p = {}

sb.header("1 · Brightness & contrast")
p["brightness"] = sb.slider("Brightness", -100, 100, 0,
                            help="Adds or subtracts a constant from every pixel.")
p["contrast"] = sb.slider("Contrast", 0.5, 2.0, 1.0, 0.05,
                          help="Multiplies every pixel by this factor.")
p["clip"] = sb.checkbox("Clip values to 0–255", True,
                        help="Turn this off to see overflow: values over 255 wrap "
                             "around to dark numbers and bright areas turn into blotches.")
if not p["clip"] and (p["contrast"] > 1 or p["brightness"] > 0):
    sb.warning("Clipping is off, so bright pixels are overflowing.")

sb.header("2 · Remove background")
p["remove_bg"] = sb.checkbox("Make background transparent", True)
p["method"] = sb.selectbox("Threshold method",
                           ["Global", "Otsu (automatic)", "Adaptive"],
                           disabled=not p["remove_bg"],
                           help="Global: you pick the cutoff. Otsu: picks it for you from the histogram. "
                                "Adaptive: a cutoff per neighborhood. Great for documents in uneven light, "
                                "but on solid shapes it keeps mostly the edges.")
p["background"] = sb.radio("Background is…", ["Light", "Dark"], horizontal=True,
                           disabled=not p["remove_bg"],
                           help="Light: white wall, paper, sky. Dark: black backdrop, night shot.")
p["thresh"] = sb.slider("Threshold", 0, 255, 230 if p["background"] == "Light" else 30,
                        disabled=not (p["remove_bg"] and p["method"] == "Global"))
p["block"] = sb.slider("Adaptive block size", 3, 101, 31, 2,
                       disabled=not (p["remove_bg"] and p["method"] == "Adaptive"))
p["c"] = sb.slider("Adaptive C", -20, 30, 10,
                   disabled=not (p["remove_bg"] and p["method"] == "Adaptive"))
p["invert"] = sb.checkbox("Invert mask (bitwise_not)", False,
                          disabled=not p["remove_bg"],
                          help="Swap what's kept and what's removed.")
if p["remove_bg"] and p["method"] == "Otsu (automatic)":
    sb.caption(f"Otsu picked a cutoff of **{P.otsu_value(P.adjust(img, p['brightness'], p['contrast'], p['clip']))}**.")

sb.header("3 · Caption")
p["text"] = sb.text_input("Text", "", placeholder="e.g. DJ CYRUS · SAT 12.20 · MIAMI")
p["font"] = sb.selectbox("Font", list(P.FONTS.keys()), index=1)
p["text_size"] = sb.slider("Width (% of image)", 20, 95, 70)
p["text_pos"] = sb.radio("Position", ["Top", "Center", "Bottom"], index=2, horizontal=True)
p["text_color"] = sb.color_picker("Text color", "#FFFFFF")

sb.header("4 · Highlight box")
p["box_on"] = sb.checkbox("Draw a box", False)
p["bx"] = sb.slider("Left (%)", 0, 100, 25, disabled=not p["box_on"])
p["by"] = sb.slider("Top (%)", 0, 100, 20, disabled=not p["box_on"])
p["bw"] = sb.slider("Width (%)", 5, 100, 50, disabled=not p["box_on"])
p["bh"] = sb.slider("Height (%)", 5, 100, 60, disabled=not p["box_on"])
p["box_color"] = sb.color_picker("Box color", "#FF00FF")

# ------------------------------------------------------------------ result
result, mask = P.process(img, p)

c1, c2 = st.columns(2)
c1.subheader("Original")
c1.image(img[:, :, ::-1])
c2.subheader("Processed")
c2.image(P.on_checkerboard(result)[:, :, ::-1])
c2.caption("Checkerboard = transparent areas.")

with st.expander("Show the mask (alpha channel)"):
    st.image(mask, clamp=True,
             caption="White = kept, black = transparent")

ok, png = cv2.imencode(".png", result)
st.download_button("⬇️ Download transparent PNG", png.tobytes(),
                   file_name=f"{name}_flyer.png", mime="image/png",
                   type="primary")

with st.expander("How it works"):
    st.markdown(
        """
- **Image arithmetic.** Contrast uses `cv2.multiply` with a scale factor and brightness uses `cv2.add`,
  both in float64. `np.clip` keeps values in 0–255. With clipping off, values wrap around (overflow).
- **Thresholding.** Builds the mask: *Global* uses your cutoff, *Otsu* picks the cutoff from the histogram,
  *Adaptive* calculates a cutoff for each neighborhood (best for uneven lighting). It uses
  `THRESH_BINARY_INV` for light backgrounds and `THRESH_BINARY` for dark ones.
- **Alpha channel.** The mask becomes the 4th channel via `cv2.split` and `cv2.merge`. `cv2.bitwise_not` inverts it.
  It's saved as PNG because JPG can't store transparency.
- **Drawing.** `cv2.putText` for the caption (auto-sized with `getTextSize`) and `cv2.rectangle`
  for the highlight. Both are also stamped into the mask, so they stay visible on a transparent background.
"""
    )
