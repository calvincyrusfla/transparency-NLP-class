"""Image-processing core for Flyer Prep.

Every function takes and returns NumPy arrays (OpenCV BGR / grayscale),
so the Streamlit UI in app.py stays thin and this file can be tested alone.

Concepts used (from class):
  1. Image arithmetic  - brightness (add/subtract), contrast (multiply), clipping
  2. Thresholding      - global, inverse, Otsu, adaptive
  3. Alpha channels    - mask -> 4th channel via cv2.merge, bitwise_not to flip it
  4. Drawing           - putText for captions, rectangle for a highlight box
"""

import cv2
import numpy as np

FONTS = {
    "Simplex": cv2.FONT_HERSHEY_SIMPLEX,
    "Duplex": cv2.FONT_HERSHEY_DUPLEX,
    "Triplex": cv2.FONT_HERSHEY_TRIPLEX,
    "Complex": cv2.FONT_HERSHEY_COMPLEX,
    "Plain": cv2.FONT_HERSHEY_PLAIN,
    "Script": cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
}


# ---------------------------------------------------------------- arithmetic
def adjust(img, brightness=0, contrast=1.0, clip=True):
    """Brightness + contrast in float64, then clip (safe) or wrap (overflow demo).

    With clip=False, values above 255 wrap around to low numbers (276 -> 20),
    the same uint8 overflow shown in class, so bright areas turn into blotches.
    """
    f = np.float64(img)
    f = cv2.multiply(f, np.ones(f.shape, dtype="float64"), scale=contrast)
    f = cv2.add(f, np.ones(f.shape, dtype="float64") * brightness)
    if clip:
        return np.uint8(np.clip(f, 0, 255))
    return (np.round(f).astype(np.int64) % 256).astype(np.uint8)


# -------------------------------------------------------------- thresholding
def make_mask(img, method="Global", background="Light", thresh=240,
              block=31, c=10, invert=False):
    """Return a 0/255 mask: 255 = keep (subject), 0 = transparent (background).

    background="Light" -> pixels BRIGHTER than the cutoff are background,
                          so THRESH_BINARY_INV keeps the darker subject.
    background="Dark"  -> pixels DARKER than the cutoff are background,
                          so THRESH_BINARY keeps the brighter subject.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ttype = cv2.THRESH_BINARY_INV if background == "Light" else cv2.THRESH_BINARY

    if method == "Global":
        _, mask = cv2.threshold(gray, thresh, 255, ttype)
    elif method == "Otsu (automatic)":
        _, mask = cv2.threshold(gray, 0, 255, ttype + cv2.THRESH_OTSU)
    else:  # Adaptive
        block = block if block % 2 == 1 else block + 1
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                     ttype, block, c)

    if invert:
        mask = cv2.bitwise_not(mask)
    return mask


def otsu_value(img):
    """The cutoff Otsu picks, so the UI can show it."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(t)


# ------------------------------------------------------------------- drawing
def hex_to_bgr(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def draw_caption(img, mask, text, font="Duplex", size_pct=70, color="#FFFFFF",
                 position="Bottom", outline=True):
    """Centered caption sized to size_pct % of image width.

    Also stamps the text into the mask so it stays visible when the
    background around it has been made transparent.
    """
    if not text.strip():
        return img, mask
    h, w = img.shape[:2]
    face = FONTS[font]
    (tw, th), _ = cv2.getTextSize(text, face, 1.0, 2)
    scale = max(0.3, (w * size_pct / 100) / tw)
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, face, scale, thick)

    x = (w - tw) // 2
    margin = int(h * 0.05)
    y = {"Top": margin + th,
         "Center": (h + th) // 2,
         "Bottom": h - margin - base}[position]

    out, m = img.copy(), mask.copy()
    if outline:  # dark outline keeps text readable on any background
        cv2.putText(out, text, (x, y), face, scale, (0, 0, 0), thick * 3, cv2.LINE_AA)
        cv2.putText(m, text, (x, y), face, scale, 255, thick * 3, cv2.LINE_AA)
    cv2.putText(out, text, (x, y), face, scale, hex_to_bgr(color), thick, cv2.LINE_AA)
    cv2.putText(m, text, (x, y), face, scale, 255, thick, cv2.LINE_AA)
    return out, m


def draw_box(img, mask, x_pct, y_pct, w_pct, h_pct, color="#FF00FF", thick_pct=1.0):
    """Highlight rectangle; position and size are % of the image."""
    h, w = img.shape[:2]
    x1, y1 = int(w * x_pct / 100), int(h * y_pct / 100)
    x2 = min(w - 1, x1 + int(w * w_pct / 100))
    y2 = min(h - 1, y1 + int(h * h_pct / 100))
    t = max(2, int(min(h, w) * thick_pct / 100))
    out, m = img.copy(), mask.copy()
    cv2.rectangle(out, (x1, y1), (x2, y2), hex_to_bgr(color), t, cv2.LINE_AA)
    cv2.rectangle(m, (x1, y1), (x2, y2), 255, t, cv2.LINE_AA)
    return out, m


# ------------------------------------------------------------ alpha channel
def add_alpha(img, mask):
    """Attach the mask as the 4th (alpha) channel."""
    b, g, r = cv2.split(img)
    return cv2.merge([b, g, r, mask])


def on_checkerboard(bgra, square=None):
    """Composite a BGRA image over a gray checkerboard so transparency shows."""
    h, w = bgra.shape[:2]
    square = square or max(8, min(h, w) // 25)
    yy, xx = np.indices((h, w))
    board = (((yy // square) + (xx // square)) % 2 * 60 + 170).astype(np.uint8)
    board = cv2.merge([board, board, board])
    a = bgra[:, :, 3:4].astype(np.float32) / 255.0
    comp = bgra[:, :, :3].astype(np.float32) * a + board.astype(np.float32) * (1 - a)
    return comp.astype(np.uint8)


# ------------------------------------------------------------- sample image
def sample_image(w=900, h=700):
    """A built-in demo image (a vinyl record on a light backdrop) so the app
    works even before anyone uploads a file."""
    img = np.full((h, w, 3), 238, np.uint8)
    yy = np.indices((h, w))[0]
    img = cv2.subtract(img, np.uint8(yy / h * 25)[..., None].repeat(3, axis=2))
    c = (w // 2, h // 2 - 20)
    cv2.circle(img, c, 250, (25, 25, 25), -1, cv2.LINE_AA)
    for r in range(110, 245, 14):
        cv2.circle(img, c, r, (45, 45, 45), 1, cv2.LINE_AA)
    cv2.circle(img, c, 90, (40, 60, 200), -1, cv2.LINE_AA)
    cv2.circle(img, c, 10, (238, 238, 238), -1, cv2.LINE_AA)
    cv2.putText(img, "SIDE A", (c[0] - 45, c[1] + 50), cv2.FONT_HERSHEY_DUPLEX,
                0.8, (230, 230, 230), 1, cv2.LINE_AA)
    return img


def process(img, p):
    """Run the full pipeline. p is a dict of settings from the UI.
    Returns (bgra_result, mask)."""
    out = adjust(img, p["brightness"], p["contrast"], p["clip"])
    if p["remove_bg"]:
        mask = make_mask(out, p["method"], p["background"], p["thresh"],
                         p["block"], p["c"], p["invert"])
    else:
        mask = np.full(out.shape[:2], 255, np.uint8)
    if p["box_on"]:
        out, mask = draw_box(out, mask, p["bx"], p["by"], p["bw"], p["bh"], p["box_color"])
    if p["text"]:
        out, mask = draw_caption(out, mask, p["text"], p["font"], p["text_size"],
                                 p["text_color"], p["text_pos"])
    return add_alpha(out, mask), mask
