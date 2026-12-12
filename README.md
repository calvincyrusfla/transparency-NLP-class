# Flyer Prep

A small Streamlit app that gets artist photos, logos and cover art ready for gig flyers and release posts.

Upload an image, then:
1. **Fix brightness and contrast.** Turn clipping off to see uint8 overflow happen.
2. **Remove the background** with Global, Otsu or Adaptive thresholding, light or dark backgrounds, and an optional `bitwise_not` invert.
3. **Add a caption**, with font, size, color and position controls.
4. **Draw a highlight box.**
5. **Download a transparent PNG.**

Built for a Computer Vision class assignment. It uses image arithmetic, thresholding, alpha channels/masks, and drawing/annotation.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py`: the Streamlit interface
- `processing.py`: the OpenCV image processing, one function per concept
- `requirements.txt`: uses `opencv-python-headless` so it runs on Streamlit Community Cloud
