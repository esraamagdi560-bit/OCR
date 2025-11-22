
# Medical Report OCR

Simple Streamlit app to extract text and basic patient/lab information from medical report images using Tesseract OCR and OpenCV preprocessing.

## Features
- Upload JPG/PNG images of medical reports.
- Lightweight preprocessing: denoise, deskew, contrast stretch, adaptive thresholding, morphology, and resize.
- Configurable OCR language and page segmentation mode (PSM).
- Basic parsing for patient name, age, gender, phone, patient ID, report date, and common lab results.

## Requirements
- Python 3.8+
- Tesseract OCR (separate install). On Windows, install from: https://github.com/tesseract-ocr/tesseract
	- Default executable path used by the app: `C:\Program Files\Tesseract-OCR\tesseract.exe` (change in `app.py` if different).

Python packages (recommended install):

```
pip install streamlit pillow opencv-python pytesseract numpy
```

If you prefer, create a virtual environment first:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the app

From the project folder run:

```cmd
streamlit run app.py
```

Open the URL printed by Streamlit in your browser.

## Usage tips for better OCR
- Increase `Resize factor` in the UI for images with small text.
- Enable `Auto-deskew` for rotated/scanned documents.
- Use `Denoise` (bilateral) for noisy scans; it preserves edges.
- If text segmentation is poor, try different Tesseract PSM values (common choices: 3, 6, 11, 12).
- For non-English reports install the corresponding Tesseract language pack and set the `OCR language` (e.g., `eng+spa`).

## Debugging
- If OCR returns empty text, open the preprocessed image (you can modify `app.py` to call `st.image(...)` on the processed image) to inspect preprocessing results.
- Verify Tesseract is installed and the path in `app.py` matches your installation.

## Next steps (ideas)
- Add an option to save extracted results as CSV/JSON.
- Add a debug preview panel showing intermediate preprocessing stages.
- Improve parsing rules for region-specific report formats.

---
Made for quick prototyping and manual use. Adjust `app.py` for automation or production workflows.
