import streamlit as st
from PIL import Image
import numpy as np
import cv2
import pytesseract
import re

ocr_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = ocr_path


def _deskew(gray):
    """Estimate skew angle and rotate to deskew image."""
    coords = np.column_stack(np.where(gray < 255))
    if coords.size == 0:
        return gray
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = gray.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return rotated


def _contrast_stretch(gray):
    """Simple contrast stretching (min-max) to improve visibility."""
    p2, p98 = np.percentile(gray, (2, 98))
    if p2 == p98:
        return gray
    return cv2.normalize(gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)


def preprocess_image(image, resize_factor=2, denoise=True, deskew=False, sharpen=False, morph=None):
    """Enhanced but compact preprocessing pipeline.

    Steps: RGB->gray -> optional bilateral denoise -> optional deskew -> contrast stretch -> adaptive threshold -> optional morphology -> resize
    """
    img = np.array(image.convert('RGB'))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if denoise:
        gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    if deskew:
        gray = _deskew(gray)

    gray = _contrast_stretch(gray)

    if sharpen:
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        gray = cv2.filter2D(gray, -1, kernel)

    processed = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)

    if morph == 'open':
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, k)
    elif morph == 'close':
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, k)

    if resize_factor != 1:
        processed = cv2.resize(processed, None, fx=resize_factor, fy=resize_factor, interpolation=cv2.INTER_CUBIC)

    return processed


## function to extract text
def extract_text_from_med(image):
    text = pytesseract.image_to_string(image)
    return text


# func to exytract important info from medical report
def extract_patient_info(text):
    """
    Extract patient information and lab results from medical report text
    with built-in preprocessing to clean OCR text.
    """

    # 1) Text preprocessing
    text = text.upper()
    text = re.sub(r'[^A-Z0-9\s\:\./]', ' ', text)  # remove symbols
    text = re.sub(r'\s+', ' ', text).strip()
    text = text.replace('O', '0')
    text = text.replace('I', '1')

    # 2) Extract personal info
    patient_name = re.findall(
        r'(?:PATIENT\s*NAME|PATIENTNAME|PATIENT|NAME OF PATIENT|FULL\s*NAME|PT\s*NAME|NAME)\s*[:\-]?\s*([A-Z ]{2,40})',
        text
    )

    age = re.findall(r'AGE[:\s]+(\d+)', text)
    gender = re.findall(r'GENDER[:\s]+(MALE|FEMALE|M|F)', text)
    phone_number = re.findall(r'\b01\d{8,9}\b', text)
    patient_id = re.findall(r'ID[:\s]+(\d+)', text)
    report_date = re.findall(
        r'(?:DATE|REPORT DATE)\s*[:\-]?\s*(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})',
        text
    )

    # 3) Lab results
    lab_patterns = {
        "Hb": r'HB[:\s]+(\d+\.\d+)',
        "WBC": r'WBC[:\s]+(\d+\.\d+)',
        "Platelets": r'PLATELETS[:\s]+(\d+)',
        "CRP": r'CRP[:\s]+(\d+\.\d+)',
        "ESR": r'ESR[:\s]+(\d+)',
        "RBC": r'RBC[:\s]+(\d+\.\d+)',
        "HCT": r'HCT[:\s]+(\d+\.\d+)',
        "MCV": r'MCV[:\s]+(\d+\.\d+)',
        "MCH": r'MCH[:\s]+(\d+\.\d+)',
    }

    lab_results = {}
    for key, pattern in lab_patterns.items():
        matches = re.findall(pattern, text)
        lab_results[key] = matches[0] if matches else "Not found"

    # 4) return info
    info = {
        "Patient": patient_name[0].strip() if patient_name else "Unknown",
        "Age": age[0] if age else "Not found",
        "Gender": gender[0] if gender else "Not found",
        "Phone": phone_number[0] if phone_number else "Not found",
        "Patient_ID": patient_id[0] if patient_id else "Not found",
        "Report_Date": report_date[0] if report_date else "Not found",
        "Labs": lab_results
    }

    return info

##GUI_______________________
st.title("Medical Report APP using OCR")
st.write("Upload a medical report or medical test image ")
uploaded_file = st.file_uploader("Upload image....", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image')
    
    #button to trigger text extraction
    if st.button("Extract Text"):
        
        processed_image = preprocess_image(image)
            
        #extract text
        extracted_text = extract_text_from_med(processed_image)
        
        st.success('Text Extraction Completed!')
        
        #display extracted text
        st.subheader("Extracted Text:")
        st.text_area("Medical Report Text", value=extracted_text, height=300)

        #extract patient info
        patient_info = extract_patient_info(extracted_text) 
        st.subheader("Extracted Patient Information:")
        st.write(f"**Patient Name:** {patient_info['Patient']}")    
        st.write(f"**Phone Number:** {patient_info['Phone']}")
        st.write("**Lab Results:**")
        for lab, value in patient_info['Labs'].items():
            st.write(f"- **{lab}:** {value}")   



    
    
    
    
    
    
    
   


