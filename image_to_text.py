import cv2
import re


def predict_number_plate(img, ocr):
    try:
        if img is None or img.size == 0:
            return None, None
            
        result = ocr.ocr(img)
        if result and result[0] and len(result[0]) > 0:
            texts = []
            scores = []
            
            for line in result[0]:
                if line and len(line) >= 2 and line[1] and len(line[1]) >= 2:
                    texts.append(line[1][0])
                    scores.append(line[1][1])
            
            if texts and scores and len(texts) > 0 and len(scores) > 0:
                if (scores[0]*100) >= 60:  # Lower threshold for better detection
                    clean_text = re.sub(r'[^a-zA-Z0-9]', '', texts[0])
                    if len(clean_text) >= 3:  # At least 3 characters for a valid plate
                        return clean_text, scores[0]
    except Exception as e:
        # Only print error if it's not a common OCR issue
        if "string index out of range" not in str(e):
            print(f"OCR Error in predict_number_plate: {e}")
    return None, None
