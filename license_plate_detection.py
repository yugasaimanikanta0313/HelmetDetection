from ultralytics import YOLO
import cv2
import cvzone
import torch
import numpy as np
import re
from paddleocr import PaddleOCR

def enhance_image_for_ocr(img):
    """
    Preprocess image for better OCR results
    """
    if img is None or img.size == 0:
        return None
    
    # Resize if too small
    if img.shape[0] < 50 or img.shape[1] < 100:
        img = cv2.resize(img, (200, 100), interpolation=cv2.INTER_CUBIC)
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    
    # Apply adaptive threshold
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    # Apply morphological operations
    kernel = np.ones((2, 2), np.uint8)
    processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    return processed

def extract_license_plate_text(img, ocr):
    """
    Extract text from license plate image
    """
    try:
        # Try original image first
        result = ocr.ocr(img)
        if result and result[0]:
            for line in result[0]:
                text = line[1][0]
                confidence = line[1][1]
                
                if confidence > 0.6:
                    # Clean the text
                    clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
                    if len(clean_text) >= 4:
                        return clean_text, confidence
        
        # Try enhanced image
        enhanced = enhance_image_for_ocr(img)
        if enhanced is not None:
            result_enhanced = ocr.ocr(enhanced)
            if result_enhanced and result_enhanced[0]:
                for line in result_enhanced[0]:
                    text = line[1][0]
                    confidence = line[1][1]
                    
                    if confidence > 0.5:
                        clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
                        if len(clean_text) >= 4:
                            return clean_text, confidence
    
    except Exception as e:
        print(f"OCR Error: {e}")
    
    return None, 0.0

def detect_license_plates_in_vehicle(vehicle_crop):
    """
    Detect potential license plate regions in vehicle image
    """
    if vehicle_crop is None or vehicle_crop.size == 0:
        return []
    
    plates = []
    gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)
    
    # Edge detection for finding rectangular shapes
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Filter by area
        if 200 < area < 10000:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h
            
            # License plates typically have aspect ratio between 2:1 and 6:1
            if 2.0 <= aspect_ratio <= 6.0 and w > 60 and h > 15:
                plate_crop = vehicle_crop[y:y+h, x:x+w]
                plates.append({
                    'bbox': (x, y, w, h),
                    'crop': plate_crop,
                    'area': area,
                    'aspect_ratio': aspect_ratio
                })
    
    # Sort by area (larger plates first)
    plates.sort(key=lambda x: x['area'], reverse=True)
    return plates

# Main application
print("🔍 Starting License Plate Detection System...")
print("Features:")
print("  ✅ Vehicle detection")
print("  ✅ License plate localization")  
print("  ✅ OCR text extraction")
print("  ✅ Multiple plate formats")
print("\nPress 'q' to quit")

# Load models
model = YOLO("yolov8n.pt")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔧 Using device: {device}")

# Initialize OCR
print("📝 Loading OCR models...")
ocr = PaddleOCR(use_textline_orientation=True, lang='en', show_log=False)

# Load video
cap = cv2.VideoCapture("videos/22.mp4")
if not cap.isOpened():
    print("❌ Error: Could not open video file")
    exit()

# Video writer setup
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
output = cv2.VideoWriter('license_plate_output.mp4', fourcc, fps, (frame_width, frame_height))

# Statistics
frame_count = 0
plates_detected = 0
plates_with_text = 0
detected_plates = set()

print("🎬 Processing video frames...")

while True:
    success, img = cap.read()
    if not success:
        print("✅ Video processing completed!")
        break
    
    frame_count += 1
    
    # Run YOLO detection
    results = model(img, device=device, verbose=False)
    
    # Process detections
    current_vehicles = 0
    current_plates = 0
    
    for r in results:
        boxes = r.boxes
        if boxes is not None:
            for box in boxes:
                # Get coordinates and info
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                class_name = model.names[cls]
                
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                w, h = x2 - x1, y2 - y1
                
                # Filter by confidence
                if conf < 0.5:
                    continue
                
                # Process vehicles for license plate detection
                if class_name in ["car", "motorcycle", "bus", "truck"]:
                    current_vehicles += 1
                    
                    # Draw vehicle bounding box
                    cvzone.cornerRect(img, (x1, y1, w, h), l=15, rt=5, colorR=(255, 255, 0))
                    cvzone.putTextRect(img, f"{class_name.upper()} ({conf:.2f})", 
                                      (x1, y1-15), scale=1, offset=8, thickness=2, 
                                      colorT=(0, 0, 0), colorR=(255, 255, 0))
                    
                    # Extract vehicle crop for plate detection
                    vehicle_crop = img[max(0, y1):min(img.shape[0], y2), 
                                     max(0, x1):min(img.shape[1], x2)]
                    
                    # Detect license plates in vehicle
                    potential_plates = detect_license_plates_in_vehicle(vehicle_crop)
                    
                    for plate_info in potential_plates[:2]:  # Max 2 plates per vehicle
                        plate_x, plate_y, plate_w, plate_h = plate_info['bbox']
                        plate_crop = plate_info['crop']
                        
                        # Convert to global coordinates
                        global_x1 = x1 + plate_x
                        global_y1 = y1 + plate_y
                        global_x2 = global_x1 + plate_w
                        global_y2 = global_y1 + plate_h
                        
                        # Try OCR on the plate
                        plate_text, ocr_conf = extract_license_plate_text(plate_crop, ocr)
                        
                        if plate_text:
                            current_plates += 1
                            plates_with_text += 1
                            detected_plates.add(plate_text)
                            
                            # Draw plate with text
                            cvzone.cornerRect(img, (global_x1, global_y1, plate_w, plate_h), 
                                            l=8, rt=3, colorR=(0, 255, 255))
                            cvzone.putTextRect(img, f"{plate_text} ({ocr_conf:.2f})", 
                                              (global_x1, global_y1-10), scale=0.8, offset=6, 
                                              thickness=2, colorT=(0, 0, 0), colorR=(0, 255, 255))
                        else:
                            # Draw detected plate region without text
                            plates_detected += 1
                            cv2.rectangle(img, (global_x1, global_y1), (global_x2, global_y2), (255, 0, 255), 2)
                            cvzone.putTextRect(img, "PLATE DETECTED", 
                                              (global_x1, global_y1-10), scale=0.6, offset=4, 
                                              thickness=1, colorT=(255, 255, 255), colorR=(255, 0, 255))
    
    # Add statistics overlay
    stats_bg = (50, 50, 50)
    
    cvzone.putTextRect(img, f"FRAME: {frame_count} | VEHICLES: {current_vehicles}", 
                      (10, 30), scale=1, offset=8, thickness=2, 
                      colorT=(255, 255, 255), colorR=stats_bg)
    
    cvzone.putTextRect(img, f"PLATES FOUND: {current_plates} | TOTAL UNIQUE: {len(detected_plates)}", 
                      (10, 70), scale=1, offset=8, thickness=2, 
                      colorT=(255, 255, 255), colorR=stats_bg)
    
    success_rate = (plates_with_text / max(plates_detected + plates_with_text, 1)) * 100
    cvzone.putTextRect(img, f"OCR SUCCESS: {plates_with_text} | RATE: {success_rate:.1f}%", 
                      (10, 110), scale=1, offset=8, thickness=2, 
                      colorT=(255, 255, 255), colorR=(0, 150, 0))
    
    # Legend
    cvzone.putTextRect(img, "🟡 VEHICLE | 🟦 PLATE+TEXT | 🟣 PLATE ONLY", 
                      (10, frame_height-40), scale=0.8, offset=6, thickness=1, 
                      colorT=(255, 255, 255), colorR=(30, 30, 30))
    
    # Write and display
    output.write(img)
    cv2.imshow('🔍 License Plate Detection System', img)
    
    # Progress update
    if frame_count % 50 == 0:
        print(f"📊 Frame {frame_count} | Vehicles: {current_vehicles} | Plates: {len(detected_plates)}")
    
    # Break on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("⏹ User stopped the application")
        break

# Cleanup and results
cap.release()
output.release()
cv2.destroyAllWindows()

print(f"\n🎯 LICENSE PLATE DETECTION SUMMARY:")
print(f"{'='*60}")
print(f"📹 Total frames processed: {frame_count}")
print(f"🚗 Vehicles detected: {current_vehicles}")
print(f"📋 Plate regions found: {plates_detected + plates_with_text}")
print(f"📝 Plates with OCR text: {plates_with_text}")
print(f"🔢 Unique plate numbers: {len(detected_plates)}")
if detected_plates:
    print(f"📄 Detected plates: {', '.join(sorted(detected_plates))}")
print(f"📊 OCR success rate: {success_rate:.1f}%")
print(f"💾 Output saved: license_plate_output.mp4")
print(f"{'='*60}")
print("✅ License plate detection completed!")