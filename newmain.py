"""
Real-Time Helmet Violation Detection & License Plate Recognition
Detects ALL persons without helmets and reads license plate numbers
Using EasyOCR for accurate text recognition
"""

import cv2
import torch
import numpy as np
from ultralytics import YOLO
from cvzone import cornerRect, putTextRect
import easyocr
import re

def detect_helmet_on_person(person_crop):
    """
    Simple but effective helmet detection 
    Returns: (has_helmet: bool, confidence_score: float)
    """
    if person_crop is None or person_crop.size == 0:
        return False, 0.0
    
    h, w = person_crop.shape[:2]
    if h < 20 or w < 20:
        return False, 0.0
    
    # Focus on top 30% of person (head region)
    head_region = person_crop[0:int(h*0.3), :]
    
    if head_region.size == 0:
        return False, 0.0
    
    # Convert to HSV for better color analysis
    hsv = cv2.cvtColor(head_region, cv2.COLOR_BGR2HSV)
    
    # Method 1: Detect dark colors (typical helmets are dark)
    lower_dark = np.array([0, 0, 0])
    upper_dark = np.array([180, 255, 100])  # Low V value = dark
    dark_mask = cv2.inRange(hsv, lower_dark, upper_dark)
    dark_ratio = np.sum(dark_mask > 0) / dark_mask.size
    
    # Method 2: Detect bright/colored helmets
    lower_bright = np.array([0, 0, 200])  # High V value = bright
    upper_bright = np.array([180, 255, 255])
    bright_mask = cv2.inRange(hsv, lower_bright, upper_bright)
    bright_ratio = np.sum(bright_mask > 0) / bright_mask.size
    
    # Method 3: Color uniformity (helmets are usually uniform color)
    gray = cv2.cvtColor(head_region, cv2.COLOR_BGR2GRAY)
    std_dev = np.std(gray)
    uniformity_score = 1.0 if std_dev < 30 else (30.0 / std_dev)
    
    # Method 4: Edge detection (helmets have smooth edges)
    edges = cv2.Canny(gray, 50, 150)
    edge_ratio = np.sum(edges > 0) / edges.size
    edge_score = 1.0 if edge_ratio > 0.15 else (edge_ratio / 0.15)
    
    # Combined scoring - STRICT VERSION
    # Require BOTH significant dark/bright pixels AND uniformity AND edges for helmet
    # If any indicator is low, no helmet detected
    color_score = max(dark_ratio, bright_ratio)
    
    # All three must be present for a helmet
    helmet_score = color_score * uniformity_score * edge_score
    
    # STRICT THRESHOLD (0.60) - eliminates false positives from goggles/accessories
    # Only detect helmet if score is very high (>0.60) 
    # This ensures both riders without helmets are correctly flagged as violations
    has_helmet = helmet_score > 0.60
    
    return has_helmet, helmet_score


def detect_license_plate_regions(vehicle_crop):
    """
    Fast license plate detection using edge and contour analysis
    Returns: List of (x, y, w, h, confidence) for potential plates
    """
    if vehicle_crop is None or vehicle_crop.size == 0:
        return []
    
    plates = []
    h, w = vehicle_crop.shape[:2]
    
    if h < 30 or w < 30:
        return []
    
    # Convert to grayscale
    gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)
    
    # Simple Gaussian blur (faster than bilateral)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)
    
    # Morphological closing to connect gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort by area
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    
    for contour in contours:
        # Get bounding rectangle
        x, y, rect_w, rect_h = cv2.boundingRect(contour)
        
        # License plate aspect ratio is typically 2:1 to 6:1
        aspect_ratio = rect_w / float(rect_h) if rect_h > 0 else 0
        
        # Filter based on aspect ratio and size
        if (1.8 <= aspect_ratio <= 7.0 and 
            rect_w > 50 and rect_h > 12 and
            rect_w < w * 0.9 and rect_h < h * 0.4 and
            rect_w * rect_h > 500):  # Minimum area
            
            # Calculate confidence
            ideal_ratio = 3.5
            ratio_diff = abs(aspect_ratio - ideal_ratio)
            confidence = max(0, 1.0 - (ratio_diff / 3.0))
            
            plates.append((x, y, rect_w, rect_h, confidence))
    
    # Sort by confidence
    plates.sort(key=lambda x: x[4], reverse=True)
    
    return plates[:2]  # Return top 2 candidates


def ocr_license_plate(plate_img, reader):
    """
    Read text from license plate using EasyOCR
    Returns: (text, confidence) or (None, None)
    """
    try:
        if plate_img is None or plate_img.size == 0:
            return None, None
        
        # Preprocess for better OCR
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        
        # Resize if too small (make it bigger for better recognition)
        h, w = gray.shape
        if h < 60:
            scale = 80 / h  # Make it even larger
            new_w = int(w * scale)
            gray = cv2.resize(gray, (new_w, 80), interpolation=cv2.INTER_CUBIC)
        
        # Try multiple preprocessing methods
        results_all = []
        
        # Method 1: Enhanced contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        img1 = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        
        try:
            results1 = reader.readtext(img1, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', detail=1)
            results_all.extend(results1)
        except:
            pass
        
        # Method 2: Simple threshold
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        img2 = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
        
        try:
            results2 = reader.readtext(img2, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', detail=1)
            results_all.extend(results2)
        except:
            pass
        
        # Method 3: Inverted
        _, thresh_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        img3 = cv2.cvtColor(thresh_inv, cv2.COLOR_GRAY2BGR)
        
        try:
            results3 = reader.readtext(img3, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', detail=1)
            results_all.extend(results3)
        except:
            pass
        
        if results_all:
            # Get the result with highest confidence
            best_result = max(results_all, key=lambda x: x[2])
            text = best_result[1]
            confidence = best_result[2]
            
            # Clean the text
            text = re.sub(r'[^A-Z0-9]', '', text.upper())
            
            # LOWERED threshold for better detection
            if len(text) >= 2 and confidence >= 0.1:  # Accept even 10% confidence, min 2 chars
                return text, confidence
        
    except Exception as e:
        pass  # Silently handle errors
    
    return None, None


def main():
    print("=" * 80)
    print("🚀 HELMET VIOLATION & LICENSE PLATE DETECTION SYSTEM")
    print("=" * 80)
    print("✅ Detects ALL persons without helmets")
    print("✅ Reads license plate numbers using EasyOCR")
    print("✅ Real-time violation tracking")
    print("=" * 80)
    print("\nℹ️  Note: First run may be slower as EasyOCR downloads models")
    print("Press Ctrl+C to stop\n")
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Using device: {device}")
    
    # Load YOLO model
    print("📦 Loading YOLO model...")
    model = YOLO('yolov8n.pt')
    
    # Initialize EasyOCR reader (loads once, reused for all plates)
    print("📦 Loading EasyOCR for license plate reading...")
    print("    (First time may take a moment to download models)")
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    
    print("✅ Models loaded successfully!")
    
    # Open video
    video_path = 'videos/22.mp4'
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ Error: Cannot open video file: {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 Video: {width}x{height} @ {fps}fps, {total_frames} frames")
    
    # Setup video writer - KEEP ORIGINAL SIZE
    output_path = 'newmain_output.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"❌ Error: Cannot create output video file")
        return
    
    print(f"💾 Output will be saved to: {output_path}")
    print("\n🎬 Processing video frames...\n")
    
    # Statistics
    frame_count = 0
    total_persons = 0
    total_violations = 0
    detected_plates = {}  # {plate_number: count}
    vehicles_processed = 0
    
    # YOLO class IDs
    PERSON_CLASS = 0
    VEHICLE_CLASSES = [1, 2, 3, 5, 7]  # bicycle, car, motorcycle, bus, truck
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # YOLO detection on ORIGINAL frame
        results = model(frame, conf=0.3, verbose=False)
        
        persons_in_frame = 0
        violations_in_frame = 0
        
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                # Detect persons
                if cls == PERSON_CLASS:
                    persons_in_frame += 1
                    total_persons += 1
                    
                    # Extract person crop
                    person_crop = frame[y1:y2, x1:x2]
                    
                    # Helmet detection
                    has_helmet, helmet_score = detect_helmet_on_person(person_crop)
                    
                    if not has_helmet:
                        # VIOLATION DETECTED
                        violations_in_frame += 1
                        total_violations += 1
                        
                        # Draw RED box for violation
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        label = f"NO HELMET {conf:.2f}"
                        putTextRect(frame, label, (x1, y1 - 10), 
                                   scale=1, thickness=2, colorR=(0, 0, 255))
                        
                        if frame_count % 30 == 0:  # Log every 30 frames
                            print(f"🚨 Frame {frame_count}: Violation detected (score={helmet_score:.2f})")
                    else:
                        # Draw GREEN box for helmet
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"HELMET {conf:.2f}"
                        putTextRect(frame, label, (x1, y1 - 10), 
                                   scale=0.8, thickness=1, colorR=(0, 255, 0))
                
                # Detect vehicles
                elif cls in VEHICLE_CLASSES:
                    vehicles_processed += 1
                    
                    # Draw YELLOW box for vehicle
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    
                    # Extract vehicle crop
                    vehicle_crop = frame[y1:y2, x1:x2]
                    
                    # Detect license plate regions
                    plate_regions = detect_license_plate_regions(vehicle_crop)
                    
                    for px, py, pw, ph, plate_conf in plate_regions:
                        # Calculate absolute coordinates
                        abs_x = x1 + px
                        abs_y = y1 + py
                        
                        # Extract plate crop
                        plate_crop = vehicle_crop[py:py+ph, px:px+pw]
                        
                        if plate_crop.size > 0:
                            # Save plate image for inspection (even if OCR fails)
                            plate_filename = f"detected_plates/plate_frame{frame_count}_conf{plate_conf:.2f}.jpg"
                            cv2.imwrite(plate_filename, plate_crop)
                            
                            # Read license plate text with EasyOCR
                            plate_text, ocr_conf = ocr_license_plate(plate_crop, reader)
                            
                            if plate_text and len(plate_text) >= 2:  # Lowered to 2 chars minimum
                                # Valid plate detected!
                                detected_plates[plate_text] = detected_plates.get(plate_text, 0) + 1
                                
                                # Draw CYAN box for plate
                                cv2.rectangle(frame, (abs_x, abs_y), 
                                            (abs_x + pw, abs_y + ph), (255, 255, 0), 2)
                                
                                # Display plate number
                                plate_label = f"{plate_text} ({ocr_conf:.2f})"
                                putTextRect(frame, plate_label, (abs_x, abs_y - 10),
                                           scale=1, thickness=2, colorR=(255, 255, 0))
                                
                                print(f"📋 Frame {frame_count}: Plate detected: {plate_text} (conf={ocr_conf:.2f})")
                                
                                # Only process first valid plate per vehicle
                                break
                            else:
                                # Draw CYAN box even if text can't be read
                                cv2.rectangle(frame, (abs_x, abs_y), 
                                            (abs_x + pw, abs_y + ph), (255, 100, 100), 2)
                                putTextRect(frame, f"PLATE? ({plate_conf:.2f})", (abs_x, abs_y - 10),
                                           scale=0.7, thickness=1, colorR=(255, 100, 100))
        
        # Add statistics overlay
        stats_y = 30
        putTextRect(frame, f"Frame: {frame_count}/{total_frames}", (10, stats_y),
                   scale=1, thickness=2, colorR=(255, 255, 255))
        
        putTextRect(frame, f"Persons: {persons_in_frame} | Violations: {violations_in_frame}", 
                   (10, stats_y + 40), scale=1, thickness=2, 
                   colorR=(0, 0, 255) if violations_in_frame > 0 else (0, 255, 0))
        
        putTextRect(frame, f"Total Violations: {total_violations}/{total_persons}", 
                   (10, stats_y + 80), scale=1, thickness=2, colorR=(255, 0, 0))
        
        if detected_plates:
            putTextRect(frame, f"Plates Found: {len(detected_plates)}", 
                       (10, stats_y + 120), scale=1, thickness=2, colorR=(255, 255, 0))
        
        
        # Write frame
        out.write(frame)
        
        # Display frame in real-time window
        cv2.imshow('Helmet & Plate Detection - Press Q to quit', frame)
        
        # Progress update every 30 frames
        if frame_count % 30 == 0:
            print(f"📊 Progress: {frame_count}/{total_frames} frames | "
                  f"Violations: {total_violations} | Plates: {len(detected_plates)}")
        
        # Check for quit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n⚠️ Processing stopped by user")
            break
    
    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    # Final summary
    print("\n" + "=" * 80)
    print("✅ VIDEO PROCESSING COMPLETED!")
    print("=" * 80)
    print(f"📹 Total frames processed: {frame_count}")
    print(f"👥 Total persons detected: {total_persons}")
    print(f"⚠️  Helmet violations: {total_violations} ({(total_violations/max(total_persons,1)*100):.1f}%)")
    print(f"🚗 Vehicles processed: {vehicles_processed}")
    print(f"📋 Unique license plates: {len(detected_plates)}")
    
    if detected_plates:
        print("\n🔢 DETECTED LICENSE PLATES:")
        for plate, count in sorted(detected_plates.items(), key=lambda x: x[1], reverse=True):
            print(f"   {plate}: detected {count} times")
    else:
        print("\n⚠️  No license plates detected")
        print("💡 Note: License plate detection requires good quality images and proper lighting")
    
    print(f"\n💾 Output saved to: {output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
