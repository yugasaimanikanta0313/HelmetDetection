import cv2
import numpy as np
from ultralytics import YOLO
import cvzone

def detect_helmet_on_person(person_crop):
    """
    Improved helmet detection logic - more strict to catch violations
    """
    if person_crop is None or person_crop.size == 0:
        return False, 0.0
    
    # Get the upper portion of the person (head region - top 30%)
    height = person_crop.shape[0]
    head_region = person_crop[:int(height * 0.3), :]
    
    if head_region.size == 0:
        return False, 0.0
    
    # Convert to different color spaces for analysis
    hsv = cv2.cvtColor(head_region, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(head_region, cv2.COLOR_BGR2GRAY)
    
    # Method 1: Detect typical helmet colors (dark objects)
    # Helmets are usually solid colored and uniform
    lower_helmet = np.array([0, 0, 0])
    upper_helmet = np.array([180, 255, 100])  # Darker objects
    helmet_mask = cv2.inRange(hsv, lower_helmet, upper_helmet)
    
    # Method 2: Look for uniform/solid regions (helmets have consistent color)
    # Calculate standard deviation - helmets have low deviation, hair/skin has high
    std_dev = np.std(gray)
    
    # Method 3: Edge detection - helmets have distinct edges
    edges = cv2.Canny(gray, 50, 150)
    edge_pixels = cv2.countNonZero(edges)
    
    # Calculate metrics
    total_pixels = head_region.shape[0] * head_region.shape[1]
    helmet_pixels = cv2.countNonZero(helmet_mask)
    helmet_percentage = helmet_pixels / total_pixels
    edge_percentage = edge_pixels / total_pixels
    
    # Scoring system for helmet detection
    helmet_score = 0.0
    
    # Score based on dark/uniform color (typical helmet characteristic)
    if helmet_percentage > 0.4:  # More than 40% dark pixels
        helmet_score += 0.4
    
    # Score based on uniformity (low standard deviation means uniform color)
    if std_dev < 30:  # Low variation indicates solid color (helmet)
        helmet_score += 0.3
    else:
        helmet_score -= 0.2  # High variation indicates hair/skin (no helmet)
    
    # Score based on edge detection (helmets have clear boundaries)
    if 0.1 < edge_percentage < 0.3:  # Moderate edges indicate helmet shape
        helmet_score += 0.3
    
    # STRICT THRESHOLD: Require strong evidence for helmet
    # If score is below 0.5, assume NO HELMET (violation)
    has_helmet = helmet_score > 0.5
    confidence = min(max(helmet_score, 0.0), 1.0)
    
    # For debugging - print detection details
    if not has_helmet:
        print(f"🚨 VIOLATION DETECTED: helmet_score={helmet_score:.2f}, dark_pixels={helmet_percentage:.2f}, std_dev={std_dev:.1f}, edges={edge_percentage:.2f}")
    
    return has_helmet, confidence

def main():
    """Test helmet detection on video"""
    model = YOLO('yolov8n.pt')
    cap = cv2.VideoCapture('./videos/12.mp4')
    
    frame_count = 0
    total_violations = 0
    
    while True:
        success, img = cap.read()
        if not success:
            break
            
        frame_count += 1
        
        # Run YOLO detection
        results = model(img, stream=True)
        
        current_violations = 0
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0]
                cls = int(box.cls[0])
                class_name = model.names[cls]
                
                if conf < 0.5:
                    continue
                
                # Only check persons for helmet detection
                if class_name == "person":
                    person_crop = img[y1:y2, x1:x2]
                    has_helmet, helmet_conf = detect_helmet_on_person(person_crop)
                    
                    if has_helmet:
                        color = (0, 255, 0)  # Green for helmet
                        status = f"HELMET ✓ ({helmet_conf:.2f})"
                    else:
                        color = (0, 0, 255)  # Red for no helmet
                        status = f"🚨 VIOLATION 🚨 ({helmet_conf:.2f})"
                        current_violations += 1
                        total_violations += 1
                        
                        # Add extra visual alert for violations
                        cv2.rectangle(img, (x1-3, y1-3), (x2+3, y2+3), (0, 0, 255), 4)
                        print(f"🚨 HELMET VIOLATION DETECTED at frame {frame_count}")
                    
                    # Draw detection box and label
                    w, h = x2 - x1, y2 - y1
                    cvzone.cornerRect(img, (x1, y1, w, h), l=15, rt=5, colorR=color)
                    cvzone.putTextRect(img, status, (x1, y1-15), scale=0.9, offset=8, 
                                      thickness=2, colorT=(255, 255, 255), colorR=color)
        
        # Display frame info
        cvzone.putTextRect(img, f'Frame: {frame_count} | Violations: {current_violations} | Total: {total_violations}',
                          (10, 30), scale=1.2, thickness=2, colorR=(50, 50, 50))
        
        cv2.imshow("Helmet Detection Test", img)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        # Show every 10th frame to see progress
        if frame_count % 10 == 0:
            print(f"📊 Frame {frame_count} | Current Violations: {current_violations} | Total Violations: {total_violations}")
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Detection complete! Total violations found: {total_violations}")

if __name__ == "__main__":
    main()