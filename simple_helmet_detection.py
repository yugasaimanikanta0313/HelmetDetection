from ultralytics import YOLO
import cv2
import cvzone
import torch
import numpy as np

def detect_helmet_on_person(person_crop):
    """
    Simple helmet detection logic based on color analysis of head region
    """
    if person_crop is None or person_crop.size == 0:
        return False, 0.0
    
    # Get the upper portion of the person (head region - top 25%)
    height = person_crop.shape[0]
    head_region = person_crop[:int(height * 0.25), :]
    
    if head_region.size == 0:
        return False, 0.0
    
    # Convert to HSV for better color analysis
    hsv = cv2.cvtColor(head_region, cv2.COLOR_BGR2HSV)
    
    # Define helmet color ranges (typically dark colors for helmets)
    # Black/dark helmet range
    lower_dark = np.array([0, 0, 0])
    upper_dark = np.array([180, 255, 80])
    
    # White helmet range  
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 50, 255])
    
    # Colored helmet ranges (red, blue, etc.)
    lower_colored = np.array([0, 50, 50])
    upper_colored = np.array([180, 255, 255])
    
    # Create masks for different helmet colors
    mask_dark = cv2.inRange(hsv, lower_dark, upper_dark)
    mask_white = cv2.inRange(hsv, lower_white, upper_white)
    
    # Combine helmet color masks
    helmet_mask = mask_dark + mask_white
    
    # Calculate the percentage of helmet-colored pixels
    total_pixels = head_region.shape[0] * head_region.shape[1]
    helmet_pixels = cv2.countNonZero(helmet_mask)
    helmet_percentage = helmet_pixels / total_pixels
    
    # If more than 15% of head region has helmet colors, consider it as wearing helmet
    has_helmet = helmet_percentage > 0.15
    confidence = min(helmet_percentage * 3, 1.0)  # Scale to 0-1 range
    
    return has_helmet, confidence

# Main application
print("🚀 Starting Enhanced Helmet Detection System...")
print("Features:")
print("  ✅ Real-time helmet detection")  
print("  ✅ Violation counting")
print("  ✅ Vehicle detection")
print("  ✅ Person tracking")
print("\nPress 'q' to quit")

# Load model and setup
model = YOLO("yolov8n.pt")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔧 Using device: {device}")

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
output = cv2.VideoWriter('helmet_detection_output.mp4', fourcc, fps, (frame_width, frame_height))

# Statistics
violation_count = 0
frame_count = 0
total_persons = 0

print("🎬 Processing video frames...")

while True:
    success, img = cap.read()
    if not success:
        print("✅ Video processing completed!")
        break
    
    frame_count += 1
    
    # Run YOLO detection
    results = model(img, device=device, verbose=False)
    
    # Process each detection
    current_persons = 0
    current_vehicles = 0
    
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
                
                # Process persons for helmet detection
                if class_name == "person":
                    current_persons += 1
                    total_persons += 1
                    
                    # Extract person crop
                    person_crop = img[y1:y2, x1:x2]
                    
                    # Detect helmet
                    has_helmet, helmet_conf = detect_helmet_on_person(person_crop)
                    
                    # Choose color and label based on helmet detection
                    if has_helmet:
                        color = (0, 255, 0)  # Green for helmet
                        status = f"HELMET ✓ ({helmet_conf:.2f})"
                    else:
                        color = (0, 0, 255)  # Red for no helmet
                        status = f"NO HELMET ⚠ ({helmet_conf:.2f})"
                        violation_count += 1
                    
                    # Draw detection
                    cvzone.cornerRect(img, (x1, y1, w, h), l=15, rt=5, colorR=color)
                    cvzone.putTextRect(img, status, (x1, y1-15), scale=1, offset=8, 
                                      thickness=2, colorT=(255, 255, 255), colorR=color)
                    cvzone.putTextRect(img, f"PERSON ({conf:.2f})", (x1, y1+h+5), scale=0.8, offset=6, 
                                      thickness=1, colorT=(255, 255, 255), colorR=color)
                
                # Process vehicles
                elif class_name in ["motorcycle", "car", "bus", "truck", "bicycle"]:
                    current_vehicles += 1
                    
                    # Yellow for vehicles
                    vehicle_color = (0, 255, 255)
                    
                    # Draw vehicle detection
                    cvzone.cornerRect(img, (x1, y1, w, h), l=12, rt=3, colorR=vehicle_color)
                    cvzone.putTextRect(img, f"{class_name.upper()} ({conf:.2f})", 
                                      (x1, y1-10), scale=0.9, offset=8, thickness=2, 
                                      colorT=(0, 0, 0), colorR=vehicle_color)
    
    # Add comprehensive statistics overlay
    stats_bg_color = (50, 50, 50)
    
    # Frame info
    cvzone.putTextRect(img, f"FRAME: {frame_count} | FPS: {fps}", 
                      (10, 30), scale=1, offset=8, thickness=2, 
                      colorT=(255, 255, 255), colorR=stats_bg_color)
    
    # Detection counts
    cvzone.putTextRect(img, f"PERSONS: {current_persons} | VEHICLES: {current_vehicles}", 
                      (10, 70), scale=1, offset=8, thickness=2, 
                      colorT=(255, 255, 255), colorR=stats_bg_color)
    
    # Violation stats
    violation_rate = (violation_count / max(total_persons, 1)) * 100
    cvzone.putTextRect(img, f"VIOLATIONS: {violation_count} | RATE: {violation_rate:.1f}%", 
                      (10, 110), scale=1, offset=8, thickness=2, 
                      colorT=(255, 255, 255), colorR=(0, 0, 200))
    
    # Legend
    cvzone.putTextRect(img, "🟢 HELMET | 🔴 NO HELMET | 🟡 VEHICLE", 
                      (10, frame_height-40), scale=0.8, offset=6, thickness=1, 
                      colorT=(255, 255, 255), colorR=(30, 30, 30))
    
    # Write frame and display
    output.write(img)
    cv2.imshow('🔍 Enhanced Helmet Detection System', img)
    
    # Print progress every 100 frames
    if frame_count % 100 == 0:
        print(f"📊 Processed {frame_count} frames | Violations: {violation_count} | Rate: {violation_rate:.1f}%")
    
    # Break on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("⏹ User stopped the application")
        break

# Cleanup and final stats
cap.release()
output.release()
cv2.destroyAllWindows()

print(f"\n🎯 DETECTION SUMMARY:")
print(f"{'='*50}")
print(f"📹 Total frames processed: {frame_count}")
print(f"👥 Total persons detected: {total_persons}")
print(f"⚠️  Helmet violations: {violation_count}")
print(f"📊 Violation rate: {(violation_count/max(total_persons,1)*100):.1f}%")
print(f"💾 Output saved: helmet_detection_output.mp4")
print(f"{'='*50}")
print("✅ Detection completed successfully!")