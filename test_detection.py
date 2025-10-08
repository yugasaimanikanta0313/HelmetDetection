from ultralytics import YOLO
import cv2
import torch

# Load model
model = YOLO("yolov8n.pt")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load video
cap = cv2.VideoCapture("videos/22.mp4")

# Process video
frame_count = 0
while True:
    success, img = cap.read()
    if not success:
        break
    
    frame_count += 1
    print(f"Processing frame {frame_count}")
    
    # Run detection
    results = model(img, device=device, verbose=False)
    
    # Draw detections
    for r in results:
        boxes = r.boxes
        if boxes is not None:
            for box in boxes:
                # Get coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())
                
                # Get class name
                class_name = model.names[cls]
                
                print(f"Detected: {class_name} with confidence {conf:.2f}")
                
                # Draw bounding box
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(img, f"{class_name} {conf:.2f}", (int(x1), int(y1)-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Show frame
    cv2.imshow('Detection Test', img)
    
    # Break on 'q' or after 50 frames for testing
    if cv2.waitKey(1) & 0xFF == ord('q') or frame_count > 50:
        break

cap.release()
cv2.destroyAllWindows()
print(f"Processed {frame_count} frames")