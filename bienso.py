import cv2 as cv 
import easyocr
from threading import Thread
import queue
import numpy as np
import time

video_path = "D:/TGMT/baigiuxe.mp4"

cap = cv.VideoCapture(video_path)

if not cap.isOpened():
    print("Không mở được video")
    exit()

cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
fps = cap.get(cv.CAP_PROP_FPS)
frame_delay = int(1000 / fps) if fps > 0 else 33

reader = easyocr.Reader(["en"], gpu=False)

ocr_queue = queue.Queue(maxsize=2)
result_dict = {}
detected_plates = set()

def ocr_worker():
    while True:
        item = ocr_queue.get()
        if item is None:
            break
        frame_id, plate_img, x, y = item
        
        plate_gray = cv.cvtColor(plate_img, cv.COLOR_BGR2GRAY)
        clahe = cv.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
        plate_enhanced = clahe.apply(plate_gray)
        
        binary_plate = cv.adaptiveThreshold(plate_enhanced, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                           cv.THRESH_BINARY, 11, 2)
        
        kernel = cv.getStructuringElement(cv.MORPH_RECT, (2, 2))
        binary_plate = cv.morphologyEx(binary_plate, cv.MORPH_CLOSE, kernel)
        binary_plate = cv.morphologyEx(binary_plate, cv.MORPH_OPEN, kernel)
        
        results = reader.readtext(binary_plate, allowlist="0123456789ABCDEFGHKLMNPQRSTUVXY", detail=1)
        result_dict[frame_id] = (results, x, y, plate_img)

ocr_thread = Thread(target=ocr_worker, daemon=True)
ocr_thread.start()

frame_count = 0

def is_white_plate(plate_img):
    try:
        hsv = cv.cvtColor(plate_img, cv.COLOR_BGR2HSV)
        gray = cv.cvtColor(plate_img, cv.COLOR_BGR2GRAY)
        
        lower_white = np.array([0, 0, 150])
        upper_white = np.array([180, 100, 255])
        mask = cv.inRange(hsv, lower_white, upper_white)
        white_ratio = np.sum(mask > 0) / mask.size
        brightness = np.mean(gray)
        
        return (white_ratio > 0.15) or (brightness > 180)
    except:
        return False

def crop_plate(x, y, w, h, pad=15):
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(img.shape[1], x + w + pad)
    y2 = min(img.shape[0], y + h + pad)
    return img[y1:y2, x1:x2]

while True:
    loop_start = time.time()
    ret, img = cap.read()
    if not ret:
        break

    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    clahe = cv.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    bilateral = cv.bilateralFilter(enhanced, 9, 75, 75)
    edges = cv.Canny(bilateral, 30, 100)
    
    kernel_rect = cv.getStructuringElement(cv.MORPH_RECT, (8, 3))
    kernel_close = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
    
    dilated = cv.dilate(edges, kernel_rect, iterations=2)
    closed = cv.morphologyEx(dilated, cv.MORPH_CLOSE, kernel_close)
    
    contours, _ = cv.findContours(closed.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    plates = []
    img_size = img.shape[0] * img.shape[1]
    
    for cnt in contours:
        area = cv.contourArea(cnt)
        if area < 300:
            continue
        
        peri = cv.arcLength(cnt, True)
        approx = cv.approxPolyDP(cnt, 0.02 * peri, True)
        
        if len(approx) != 4:
            continue
            
        x, y, w, h = cv.boundingRect(cnt)
        aspect_ratio = w / float(h) if h > 0 else 0
        area_ratio = area / img_size
        
        if (1.8 < aspect_ratio < 7.0) and (0.0003 < area_ratio < 0.4):
            rect = cv.minAreaRect(cnt)
            min_side = min(rect[1])
            max_side = max(rect[1])
            side_ratio = min_side / max_side if max_side > 0 else 0
            
            if side_ratio > 0.15:
                plates.append((x, y, w, h))

    display_img = img.copy()
    
    for (x, y, w, h) in plates:
        cv.rectangle(display_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    frame_count += 1
    
    for i, (x, y, w, h) in enumerate(plates):
        plate_img = crop_plate(x, y, w, h)
        
        if is_white_plate(plate_img):
            try:
                ocr_queue.put_nowait((frame_count, plate_img, x, y))
            except queue.Full:
                pass

    if frame_count in result_dict:
        results, x, y, plate_img = result_dict[frame_count]
        plate_text = ""
        confidence_scores = []
        
        for (bbox, text, conf) in results:
            if conf > 0.25:
                plate_text += text
                confidence_scores.append(conf)
        
        if plate_text and len(confidence_scores) > 0:
            confidence_avg = np.mean(confidence_scores)
            
            if len(plate_text) >= 3 and confidence_avg > 0.2:
                font = cv.FONT_HERSHEY_SIMPLEX
                font_scale = 3
                thickness = 2
                text_size = cv.getTextSize(plate_text, font, font_scale, thickness)[0]
                
                cv.rectangle(display_img, (x - 15, y - 50), (x + text_size[0] + 15, y + 15), 
                            (0, 255, 0), -1)
                cv.putText(display_img, plate_text, (x, y), font, font_scale, (0, 0, 0), thickness)
                
                if plate_text not in detected_plates:
                    detected_plates.add(plate_text)
                    print(f"\n✓ PHÁT HIỆN: {plate_text} | Confidence: {confidence_avg:.2%}")

    cv.putText(display_img, f"Frame: {frame_count} | Candidates: {len(plates)}", (10, 30), 
               cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv.putText(display_img, f"FPS: {fps:.1f} | Detected: {len(detected_plates)}", (10, 65), 
               cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    
    cv.imshow("Nhan Dang Bien So Xe", display_img)
    cv.imshow("Edges", edges)
    cv.imshow("Enhanced", enhanced)
    
    loop_time = (time.time() - loop_start) * 1000
    wait_time = max(1, frame_delay - int(loop_time))
    
    if cv.waitKey(wait_time) & 0xFF == ord('q'):
        break

ocr_queue.put(None)
ocr_thread.join()
cap.release()
cv.destroyAllWindows()

print("\n" + "="*40)
print("TỔNG HỢP BIỂN SỐ PHÁT HIỆN")
print("="*40)
if detected_plates:
    for plate in sorted(detected_plates):
        print(f"• {plate}")
else:
    print("Không phát hiện biển số nào")
print("="*40)
