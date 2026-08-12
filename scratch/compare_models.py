import cv2
import torch
from ultralytics import YOLO
import numpy as np
import os

# Settings
video_path = r'C:\Nguyen\Traffic_Detecion\data\test\test_traffic.mp4'
num_frames = 10
imgsz = 640
conf_thres = 0.20

models = {
    'yolo11s (pretrained)': 'yolo11s.pt',
    'yolo26s (pretrained)': 'yolo26s.pt',
    'yolo26n (pretrained)': 'yolo26n.pt',
    'best.pt (fine-tuned)': 'model/best.pt'
}

# Download pretrained models if not exists
for p in ['yolo11s.pt', 'yolo26s.pt', 'yolo26n.pt']:
    if not os.path.exists(p):
        try:
            YOLO(p)
        except:
            pass

# Extract frames
cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

frames = []
for idx in frame_indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, frame = cap.read()
    if ret:
        frames.append((idx, frame))
cap.release()

results_summary = {}

for name, path in models.items():
    if not os.path.exists(path):
        print(f"Skipping {name}, file not found: {path}")
        continue
        
    print(f'\nEvaluating {name}...')
    try:
        model = YOLO(path)
    except Exception as e:
        print(f"Error loading {path}: {e}")
        continue
    
    total_counts = {'car': 0, 'person': 0, 'motorcycle': 0, 'bicycle': 0, 'bus': 0, 'truck': 0}
    
    for idx, frame in frames:
        results = model(frame, imgsz=imgsz, conf=conf_thres, verbose=False)
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names.get(cls_id, 'unknown')
            
            if cls_name in total_counts:
                total_counts[cls_name] += 1
                
    # Remap bus/truck to car for COCO models
    car_star = total_counts['car'] + total_counts['bus'] + total_counts['truck']
    results_summary[name] = {
        'Car*': car_star,
        'Person': total_counts['person'],
        'Motorcycle': total_counts['motorcycle'],
        'Bicycle': total_counts['bicycle'],
        'Total': car_star + total_counts['person'] + total_counts['motorcycle'] + total_counts['bicycle']
    }

print('\n' + '='*60)
print(f'| {"Model":<22} | {"Car*":<5} | {"Person":<7} | {"Motor":<7} | {"Bike":<5} | {"Total":<5} |')
print('-'*60)
for name, counts in results_summary.items():
    print(f'| {name:<22} | {counts["Car*"]:<5} | {counts["Person"]:<7} | {counts["Motorcycle"]:<7} | {counts["Bicycle"]:<5} | {counts["Total"]:<5} |')
print('='*60)
