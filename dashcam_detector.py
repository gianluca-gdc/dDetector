import cv2
from ultralytics import YOLO
import json
from datetime import timedelta
import math
import torch
import torchvision.transforms as transforms

CAR_COLORS = {
    "white": (255, 255, 255),
    "black": (0, 0, 0),
    "silver": (192, 192, 192),
    "red": (188, 0, 0),
    "blue": (0, 0, 188),
    "yellow": (255, 255, 0),
    "green": (0, 128, 0),
    "orange": (255, 140, 0),
    "brown": (139, 69, 19),
}
def get_nearest_color(rgb):
    closest = None
    for color in CAR_COLORS:
        distance = math.sqrt((CAR_COLORS[color][0] - rgb[0] )**2 + (CAR_COLORS[color][1] - rgb[1])**2 + (CAR_COLORS[color][2] - rgb[2])**2)
        if closest is None or distance < closest[1]:
            closest = (color, distance)
    return closest[0]




videoPath = "/Users/gianluca/Downloads/dashcam.mp4"
capture = cv2.VideoCapture(videoPath)

fps = capture.get(cv2.CAP_PROP_FPS)
width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
model = YOLO("yolov8n.pt")
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.eval()

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform
detectionData = dict()
frameNumber = 0
print("Video opened:", capture.isOpened())
print("FPS:", fps)
while capture.isOpened():
    
    ret, frame = capture.read()
    if ret == False:
        break
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(img_rgb)
    with torch.no_grad():
        depth_map = midas(input_batch)
        depth_map = torch.nn.functional.interpolate(
        depth_map.unsqueeze(1),
        size=frame.shape[:2],
        mode="bicubic",
        align_corners=False,
        ).squeeze(1).squeeze(0)
    depth_map = depth_map.numpy()
    results = model.track(frame, verbose = False, persist= True)
    classes = results[0].boxes.cls
    confidence = results[0].boxes.conf
    trackingId = results[0].boxes.id
    objectWidth = results[0].boxes.xywh[:, 2]
    objectHeight = results[0].boxes.xywh[:, 3] 
    objectList = list()
    positions = results[0].boxes.xywh
    for i in range(len(classes)):
        if (classes[i] == 2 or classes[i] == 7) and confidence[i] > 0.5:
            x1 = float(positions[i][0].item() - objectWidth[i].item()/2)
            y1 = float(positions[i][1].item() - objectHeight[i].item()/2)
            x2 = float(positions[i][0].item() + objectWidth[i].item()/2)
            y2 = float(positions[i][1].item() + objectHeight[i].item()/2)
            cropped = frame[int(y1):int(y2), int(x1):int(x2)]
            if cropped.size == 0:
                objectColor = None
            else:
                avg_color = cropped.mean(axis=(0,1))
                objectColorVals = [int(avg_color[2]), int(avg_color[1]), int(avg_color[0])]
                objectColor = get_nearest_color(objectColorVals)
            depthValue = float(depth_map[int(positions[i][1].item())][int(positions[i][0].item())])
            objectList.append({"label": int(classes[i]), "tracking_id": int(trackingId[i].item()) if trackingId is not None else None, "confidence": float(confidence[i].item()),
                         "cx": float(positions[i][0].item()), "cy": float(positions[i][1].item()), "width": float(objectWidth[i].item()),
                           "height": float(objectHeight[i].item()), "color": objectColor, "depth": depthValue})
    detectionData[frameNumber] = objectList        
    #cv2.imshow("capture",frame)
    """if cv2.waitKey(int(1000/fps)) & 0xFF == ord('q'):
        break"""
    if frameNumber % 100 == 0:
        print(f"Processed frame {frameNumber}")
    frameNumber += 1
    
with open("detection_data.json", "w") as json_file:
    json.dump(detectionData, json_file, indent=4)
    



#output = cv2.VideoWriter