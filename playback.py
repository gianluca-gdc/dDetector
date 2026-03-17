import json
import pygame
import cv2
import numpy as np
import pygame._sdl2
from PIL import Image

pygame.init()
screen = pygame.display.set_mode((0, 0), pygame.NOFRAME)
screenWidth, screenHeight = screen.get_size()
pygame.display.set_caption("PlayBack")
font = pygame.font.SysFont("Arial", 16)
frameFont = pygame.font.SysFont("Arial", 24)
running = True
def load_sprite(path, scale = 0.65):
    img = Image.open(path).convert("RGBA")
    new_size = (int(img.width * scale), int(img.height * scale))
    img = img.resize(new_size, Image.NEAREST)
    return pygame.image.fromstring(img.tobytes(), img.size, "RGBA")

def load_background(path):
    img = Image.open(path).convert("RGBA")
    target_width = screenWidth // 2
    scale = target_width / img.width
    new_size = (target_width, int(img.height * scale))
    img = img.resize(new_size, Image.NEAREST)
    return pygame.image.fromstring(img.tobytes(), img.size, "RGBA")


with open("detection_data.json", "r") as json_file:
    detectionData = json.load(json_file)
video_path = "/Users/gianluca/Downloads/dashcam.mp4"
capture = cv2.VideoCapture(video_path)

carFile = "/Users/gianluca/Documents/dDetector/assets/Car1.png"
car2File = "/Users/gianluca/Documents/dDetector/assets/Car2.png"
car3File = "/Users/gianluca/Documents/dDetector/assets/Car3.png"
personFile = "/Users/gianluca/Documents/dDetector/assets/Person1.png"
truckFile = "/Users/gianluca/Documents/dDetector/assets/Truck.png"
roadPath = "/Users/gianluca/Documents/dDetector/assets/fourLaneRoad.png"


fps = capture.get(cv2.CAP_PROP_FPS)
videoDisplayWidth = screenWidth // 2
videoDisplayHeight = int(videoDisplayWidth * 9/16)
scaleX = videoDisplayWidth / 2560
scaleY = videoDisplayHeight / 1440
videoY = (screenHeight - videoDisplayHeight) // 2
radarCenterX = screenWidth // 2 + screenWidth // 4
height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
clock = pygame.time.Clock()
frame_number = 0
carSprite = load_sprite(carFile)
car2Sprite = load_sprite(car2File)
car3Sprite = load_sprite(car3File)

carX = radarCenterX - carSprite.get_width() // 2 + 65
carY = screenHeight - carSprite.get_height() - 20

backgroundImg = load_background(roadPath)

radarLeft = screenWidth // 2
radarWidth = screenWidth // 2
radarHeight = screenHeight
radarTop = 50
radarBottom = carY


# x -168 to 316  325-478  484-635, 644-793
lane1 = (radarLeft + 168, radarLeft + 316)
lane2 = (radarLeft + 325, radarLeft + 478)
lane3 = (radarLeft + 484, radarLeft + 635)
lane4 = (radarLeft + 644, radarLeft + 793)

def determine_lane(cx, objY):
    # How far up the radar are we? 0 = bottom (close), 1 = top (far)
    perspective = 1 - (objY - radarTop) / (radarBottom - radarTop)
    
    # At bottom, lanes spread full radar width. At top, squeezed to center
    spread = 0.4 + perspective * 0.8  # goes from 0.2 at top to 1.0 at bottom
    
    half = radarWidth * spread * 0.5
    laneWidth = half * 2 / 4
    
    centerX = screenWidth // 2 + radarWidth // 2  # true center of radar panel  # your car center
    
    if cx < 640:
        return int(centerX - half + laneWidth * 0.5)
    elif cx < 1280:
        return int(centerX - half + laneWidth * 1.5)
    elif cx < 1920:
        return int(centerX - half + laneWidth * 2.5)
    else:
        return int(centerX - half + laneWidth * 3.5)

scrollY = 0
scrollSpeed = 3


trackHistory = {}
oncomingIds = set()
passedIds = set()
depthHistory = {}
placedPositions = []
oncomingThreshold = 15  # width growth per frame that suggests oncoming

#pedestrianSprite = load_sprite(personFile, 0, 0)
#truckSprite = load_sprite(truckFile, 0, 0)
while running:
    screen.fill((0, 0, 0))
    frameLabel = frameFont.render(f"Frame: {frame_number}", True, (255, 255, 255))
    screen.blit(backgroundImg, (screenWidth // 2, scrollY))
    screen.blit(backgroundImg, (screenWidth // 2, scrollY - backgroundImg.get_height()))
    scrollY += scrollSpeed
    
    if scrollY >= backgroundImg.get_height():
        scrollY = 0    
    screen.blit(frameLabel, (10, 10))
    ret, frame = capture.read()
    if ret == False:
        break
    frame = cv2.resize(frame, (videoDisplayWidth,videoDisplayHeight))
    
    for obj in detectionData.get(str(frame_number)):
        if obj["label"] == 2:
            tid = obj["tracking_id"]
            if tid in passedIds:
                continue
            currentWidth = obj["width"]

            if tid in trackHistory:
                widthDelta = currentWidth - trackHistory[tid]
            else:
                widthDelta = 0
            if tid not in oncomingIds and tid not in passedIds:
                if obj["cx"] < 1280 and widthDelta > oncomingThreshold:
                    oncomingIds.add(tid)
            isOncoming = tid in oncomingIds
            trackHistory[tid] = currentWidth
            
            
            x1 = int((obj["cx"] - obj["width"] / 2) * scaleX)
            y1 = int((obj["cy"] - obj["height"] / 2) * scaleY)
            x2 = int((obj["cx"] + obj["width"] / 2) * scaleX)
            y2 = int((obj["cy"] + obj["height"] / 2) * scaleY)
            
            # Normalize box size - larger box means closer (lower on radar)
            max_box_size = 600
            center_distance = abs(obj["cx"] - 1280) / 1280  # 0 = center, 1 = edge
            corrected_width = obj["width"] * (1 - center_distance * 0.2)  # reduce size for edge objects

            depth = min(corrected_width / max_box_size, 1.0)
            depth = depth ** 0.5

            cy_min = 700
            cy_max = 1440
            cy_normalized = max(0, min(1, (obj["cy"] - cy_min) / (cy_max - cy_min)))
            depth = depth * 0.7 + (1 - cy_normalized) * 0.3

            if tid in depthHistory:
                prevDepth = depthHistory[tid]
                if isOncoming:
                    depth = max(depth, prevDepth)
                else:
                    depth = depthHistory[tid] * 0.7 + depth * 0.3
            depthHistory[tid] = depth
            
            offset_x = (obj["cx"] - 1280) / 1280  # -1 to 1
            diagonal_factor = 1 - abs(offset_x) * 0.3  # side cars get pushed up slightly
            trackHistory[tid] = currentWidth
            
            if isOncoming:
                objY = radarTop + int(depth * diagonal_factor * (screenHeight - radarTop))
            else:
                objY = radarTop + int(depth * diagonal_factor * (radarBottom - radarTop))
            if isOncoming and objY > screenHeight * 0.85:
                oncomingIds.discard(tid)
                passedIds.add(tid)
                depthHistory.pop(tid, None)
                trackHistory.pop(tid, None)
                continue


            # X based on horizontal position relative to frame center
            
            objX = radarCenterX + int(offset_x * radarWidth * 0.3) - car2Sprite.get_width() // 2 - car2Sprite.get_width() // 2 + 65
            # collision resolution
            spriteToUse = car3Sprite if isOncoming else car2Sprite

            
            objX = determine_lane(obj["cx"],objY)
            screen.blit(spriteToUse, (objX, objY))
            label = font.render(f"ID: {obj['tracking_id']}", True, (255, 255, 255))
            screen.blit(label, (objX, objY - 20))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 1) 
            cv2.putText(frame, f"ID: {obj['tracking_id']}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)          
    
    
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = frame.swapaxes(0,1)
    frame_surface = pygame.surfarray.make_surface(frame)
    screen.blit(frame_surface, (0, videoY))
    screen.blit(carSprite, (carX, carY))
    pygame.display.flip()


    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
    frame_number += 1
    clock.tick(fps)

pygame.quit()
