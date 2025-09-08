import cv2

# CAMERA PARAMETERS
CAMERA_FOCUS = 420.0
CAMERA_INDEX = 0
RESOLUTION = (640, 480)

cap = cv2.VideoCapture(CAMERA_INDEX)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUTION[0])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION[1])
cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
cap.set(cv2.CAP_PROP_FOCUS, CAMERA_FOCUS)

if not cap.isOpened():
        raise Exception("Video source Failed to open")
print("Video Size: %d x %d  @ %d  fps  focus: %d" % (
    cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
    cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FOCUS)))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame is None:
        raise Exception("camera not connected")
    
    cv2.imshow('camera view', frame)
    key=cv2.waitKey(1)
    if key==27 or key==ord('q'):
        print("User quit")
        break

cv2.destroyAllWindows()