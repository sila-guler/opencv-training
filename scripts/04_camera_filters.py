"""
Video 8: Kamera görüntüsüne canlı filtre uygulama.

Tuşlar:
    P  önizleme      B  bulanıklaştırma
    F  köşe tespiti  C  Canny kenar tespiti
    Q / Esc  çıkış

Çalıştırma (repo kök klasöründen):
    python scripts/04_camera_filters.py [kamera_no | video_dosyası]
"""
import sys

import cv2
import numpy as np

PREVIEW, BLUR, FEATURES, CANNY = 0, 1, 2, 3

feature_params = dict(maxCorners=500, qualityLevel=0.2, minDistance=15, blockSize=9)

s = 0
if len(sys.argv) > 1:
    arg = sys.argv[1]
    s = int(arg) if arg.isdigit() else arg

image_filter = PREVIEW
alive = True
win_name = "Camera Filters"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
source = cv2.VideoCapture(s)

while alive:
    has_frame, frame = source.read()
    if not has_frame:
        break
    frame = cv2.flip(frame, 1)

    if image_filter == PREVIEW:
        result = frame
    elif image_filter == CANNY:
        result = cv2.Canny(frame, 145, 150)
    elif image_filter == BLUR:
        result = cv2.blur(frame, (13, 13))
    elif image_filter == FEATURES:
        result = frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners = cv2.goodFeaturesToTrack(gray, **feature_params)
        if corners is not None:
            for x, y in np.float32(corners).reshape(-1, 2):
                cv2.circle(result, (int(x), int(y)), 10, (0, 255, 0), 1)

    cv2.imshow(win_name, result)

    key = cv2.waitKey(1)
    if key in (ord("Q"), ord("q"), 27):
        alive = False
    elif key in (ord("C"), ord("c")):
        image_filter = CANNY
    elif key in (ord("B"), ord("b")):
        image_filter = BLUR
    elif key in (ord("F"), ord("f")):
        image_filter = FEATURES
    elif key in (ord("P"), ord("p")):
        image_filter = PREVIEW

source.release()
cv2.destroyWindow(win_name)
