"""
Video 6: Kameradan canlı görüntü alma.

Çalıştırma (repo kök klasöründen):
    python scripts/03_camera_preview.py        # varsayılan kamera (0)
    python scripts/03_camera_preview.py 1      # ikinci kamera
    python scripts/03_camera_preview.py videos/moving_object.mp4   # video dosyası
Çıkış: Esc
"""
import sys

import cv2

s = 0
if len(sys.argv) > 1:
    arg = sys.argv[1]
    s = int(arg) if arg.isdigit() else arg

source = cv2.VideoCapture(s)
win_name = "Camera Preview"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

while cv2.waitKey(1) != 27:  # 27 = Esc
    has_frame, frame = source.read()
    if not has_frame:
        break
    cv2.imshow(win_name, frame)

source.release()
cv2.destroyWindow(win_name)
