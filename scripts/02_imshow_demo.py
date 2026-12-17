"""
Video 2 (son bölüm): matplotlib imshow ile OpenCV imshow farkı.

Çalıştırma (repo kök klasöründen):
    python scripts/02_imshow_demo.py
"""
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

# Türkçe karakterli yollarda sorun çıkmasın diye repo klasörüne geçip göreli yol kullanıyoruz
os.chdir(Path(__file__).resolve().parent.parent)
IMG = Path("images")
board = cv2.imread(str(IMG / "color_checkerboard.png"))
logo = cv2.imread(str(IMG / "logo.png"))

# 1) matplotlib: pencereyi kapatınca devam eder
plt.imshow(board[:, :, ::-1])
plt.title("matplotlib imshow — pencereyi kapat")
plt.show()

# 2) OpenCV: 8 saniye göster
win = "OpenCV imshow"
cv2.namedWindow(win)
cv2.imshow(win, board)
cv2.waitKey(8000)

# 3) Başka bir görüntü, yine 8 saniye
cv2.imshow(win, logo)
cv2.waitKey(8000)

# 4) waitKey(0): bir tuşa basılana kadar bekler
cv2.imshow(win, board)
cv2.waitKey(0)

# 5) Döngü: yalnızca 'q' ile çıkılır
while True:
    cv2.imshow(win, logo)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cv2.destroyAllWindows()
