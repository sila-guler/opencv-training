"""
Notebook'larda kullanılan örnek görüntüleri ve videoları üretir.

Görüntülerin bir kısmı scikit-image ile gelen açık lisanslı örnek görsellerden,
bir kısmı ise burada sentetik olarak üretilir. İnternet bağlantısı gerekmez.

Kullanım (repo kök klasöründen):
    python setup_data.py
"""
import os
from pathlib import Path

import cv2
import numpy as np
from skimage import data

# OpenCV, Windows'ta Türkçe karakter (ör. "Sıla") içeren tam yollarda dosya yazamayabiliyor.
# Bu yüzden repo klasörüne geçip göreli yollar kullanıyoruz.
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
IMG = Path("images")
VID = Path("videos")
IMG.mkdir(exist_ok=True)
VID.mkdir(exist_ok=True)

rng = np.random.default_rng(42)


def save(name, img):
    cv2.imwrite(str(IMG / name), img)
    print("  images/" + name, img.shape)


def rgb2bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- 1) Temeller
print("Temel görüntüler")
# 18x18 siyah-beyaz dama tahtası (3x3 kare, her kare 6 piksel)
board = np.kron((np.indices((3, 3)).sum(0) % 2) * 255, np.ones((6, 6))).astype(np.uint8)
save("checkerboard_18x18.png", board)
save("checkerboard_84x84.png", cv2.resize(board, (84, 84), interpolation=cv2.INTER_NEAREST))

# Ara gri tonlar içeren "bulanık" dama tahtası
fuzzy = cv2.GaussianBlur(board.astype(np.float32), (5, 5), 1.5)
save("checkerboard_fuzzy_18x18.png", np.clip(fuzzy, 0, 255).astype(np.uint8))

# Renkli dama tahtası
colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)]
cboard = np.zeros((600, 600, 3), np.uint8)
for r in range(6):
    for c in range(6):
        cboard[r * 100:(r + 1) * 100, c * 100:(c + 1) * 100] = colors[(r + c) % len(colors)]
save("color_checkerboard.png", cboard)

# Kırmızı zemin üzerinde beyaz yazılı logo (renk kanalları ve maskeleme için)
logo = np.full((700, 700, 3), (40, 30, 200), np.uint8)  # BGR: kırmızı
cv2.putText(logo, "Open", (70, 330), cv2.FONT_HERSHEY_TRIPLEX, 5.5, (255, 255, 255), 28, cv2.LINE_AA)
cv2.putText(logo, "CV", (180, 560), cv2.FONT_HERSHEY_TRIPLEX, 7, (255, 255, 255), 34, cv2.LINE_AA)
save("logo.png", logo)

# Gerçek fotoğraflar (scikit-image örnekleri)
save("coffee.jpg", rgb2bgr(data.coffee()))
save("astronaut.jpg", rgb2bgr(data.astronaut()))
save("rocket.jpg", rgb2bgr(data.rocket()))
save("chelsea.jpg", rgb2bgr(data.chelsea()))
save("camera.png", data.camera())

# ------------------------------------------------- 2) Eşikleme ve bitsel işlem
print("Eşikleme ve bitsel işlem görüntüleri")
# Eşit olmayan aydınlatmalı metin sayfası (nota kâğıdı örneğinin yerine)
page = data.page()
page = cv2.resize(page, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
save("uneven_page.png", page)

rect = np.zeros((200, 500), np.uint8)
cv2.rectangle(rect, (0, 0), (250, 200), 255, -1)
save("rectangle.png", rect)
circ = np.zeros((200, 500), np.uint8)
cv2.circle(circ, (250, 100), 100, 255, -1)
save("circle.png", circ)

# ------------------------------------------------------------ 3) Hizalama
print("Hizalama (form) görüntüleri")
form = np.full((1000, 750, 3), 255, np.uint8)
cv2.putText(form, "BASVURU FORMU", (150, 80), cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 0, 0), 2, cv2.LINE_AA)
labels = ["Ad", "Soyad", "Bolum", "Telefon", "E-posta", "Adres"]
for i, lab in enumerate(labels):
    y = 170 + i * 90
    cv2.putText(form, lab + ":", (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.rectangle(form, (250, y - 35), (690, y + 15), (0, 0, 0), 2)
# Dokulu birkaç küçük resim (özellik bulmayı kolaylaştırır)
form[720:900, 60:330] = cv2.resize(rgb2bgr(data.chelsea()), (270, 180))
form[720:900, 420:690] = cv2.resize(rgb2bgr(data.rocket()), (270, 180))
save("form_template.png", form)

# Formu doldur, masaya koy ve açılı fotoğrafla
filled = form.copy()
for i, txt in enumerate(["Sila", "Guler", "Bilgisayar Muh.", "0555 000 00 00", "sila@ornek.com", "Sakarya"]):
    cv2.putText(filled, txt, (265, 170 + i * 90), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.0, (120, 40, 10), 2, cv2.LINE_AA)
table = np.tile(np.linspace(60, 140, 1400, dtype=np.float32), (1100, 1))
table = cv2.merge([table * 0.6, table * 0.8, table]).astype(np.uint8)  # ahşap tonlu masa
src = np.float32([[0, 0], [749, 0], [749, 999], [0, 999]])
dst = np.float32([[380, 80], [1080, 190], [1000, 1040], [230, 900]])
H = cv2.getPerspectiveTransform(src, dst)
warped = cv2.warpPerspective(filled, H, (1400, 1100))
mask = cv2.warpPerspective(np.full((1000, 750), 255, np.uint8), H, (1400, 1100))
photo = table.copy()
photo[mask > 0] = warped[mask > 0]
light = np.tile(np.linspace(1.0, 0.75, 1400, dtype=np.float32), (1100, 1))[..., None]
photo = np.clip(photo * light + rng.normal(0, 3, photo.shape), 0, 255).astype(np.uint8)
save("form_photo.jpg", photo)

# ------------------------------------------------------------ 4) Panorama
print("Panorama görüntüleri")
wide = rgb2bgr(data.hubble_deep_field())  # 872x1000, çok dokulu
wide = cv2.resize(wide, (1500, 600))
for i, x in enumerate([0, 450, 900]):
    part = wide[:, x:x + 600].copy()
    save(f"pano_{i + 1}.jpg", part)

# --------------------------------------------------------------- 5) HDR
print("HDR pozlama serisi")
scene = cv2.resize(data.coffee(), (600, 400)).astype(np.float32) / 255.0
radiance = scene ** 2.2
# Sahneye çok parlak bir "pencere" ve karanlık bir köşe ekle -> geniş dinamik aralık
radiance[40:160, 380:560] *= 40.0
radiance[260:, :200] *= 0.05
times = np.array([1 / 30.0, 0.25, 2.5, 15.0], dtype=np.float32)
for t in times:
    exposed = np.clip(radiance * t * 2.0, 0, 1) ** (1 / 2.2)  # kamera tepkisi (gamma)
    img = (exposed * 255).astype(np.uint8)
    name = f"hdr_{t:.4f}s.jpg".replace(".", "_", 1)
    save(name, rgb2bgr(img))
np.savetxt(IMG / "hdr_times.txt", times)

# --------------------------------------------------------------- 6) Video
print("Takip videosu")
bg = cv2.resize(rgb2bgr(data.coffee()), (960, 540))
obj = cv2.resize(rgb2bgr(data.chelsea())[40:260, 120:340], (120, 120))
writer = cv2.VideoWriter(str(VID / "moving_object.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (960, 540))
n = 150
for k in range(n):
    t = k / (n - 1)
    size = int(120 - 50 * t)  # nesne uzaklaşıp küçülüyor
    x = int(60 + 700 * t)
    y = int(320 - 220 * np.sin(np.pi * t))
    frame = bg.copy()
    frame[y:y + size, x:x + size] = cv2.resize(obj, (size, size))
    frame = cv2.convertScaleAbs(frame, alpha=1.0 - 0.3 * t, beta=0)  # ışık değişimi
    writer.write(frame)
writer.release()
print("  videos/moving_object.mp4 (960x540, 150 kare)")
print("Tamam.")
