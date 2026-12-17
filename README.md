# OpenCV Training

OpenCV.org'un **"Getting Started with OpenCV"** video serisini (15 video) izlerken hazırladığım uygulama notebook'ları.
Her notebook bir ya da iki videonun konusunu kendi örneklerimle uyguluyor; açıklamalar Türkçe.

## İçerik

| # | Notebook / betik | Video | Konular |
|---|---|---|---|
| 01 | `notebooks/01_image_basics.ipynb` | 2 | `imread`/`imwrite`, numpy temsili, gri/renkli, **BGR–RGB**, `split`/`merge`, HSV |
| 02 | `notebooks/02_image_manipulation.ipynb` | 3 | Piksel erişimi, kırpma, `resize` (3 yöntem), `flip` |
| 03 | `notebooks/03_image_annotation.ipynb` | 4 | `line`, `circle`, `rectangle`, `putText` |
| 04 | `notebooks/04_image_enhancement.ipynb` | 5 | Parlaklık/kontrast (taşma sorunu), `threshold`, `adaptiveThreshold`, bitwise, maskeleme |
| 05 | `notebooks/05_video_read_write.ipynb` | 6–7 | `VideoCapture`, `VideoWriter` (MJPG ve XVID FourCC, 10 FPS, kare boyutu) |
| 06 | `notebooks/06_filters_edges_features.ipynb` | 8 | `blur`, `Canny` (histerezis), `goodFeaturesToTrack` parametreleri |
| 07 | `notebooks/07_image_alignment.ipynb` | 9 | ORB, Hamming eşleştirme, homografi (RANSAC), `warpPerspective` |
| 08 | `notebooks/08_panorama.ipynb` | 10 | `Stitcher` |
| 09 | `notebooks/09_hdr.ipynb` | 11 | `AlignMTB`, Debevec kalibrasyon/birleştirme, ton eşleme (Drago, Reinhard, Mantiuk) |
| 10 | `notebooks/10_object_tracking.ipynb` | 12 | KCF, CSRT, MIL takipçileri, sonuçları videoya yazma |
| 11 | `notebooks/11_face_detection_dnn.ipynb` | 13 | OpenCV DNN + Caffe SSD ile yüz tespiti |
| 12 | `notebooks/12_object_detection_ssd.ipynb` | 14 | TensorFlow SSD MobileNet V2 (COCO) ile nesne tespiti |
| 13 | `notebooks/13_pose_estimation.ipynb` | 15 | OpenPose (MPI) ile poz tahmini |

Kamera gerektiren ya da ayrı pencere açan örnekler `scripts/` klasöründe:

| Betik | Video | Açıklama |
|---|---|---|
| `scripts/02_imshow_demo.py` | 2 | matplotlib ve OpenCV `imshow` farkı, `waitKey` |
| `scripts/03_camera_preview.py` | 6 | Kameradan canlı görüntü (Esc ile çıkış) |
| `scripts/04_camera_filters.py` | 8 | Canlı filtreler: **P** önizleme, **B** blur, **F** köşe, **C** Canny |
| `scripts/05_camera_face_detection.py` | 13 | Kamerada canlı yüz tespiti |

## Kurulum

```bash
git clone <repo-linki>
cd opencv-training
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python setup_data.py        # örnek görüntü ve videoları images/ ve videos/ içine üretir
python download_models.py   # derin öğrenme modelleri (11–13. notebook'lar için)
jupyter notebook            # notebooks/ klasöründen çalıştır
```

> **OpenCV sürümü:** OpenCV 5'te `cv2.dnn.readNetFromCaffe` kaldırıldı, bu yüzden `requirements.txt` 4.x sürümünü kullanıyor.
> Bazı takipçiler (MOSSE, MedianFlow) `cv2.legacy` altında; 10. notebook hangisi varsa onu kullanıyor.

## Veri

- `images/` ve `videos/` içindeki dosyalar `setup_data.py` ile üretilir: bir kısmı scikit-image'ın açık lisanslı örnek görselleri,
  bir kısmı (dama tahtaları, logo, doldurulmuş form fotoğrafı, panorama parçaları, takip videosu) sentetik.
- HDR pozlama serisi (`img_0.033.jpg` … `img_15.jpg`) videodaki St. Louis Old Courthouse fotoğrafları ([LearnOpenCV](https://github.com/spmallick/learnopencv/tree/master/hdr)), 1000 piksel genişliğe küçültüldü.
- Kendi fotoğraflarınla denemek için `images/` klasörüne koyup notebook'taki dosya adını değiştirmen yeterli.
  13. notebook `images/person.jpg` varsa onu kullanır.

## Model dosyaları

`download_models.py` dosyaları `models/` klasörüne indirir (Git'e eklenmez):

| Model | Dosyalar | Kaynak |
|---|---|---|
| Yüz tespiti (Caffe, ~5 MB) | `deploy.prototxt`, `res10_300x300_ssd_iter_140000_fp16.caffemodel` | OpenCV GitHub |
| SSD MobileNet V2 COCO (TensorFlow) | `frozen_inference_graph.pb`, `ssd_mobilenet_v2_coco_2018_03_29.pbtxt`, `coco_class_labels.txt` | TensorFlow Model Zoo, OpenCV GitHub |
| OpenPose MPI (Caffe, ~200 MB) | `pose_deploy_linevec_faster_4_stages.prototxt`, `pose_iter_160000.caffemodel` | CMU OpenPose GitHub, Hugging Face kopyası |

CMU'nun eski model sunucusu kapandığı için OpenPose ağırlıkları Hugging Face'teki bir kopyadan indiriliyor.

## Videolardan öne çıkan notlar

- OpenCV renkli görüntüyü **BGR** tutar; matplotlib ile gösterirken RGB'ye çevir.
- Dizi indeksleme `img[satır, sütun]`, ama `resize` ve çizim fonksiyonları `(x, y)` / `(genişlik, yükseklik)` ister.
- `uint8` ile çarpma yaparken 255'i aşan değerler taşar; önce `np.clip`.
- Tek bir global eşik eşit olmayan aydınlatmada işe yaramaz → `adaptiveThreshold`.
- `VideoWriter`'a verilen kare boyutu yazılan karelerle birebir aynı olmalı.
- Hizalama akışı: anahtar nokta → eşleştirme → homografi (RANSAC) → bükme.
- OpenCV ile ağ eğitilemez, yalnızca çıkarım yapılır; `blobFromImage` ön işlemesi modelin eğitimiyle aynı olmalı
  (giriş boyutu, ortalama, ölçek, `swapRB`).

## Kaynak

- [OpenCV.org — Getting Started with OpenCV](https://opencv.org/) video serisi
- [OpenCV dokümantasyonu](https://docs.opencv.org/4.x/)
