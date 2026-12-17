"""
Derin öğrenme notebook'ları (11, 12, 13) için model dosyalarını models/ klasörüne indirir.

Kullanım (repo kök klasöründen):
    python download_models.py            # hepsi
    python download_models.py face       # yalnızca yüz tespiti
    python download_models.py ssd pose   # seçilenler
"""
import sys
import tarfile
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parent / "models"
MODELS.mkdir(exist_ok=True)

FILES = {
    "face": [
        ("deploy.prototxt",
         "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"),
        ("res10_300x300_ssd_iter_140000_fp16.caffemodel",
         "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20180205_fp16/"
         "res10_300x300_ssd_iter_140000_fp16.caffemodel"),
    ],
    "ssd": [
        ("ssd_mobilenet_v2_coco_2018_03_29.pbtxt",
         "https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/dnn/"
         "ssd_mobilenet_v2_coco_2018_03_29.pbtxt"),
        ("ssd_mobilenet_v2_coco_2018_03_29.tar.gz",
         "http://download.tensorflow.org/models/object_detection/ssd_mobilenet_v2_coco_2018_03_29.tar.gz"),
    ],
    "pose": [
        ("pose_deploy_linevec_faster_4_stages.prototxt",
         "https://raw.githubusercontent.com/CMU-Perceptual-Computing-Lab/openpose/master/models/pose/mpi/"
         "pose_deploy_linevec_faster_4_stages.prototxt"),
        ("pose_iter_160000.caffemodel",
         "http://posefs1.perception.cs.cmu.edu/OpenPose/models/pose/mpi/pose_iter_160000.caffemodel"),
    ],
}

# TensorFlow COCO modelinin sınıf adları. Satır numarası = modelin döndürdüğü sınıf numarası.
# (COCO'nun 91 numarasından bazıları eğitimde kullanılmadı, ama numaralar boş bırakılmadan adlandırıldı.)
COCO_LABELS = [
    "unlabeled", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "street sign", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "hat", "backpack", "umbrella", "shoe",
    "eye glasses", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "plate",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "mirror", "dining table", "window", "desk", "toilet", "door", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "blender", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


def download(name, url):
    dest = MODELS / name
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  zaten var: {name}")
        return True
    print(f"  indiriliyor: {name}")
    try:
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as e:  # noqa: BLE001
        dest.unlink(missing_ok=True)
        print(f"  !! indirilemedi: {name}\n     {url}\n     Hata: {e}")
        return False


def main(groups):
    ok_all = True
    for g in groups:
        print(f"[{g}]")
        for name, url in FILES[g]:
            ok_all &= download(name, url)
        if g == "ssd":
            tar = MODELS / "ssd_mobilenet_v2_coco_2018_03_29.tar.gz"
            if tar.exists():
                with tarfile.open(tar) as t:
                    member = "ssd_mobilenet_v2_coco_2018_03_29/frozen_inference_graph.pb"
                    t.extract(member, MODELS)
                print("  çıkarıldı: frozen_inference_graph.pb")
            (MODELS / "coco_class_labels.txt").write_text("\n".join(COCO_LABELS))
            print("  yazıldı: coco_class_labels.txt")
    if not ok_all:
        print("\nBazı dosyalar indirilemedi. Bağlantı açık değilse README'deki 'Model dosyaları' bölümüne bak.")
    else:
        print("\nTamam.")


if __name__ == "__main__":
    chosen = sys.argv[1:] or list(FILES)
    unknown = [c for c in chosen if c not in FILES]
    if unknown:
        sys.exit(f"Bilinmeyen grup: {unknown}. Seçenekler: {list(FILES)}")
    main(chosen)
