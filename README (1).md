# MelanomAI — Jetson Orin Nano TensorRT Melanom Sınıflandırma Sistemi

End-to-end melanom sınıflandırma sistemi: **PyTorch Eğitimi → TensorRT FP16 → FastAPI → Flutter**

---

## 📁 Proje Yapısı

```
melanom_sistemi/
├── phase1_training/
│   ├── train.py              # EfficientNet-B0 eğitimi + ONNX export
│   └── requirements.txt
├── phase2_jetson/
│   ├── api.py                # FastAPI + TensorRT InferenceEngine
│   ├── convert_trt.py        # ONNX → TensorRT dönüşümü
│   └── requirements.txt
└── phase3_flutter/
    ├── lib/
    │   ├── main.dart
    │   ├── screens/home_screen.dart
    │   ├── services/prediction_service.dart
    │   └── widgets/result_card.dart
    ├── android/app/src/main/AndroidManifest.xml
    └── pubspec.yaml
```

---

## 🚀 Kurulum Adımları

### Aşama 1: Model Eğitimi (PC/Server)

#### 1a. Veri Seti İndirme

```bash
cd phase1_training
pip install -r requirements.txt
```

**Yöntem A — isic-cli (Önerilen, kayıt gerektirmez):**
```bash
python download_dataset.py --method isic-cli --melanoma 2000 --benign 4000
```

**Yöntem B — REST API (Kayıt gerektirmez, yavaş ama güvenilir):**
```bash
python download_dataset.py --method rest --melanoma 2000 --benign 4000 --workers 16
```

**Yöntem C — Kaggle (En büyük veri seti, ~33K görüntü):**
```bash
# 1. https://www.kaggle.com/settings → API → Create New Token
# 2. İndirilen kaggle.json'ı ~/.kaggle/ altına koy
# 3. chmod 600 ~/.kaggle/kaggle.json
python download_dataset.py --method kaggle
```

İndirme sonrası otomatik oluşan klasör yapısı:
```
data/
├── train/
│   ├── melanoma/    # ~1700 görüntü
│   └── benign/      # ~3400 görüntü
└── val/
    ├── melanoma/    # ~300 görüntü
    └── benign/      # ~600 görüntü
```

#### 1b. Model Eğitimi
```bash
# Eğitimi başlat
python train.py

# Çıktı: model.onnx, checkpoints/best_model.pth, training_history.json
```

**Hızlı komutlar:**
```bash
# Sadece 500 görüntüyle hızlı test
python download_dataset.py --melanoma 250 --benign 500

# İndirme sonrası bütünlük kontrolü
python download_dataset.py --verify

# Farklı klasöre indir
python download_dataset.py --output /mnt/ssd/melanom_data
```

---

### Aşama 2: Jetson Orin Nano Deployment

#### Ön Koşullar
- JetPack 6.x kurulu
- Python 3.10+
- TensorRT 8.6+ (JetPack ile gelir)

#### ONNX → TensorRT Dönüşümü
```bash
# model.onnx dosyasını Jetson'a kopyalayın
scp model.onnx jetson@192.168.1.50:~/melanom/

# SSH ile Jetson'a bağlanın
ssh jetson@192.168.1.50

cd ~/melanom

# Yöntem 1: trtexec (önerilen, JetPack ile gelir)
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16 --workspace=2048

# Yöntem 2: Python scripti
python3 convert_trt.py --onnx model.onnx --engine model.engine
```

#### API Başlatma
```bash
pip3 install -r requirements.txt

# FastAPI sunucusu
python3 api.py

# Servis olarak çalıştırmak için (systemd)
sudo nano /etc/systemd/system/melanom-api.service
# [içerik aşağıda]
```

**systemd servis dosyası:**
```ini
[Unit]
Description=Melanom API Service
After=network.target

[Service]
Type=simple
User=jetson
WorkingDirectory=/home/jetson/melanom
ExecStart=/usr/bin/python3 api.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable melanom-api
sudo systemctl start melanom-api
```

#### API Test
```bash
# Health check
curl http://localhost:8000/health

# Tahmin (dosya)
curl -X POST http://localhost:8000/predict \
  -F "file=@test_image.jpg"

# Beklenen yanıt:
# {
#   "class_name": "Melanoma",
#   "class_index": 1,
#   "confidence": 87.34,
#   "probabilities": {"Benign": 12.66, "Melanoma": 87.34},
#   "inference_ms": 12.4
# }
```

---

### Aşama 3: Flutter Mobil Uygulama

#### Konfigürasyon
`lib/screens/home_screen.dart` dosyasında Jetson IP'sini güncelleyin:
```dart
const String kApiBaseUrl = 'http://192.168.1.50:8000';  // ← Jetson IP'niz
```

#### Kurulum & Build
```bash
cd phase3_flutter
flutter pub get

# Android debug
flutter run

# Release APK
flutter build apk --release
```

---

## ⚡ Performans Beklentileri (Jetson Orin Nano)

| Format     | Hassasiyet | Tahmini Gecikme |
|------------|-----------|-----------------|
| PyTorch    | FP32      | ~80 ms          |
| ONNX RT    | FP32      | ~35 ms          |
| TensorRT   | FP16      | ~8–15 ms        |

---

## 🧠 Bellek Yönetimi (8GB)

- TensorRT buffer'ları tek seferlik tahsis edilir (`_allocate_buffers`)
- FastAPI `workers=1` (GPU belleği paylaşımı önlenir)
- Model FP16 ≈ ~2.5x bellek tasarrufu vs FP32
- Önerilen: `--workspace=2048` (2GB) TensorRT derleme workspace'i

---

## 🔧 Sorun Giderme

| Sorun | Çözüm |
|-------|-------|
| `TensorRT not found` | ONNX Runtime fallback otomatik devreye girer |
| `Connection refused` | Jetson IP'sini ve port 8000'i kontrol edin |
| `Engine load error` | `convert_trt.py` ile engine'i yeniden oluşturun |
| `Low accuracy` | Veri setini dengeleyin, epoch sayısını artırın |
| Flutter `cleartext` hatası | `AndroidManifest.xml`'de `usesCleartextTraffic=true` kontrolü |

---

## ⚠️ Yasal Uyarı

Bu sistem araştırma amaçlıdır. Tıbbi tanı için kullanılamaz.
Klinik kararlar için mutlaka lisanslı bir dermatologa başvurun.
