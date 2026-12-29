# Güneş Paneli Arıza ve Durum Tespiti Projesi

Bu proje, güneş panellerine ait görüntüler üzerinden panel durumunu ve olası arıza/kirlenme türlerini (**6 sınıf**) sınıflandırmak için hazırlanmış uçtan uca bir derin öğrenme (`Baseline CNN`) uygulaması sunar.

---

## 1. Proje Klasör Yapısı

```text
proje görüntü/
├── Veri Seti/                     # Git'e dahil edilmez (Kaggle'dan indirilir)
│   ├── train/
│   │   ├── Bird-drop/
│   │   ├── Clean/
│   │   ├── Dusty/
│   │   ├── Electrical-damage/
│   │   ├── Physical-Damage/
│   │   └── Snow-Covered/
│   ├── val/
│   │   └── ... (aynı 6 sınıf)
│   └── test/
│       └── ... (aynı 6 sınıf)
├── gunes_paneli_projesi.ipynb     # Ana Jupyter Notebook (uçtan uca eğitim ve değerlendirme)
├── app.py                         # Streamlit web arayüzü (canlı tahmin ve geri bildirim)
├── baslat_streamlit.bat           # Windows için tek tıkla Streamlit başlatıcı
├── requirements.txt               # Python bağımlılıkları
├── cnn_egitim_grafikleri.png      # Eğitim/doğrulama doğruluk ve kayıp grafikleri
├── confusion_matrix.png           # Test seti karışıklık matrisi
├── ornek_tahminler.png            # Tüm sınıflardan karışık örnek tahminler
├── en_iyi_cnn_modeli.keras        # Eğitimde kaydedilen en iyi model (.gitignore içinde)
├── geri_bildirim/                 # Arayüzden kaydedilen düzeltmeler (.gitignore içinde)
└── README.md
```

---

## 2. Veri Seti Özeti ve Bağlama

**Veri Seti Kaynağı:** [PV Panel Defect Dataset (Kaggle)](https://www.kaggle.com/datasets/alicjalena/pv-panel-defect-dataset)

> Veri seti boyut nedeniyle repoya dahil edilmemiştir. Projeyi çalıştırmadan önce aşağıdaki adımları izleyin:

### Veri Setini Projeye Bağlama Adımları
1. Yukarıdaki Kaggle bağlantısından veri setini `.zip` olarak indirin ve arşivden çıkarın.
2. Proje ana klasörü içinde (notebook ile aynı dizinde) **`Veri Seti`** adında bir klasör oluşturun.
3. İndirdiğiniz klasörün içindeki `train/`, `val/` ve `test/` klasörlerini `Veri Seti/` içine kopyalayın (klasör adı büyük/küçük harf ve boşluk bakımından **`Veri Seti`** olmalıdır):
   ```text
   Veri Seti/
   ├── train/   (6 sınıf klasörü)
   ├── val/     (6 sınıf klasörü)
   └── test/    (6 sınıf klasörü)
   ```
4. Notebook içindeki `BASE_DIR = Path("Veri Seti")` satırı bu klasörü otomatik olarak bulur. Farklı bir konum veya klasör adı kullanırsanız notebook'un **2. bölümündeki** `BASE_DIR` yolunu güncellemeniz yeterlidir.

Veri seti `train`, `val` ve `test` olmak üzere 3 bölümden ve toplam **1.574** görüntüden oluşur (`.jpg`/`.JPG`, `.jpeg`, `.png`).

| Sınıf | Train | Val | Test | Toplam |
| :--- | :---: | :---: | :---: | :---: |
| `Bird-drop` (Kuş pisliği) | 177 | 104 | 17 | 298 |
| `Clean` (Temiz) | 169 | 102 | 18 | 289 |
| `Dusty` (Tozlu) | 162 | 97 | 16 | 275 |
| `Electrical-damage` (Elektriksel hasar) | 135 | 77 | 13 | 225 |
| `Physical-Damage` (Fiziksel hasar) | 132 | 78 | 15 | 225 |
| `Snow-Covered` (Kar kaplı) | 154 | 92 | 16 | 262 |
| **TOPLAM** | **929** | **550** | **95** | **1.574** |

> **Not:** Veri setindeki `train / val / test` oranı yaklaşık `%59 / %35 / %6` şeklindedir. Test seti 95 görüntüden (sınıf başına 13–18 örnek) oluştuğu için tekil tahminler sınıf bazlı oranları belirgin şekilde etkileyebilir.

---

## 3. Kurulum ve Gereksinimler

Projeyi çalıştırmak için Python **3.10+** önerilir. Temiz bir kurulum için Conda veya `venv` ortamı oluşturun:

```bash
# 1) (Önerilen) Conda ile yeni bir ortam oluşturup aktif edin
conda create -n gunes_paneli python=3.10 -y
conda activate gunes_paneli

# 2) Gerekli kütüphaneleri kurun
pip install -r requirements.txt
```

> **Alternatif (`venv`):** Conda kullanmıyorsanız `python -m venv .venv` ve Windows'ta `.venv\Scripts\activate` (macOS/Linux: `source .venv/bin/activate`) komutlarıyla sanal ortam açıp `pip install -r requirements.txt` komutunu çalıştırabilirsiniz.

> **Test edilen ortam:** Python `3.10.22`, `tensorflow 2.21.0`, `keras 3.12.4`, `numpy 2.2.6`, `pandas 2.3.3`, `matplotlib 3.10.9`, `seaborn 0.13.2`, `pillow 12.3.0`, `scikit-learn 1.7.2`, `streamlit 1.65.0`.

---

## 4. Nasıl Çalıştırılır? (Jupyter Notebook)

1. Terminali (Komut İstemi veya PowerShell) proje klasörü içinde açın.
2. Jupyter Notebook sunucusunu başlatın:
   ```bash
   jupyter notebook gunes_paneli_projesi.ipynb
   ```
3. Üst menüden **Kernel -> Run All** (veya **Run -> Run All Cells**) seçeneğini çalıştırın.
   - `en_iyi_cnn_modeli.keras` klasörde yoksa model sıfırdan eğitilir ve en iyi `val_loss` checkpoint'i kaydedilir.
   - Model zaten varsa otomatik olarak yüklenir; sıfırdan tekrar eğitmek için notebook'un 8. bölümündeki `FORCE_RETRAIN = True` ayarını kullanabilirsiniz.

---

## 5. Web Arayüzü Nasıl Çalıştırılır? (Streamlit)

Eğitilmiş `en_iyi_cnn_modeli.keras` modeli klasörde mevcutsa (yoksa önce yukarıdaki notebook'u bir kez çalıştırarak oluşturun), arayüzü iki şekilde başlatabilirsiniz:

### Yöntem A — Windows Başlatıcı (`baslat_streamlit.bat`) *(Önerilen)*
1. Proje klasöründeki **`baslat_streamlit.bat`** dosyasına çift tıklayın.
2. Başlatıcı sırasıyla şu Python ortamlarını otomatik olarak kontrol eder:
   - `%USERPROFILE%\anaconda3\envs\gunes_paneli\python.exe` *(önerilen ortam adı)*
   - `%USERPROFILE%\anaconda3\envs\my_env_1\python.exe`
   - İkisi de yoksa sistemdeki aktif `python` komutu
3. Açılan komut penceresi Streamlit sunucusunu başlatır ve tarayıcıda **`http://localhost:8501`** adresini açar. Kapatmak için komut penceresini kapatmanız yeterlidir.

### Yöntem B — Terminal Komutu
Ortamınızı aktif ettikten sonra proje klasöründe şu komutu çalıştırın:
```bash
conda activate gunes_paneli
streamlit run app.py
```

### Arayüz Özellikleri (`app.py`)
* **Canlı Analiz:** Kendi fotoğrafınızı yükleme veya `Veri Seti/test` klasöründen gerçek örnek seçme, anlık sınıf tahmini, 6 sınıf olasılık çubukları, önem rozeti ve bakım önerisi.
* **Hata Önleme ve Kalite Kontrolü:** Ayarlanabilir **düşük güven uyarı eşiği (%)**, **Test-Time Augmentation (TTA)** seçeneği ve karanlık/parlak/bulanık görseller için otomatik uyarı.
* **Geri Bildirim Havuzu:** Yanlış veya belirsiz tahminlerde doğru sınıfı bildirerek görüntüyü `geri_bildirim/<dogru_sinif>/` klasörüne ve `geri_bildirim/kayitlar.csv` dosyasına kaydetme (ileride yeniden eğitim için).
* **Model Performansı:** Gerçek test metrikleri (`%71.58` doğruluk, `0.7008` kayıp, `0.72` Macro F1), sınıf bazlı tablo ve 3 değerlendirme grafiği.
* **Son Analizler:** Oturumdaki tahminlerin filtreli tablosu (`Tümü / Düşük Güven / Düzeltilmiş`) ve CSV indirme desteği.

---

## 6. `gunes_paneli_projesi.ipynb` Bölümleri

1. **Kütüphanelerin İçe Aktarılması ve Cihaz Kontrolü:** Gerekli kütüphaneler yüklenir, `keras.utils.set_random_seed(42)` ayarlanır ve CPU/GPU bilgisi yazdırılır.
2. **Veri Seti Yollarının Tanımlanması ve Kontrolü:** `BASE_DIR = Path("Veri Seti")` üzerinden `train`, `val` ve `test` yolları doğrulanır.
3. **Görüntü Ön İşleme ve Veri Setinin Bağlanması:** `image_dataset_from_directory` ile görüntüler `224x224` boyutuna ve `BATCH_SIZE = 32` batch'lerine getirilir. Yalnızca eğitim setine `RandomFlip("horizontal")` ve `RandomRotation(15 / 360)` uygulanır; tüm setler `Rescaling(1.0 / 255.0)` ile `[0, 1]` aralığına ölçeklenir ve `prefetch(AUTOTUNE)` ile optimize edilir.
4. **Veri Seti Özeti ve Batch Doğrulama:** Sınıf bazlı görüntü sayıları tablo olarak gösterilir ve örnek batch tensör boyutları / piksel aralığı kontrol edilir.
5. **Sınıflardan Örnek Görüntülerin Görselleştirilmesi:** 6 sınıfın her birinden bir örnek 2x3 ızgara üzerinde çizdirilir.
6. **Sınıf Dağılımı ve Sınıf Ağırlıkları:** Veri artırmayı tetiklememek için etiketler `train_raw_ds` üzerinden okunur ve `sklearn.utils.class_weight.compute_class_weight("balanced", ...)` ile sınıf ağırlıkları hesaplanır.
7. **Baseline CNN Model Mimarisi:** 4 bloklu Evrişimli Sinir Ağı tanımlanır ve derlenir.
8. **Model Eğitimi veya Kayıtlı Modelin Yüklenmesi:** Kayıtlı `en_iyi_cnn_modeli.keras` varsa yüklenir; yoksa eğitim yapılır ve değerlendirme için diskteki en iyi checkpoint geri yüklenir.
9. **Eğitim ve Doğrulama Grafikleri:** Doğruluk ve kayıp eğrileri `cnn_egitim_grafikleri.png` olarak kaydedilir; kayıtlı model yüklendiyse mevcut grafik gösterilir.
10. **Test Seti Değerlendirmesi ve Karışıklık Matrisi:** Test kaybı/doğruluğu, `classification_report` ve `confusion_matrix.png` üretilir.
11. **Tüm Sınıflardan Örnek Tahminler:** `test_ds` sıralı (`shuffle=False`) olduğu için her sınıftan en az 1 örnek seçilerek toplam 9 karışık görüntü `ornek_tahminler.png` olarak kaydedilir.

---

## 7. Model Mimarisi ve Eğitim Sonuçları

### Seçilen Model Mimarisi (`baseline_cnn`)
* **Giriş Katmanı:** `224 x 224 x 3` (RGB)
* **Evrişim Blokları:** 4 adet blok (`32 → 64 → 128 → 256` filtre, `3x3 Conv2D(use_bias=False)` + `BatchNormalization(momentum=0.9)` + `ReLU` + `MaxPooling2D(2x2)`)
  * *Not:* Küçük eğitim setinde epoch başına yalnızca ~30 batch bulunduğundan `BatchNormalization` hareketli istatistiklerinin hızlı ve kararlı oturması için `momentum=0.9` kullanılmıştır.
* **Sınıflandırma Başlığı:** `GlobalAveragePooling2D` → `Dense(128, activation="relu")` → `Dropout(0.4)` → `Dense(6, activation="softmax")`
* **Toplam Parametre Sayısı:** `423.526` (`422.566` eğitilebilir, `960` eğitilemez)

### Hiperparametreler ve Eğitim Ayarları
| Parametre | Değer |
| :--- | :--- |
| **Optimizer** | `Adam(learning_rate=1e-3)` |
| **Kayıp Fonksiyonu** | `sparse_categorical_crossentropy` |
| **Değerlendirme Metriği** | `accuracy` |
| **Epoch Sayısı** | `30` |
| **Sınıf Dengesizliği** | `compute_class_weight("balanced")` |
| **ModelCheckpoint** | `monitor="val_loss"`, `save_best_only=True`, `mode="min"` |
| **EarlyStopping** | `monitor="val_loss"`, `patience=10`, `start_from_epoch=15`, `restore_best_weights=True` |
| **ReduceLROnPlateau** | `monitor="val_loss"`, `factor=0.5`, `patience=5`, `min_lr=1e-6` |

### Eğitim Özeti
* **Toplam Çalışan Epoch:** `30` (7. epoch sonrası öğrenme oranı `1e-3 → 5e-4` olarak düşürülmüştür.)
* **En İyi Checkpoint (Epoch 26):** `val_loss = 0.7091`, `val_accuracy = %73.27`
* **Eğitim İlerlemesi:** Eğitim doğruluğu `%41.2`'den `%77.7`'ye yükselmiş, eğitim kaybı `1.57`'den `0.63`'e düşmüştür. Doğrulama kaybı ise `1.67`'den `0.71` (Epoch 26) seviyesine inmiştir.

### Test Seti Sonuçları
* **Test Kaybı (Loss):** `0.7008`
* **Test Doğruluğu (Accuracy):** **`%71.58`** (95 görüntüde 68 doğru tahmin)

| Sınıf | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Bird-drop` | 0.59 | 0.76 | 0.67 | 17 |
| `Clean` | 0.61 | 0.61 | 0.61 | 18 |
| `Dusty` | 0.64 | 0.88 | 0.74 | 16 |
| `Electrical-damage` | 0.81 | 1.00 | 0.90 | 13 |
| `Physical-Damage` | 1.00 | 0.40 | 0.57 | 15 |
| `Snow-Covered` | 1.00 | 0.69 | 0.81 | 16 |
| **Accuracy** | | | **0.72** | **95** |
| Macro Avg | 0.78 | 0.72 | 0.72 | 95 |
| Weighted Avg | 0.77 | 0.72 | 0.71 | 95 |

> **Değerlendirme:** 6 sınıflı bir problemde rastgele tahmin olasılığı ~%16.7'dir. Sıfırdan eğitilen bu temel CNN, doğrulama (`%73.27`) ve test (`%71.58`) setlerinde birbirine oldukça yakın ve dengeli sonuçlar vermektedir (`macro F1: 0.72`). Model özellikle `Electrical-damage` (F1: `0.90`), `Snow-Covered` (F1: `0.81`) ve `Dusty` (F1: `0.74`) sınıflarında güçlüdür. En belirgin karışıklık, `Physical-Damage` örneklerinin bir kısmının `Bird-drop` olarak tahmin edilmesidir (`6/15` örnek).

---

## 8. Görselleştirmeler

### Eğitim ve Doğrulama Grafikleri
![Eğitim ve Doğrulama Grafikleri](cnn_egitim_grafikleri.png)

### Karışıklık Matrisi (Confusion Matrix)
![Confusion Matrix](confusion_matrix.png)

### Örnek Tahminler
![Örnek Tahminler](ornek_tahminler.png)

---

## 9. Gelecek Geliştirme Önerileri
* `train / val / test` oranını daha dengeli hale getirmek (ör. `%70 / %15 / %15`).
* Küçük veri setinde özellikle `Physical-Damage`, `Bird-drop` ve `Clean` ayrımını güçlendirmek için **Transfer Learning** (`MobileNetV2`, `EfficientNetB0` veya `ResNet50`) denemek.
* Hafif ek veri artırma teknikleri (`RandomZoom`, `RandomContrast`) ile genelleme performansını artırmak.

---

## Kullanılan Teknolojiler
* Python `3.10`
* TensorFlow / Keras
* NumPy, Pandas, Matplotlib, Seaborn, Pillow
* Scikit-learn
* Jupyter Notebook
* Streamlit
