# Güneş Paneli Arıza ve Durum Tespiti Projesi

Bu proje, güneş panellerine ait görüntüler üzerinden panel durumunu ve olası arıza/kirlenme türlerini sınıflandırmak için hazırlanmış bir veri yükleme ve ön işleme başlangıç yapısı sunar.

---

## 1. Proje Klasör Yapısı

```text
proje görüntü/
├── Veri Seti/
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
├── gunes_paneli_projesi.ipynb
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

---

## 3. Kurulum ve Gereksinimler

Projeyi çalıştırmak için Python (**3.10+** önerilir) gereklidir. Temiz bir kurulum için sanal ortam veya Conda ortamı oluşturmanız önerilir:

```bash
# 1) (Önerilen) Conda ile yeni bir ortam oluşturup aktif edin
conda create -n gunes_paneli python=3.10 -y
conda activate gunes_paneli

# 2) Gerekli kütüphaneleri kurun
pip install tensorflow keras numpy pandas matplotlib seaborn pillow scikit-learn jupyter
```

> **Alternatif (`venv`):** Conda kullanmıyorsanız `python -m venv .venv` ve Windows'ta `.venv\Scripts\activate` (macOS/Linux: `source .venv/bin/activate`) komutlarıyla sanal ortam açıp aynı `pip install ...` komutunu çalıştırabilirsiniz.

> **Test edilen ortam:** Python `3.10.22`, `tensorflow 2.21.0`, `keras 3.12.4`, `numpy 2.2.6`, `pandas 2.3.3`, `matplotlib 3.10.9`, `seaborn 0.13.2`, `pillow 12.3.0`, `scikit-learn 1.7.2`. Sanal ortam/Conda kullanıyorsanız Jupyter Notebook'ta ilgili kernel'i seçin.

---

## 4. Nasıl Çalıştırılır? (Jupyter Notebook)

1. Terminali (Komut İstemi veya PowerShell) proje klasörü içinde açın.
2. Jupyter Notebook sunucusunu başlatın:
   ```bash
   jupyter notebook gunes_paneli_projesi.ipynb
   ```
3. Tarayıcıda açılan Jupyter arayüzünde üst menüden **Cell -> Run All** (veya **Run -> Run All Cells**) seçeneğini kullanarak tüm hücreleri sırasıyla çalıştırın.

---

## 5. `gunes_paneli_projesi.ipynb` İçeriği ve İşleyişi

Notebook 5 ana bölümden oluşur:

1. **Kütüphanelerin Import Edilmesi:**
   - Veri işleme ve görselleştirme (`numpy`, `pandas`, `matplotlib`, `seaborn`, `PIL`), derin öğrenme (`tensorflow`, `keras`) ve değerlendirme metrikleri (`sklearn.metrics`) yüklenir.
   - Tekrarlanabilirlik için `keras.utils.set_random_seed(42)` ayarlanır ve GPU/CPU cihaz bilgisi yazdırılır.
2. **Veri Seti Yollarının Tanımlanması ve Kontrolü:**
   - `BASE_DIR = Path("Veri Seti")` üzerinden `TRAIN_DIR`, `VAL_DIR` ve `TEST_DIR` yolları tanımlanır.
   - Klasörlerden biri eksikse `FileNotFoundError` vererek kullanıcıyı uyarır.
3. **Görüntü Ön İşleme ve Veri Setinin Bağlanması:**
   - `keras.utils.image_dataset_from_directory` ile görüntüler `224x224` boyutuna (`IMG_SIZE = 224`) getirilir ve `BATCH_SIZE = 32` olarak batch'lere bölünür.
   - Eğitim setine veri artırma (`RandomFlip("horizontal")`, `RandomRotation(15 / 360)`) uygulanır; doğrulama ve test setine uygulanmaz.
   - Tüm veri setleri `Rescaling(1.0 / 255.0)` ile `[0, 1]` aralığına ölçeklenir ve `prefetch(AUTOTUNE)` ile optimize edilir.
4. **Veri Seti Özeti ve Batch Doğrulama:**
   - `count_per_class` ve `summary_df` ile her sınıftaki görüntü sayısı tablo halinde gösterilir.
   - `train_ds`'den örnek bir batch çekilerek tensör boyutları (`(32, 224, 224, 3)`) ve piksel aralığı doğrulanır.
5. **Örnek Görüntülerin Görselleştirilmesi:**
   - 6 sınıfın her birinden birer örnek görüntü 2x3 ızgara üzerinde çizdirilerek veri bağlantısının doğru çalıştığı görsel olarak kontrol edilir.

---

6. **Model Mimarisi ve Eğitim Özeti (Commit 2)**

### Seçilen Model Mimarisi (`baseline_cnn`)
Güneş paneli kusur tespiti (6 sınıf) için sıfırdan tasarlanmış 4 bloklu bir Evrişimli Sinir Ağı (CNN) kullanılmıştır:
* **Giriş Katmanı:** `224 x 224 x 3` (RGB)
* **Evrişim Blokları:** 4 adet blok (`32 → 64 → 128 → 256` filtre, `3x3 Conv2D` + `BatchNormalization` + `ReLU` + `MaxPooling2D`)
* **Sınıflandırma Başlığı:** `GlobalAveragePooling2D` → `Dense(128, activation='relu')` → `Dropout(0.4)` → `Dense(6, activation='softmax')`

### Hiperparametreler ve Eğitim Ayarları
| Parametre | Değer |
| :--- | :--- |
| **Optimizer** | Adam (`learning_rate=0.0005`) |
| **Kayıp Fonksiyonu** | `sparse_categorical_crossentropy` |
| **Değerlendirme Metriği** | `accuracy` |
| **Epoch Sayısı** | 15 |
| **Sınıf Dengesizliği** | `compute_class_weight('balanced')` |
| **Callbacks** | `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint` |

### Eğitim Sonuçları Özeti
* **Eğitim Doğruluğu (Train Accuracy):** ~%66 seviyesinden başlayıp 15. epoch sonunda **~%83** seviyesine yükselmiştir.
* **Doğrulama Doğruluğu (Val Accuracy):** Dalgalı bir seyirle birlikte 15. epoch sonunda **~%75** seviyesine ulaşmıştır.
* **Kayıp (Loss):** Eğitim kaybı ~1.0'dan **~0.50**'ye inerken, doğrulama kaybı 4. ve 13. epoch civarında sıçramalar yaptıktan sonra **~0.77** seviyesinde tamamlanmıştır.

### Sınıf Bazlı Test Performans Raporu

| Sınıf | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Bird-drop | 0.00 | 0.00 | 0.00 | 17 |
| Clean | 0.00 | 0.00 | 0.00 | 18 |
| Dusty | 0.48 | 0.81 | 0.60 | 16 |
| Electrical-damage | 0.22 | 0.92 | 0.35 | 13 |
| Physical-Damage | 0.00 | 0.00 | 0.00 | 15 |
| Snow-Covered | 0.85 | 0.69 | 0.76 | 16 |
| **Accuracy** | | | **0.38** | **95** |
| Macro Avg | 0.26 | 0.40 | 0.29 | 95 |
| Weighted Avg | 0.25 | 0.38 | 0.28 | 95 |

> **Değerlendirme:** 6 sınıflı bir problemde rastgele tahmin olasılığı ~%16.7'dir. Model görsel olarak belirgin olan `Snow-Covered` (F1: 0.76) ve `Dusty` (F1: 0.60) sınıflarında güçlü sonuç verirken, `Bird-drop`, `Clean` ve `Physical-Damage` sınıflarını `Electrical-damage` / `Dusty` sınıflarına yönlendirmiştir. Bu sonuç, küçük veri setinde sıfırdan eğitilen temel bir CNN mimarisinin kapasite sınırını ortaya koymaktadır.

## Görselleştirmeler

### Eğitim ve Doğrulama Grafikleri
![Eğitim ve Doğrulama Grafikleri](cnn_egitim_grafikleri.png)

### Karışıklık Matrisi (Confusion Matrix)
![Confusion Matrix](confusion_matrix.png)

### Örnek Tahminler
![Örnek Tahminler](ornek_tahminler.png)

## Kullanılan Teknolojiler
* Python
* TensorFlow / Keras
* NumPy, Matplotlib, Seaborn
* Scikit-learn
* Jupyter Notebook

