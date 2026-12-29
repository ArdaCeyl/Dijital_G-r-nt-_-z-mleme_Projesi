from datetime import datetime
from pathlib import Path
import re

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Güneş Paneli Arıza ve Durum Tespiti",
    page_icon="☀️",
    layout="wide",
)

# Sabit ayarlar (gunes_paneli_projesi.ipynb ile birebir aynı)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "en_iyi_cnn_modeli.keras"
TEST_DIR = BASE_DIR / "Veri Seti" / "test"
FEEDBACK_DIR = BASE_DIR / "geri_bildirim"
FEEDBACK_CSV = FEEDBACK_DIR / "kayitlar.csv"
IMG_SIZE = 224
VALID_EXTS = {".jpg", ".jpeg", ".png"}

CLASS_NAMES = [
    "Bird-drop",
    "Clean",
    "Dusty",
    "Electrical-damage",
    "Physical-Damage",
    "Snow-Covered",
]

CLASS_INFO = {
    "Bird-drop": {
        "tr": "Kuş Pisliği",
        "severity": "Bakım Önerilir",
        "priority": "Orta-Yüksek Öncelik",
        "color": "#d97706",
        "bg": "rgba(217, 119, 6, 0.14)",
        "action": (
            "Bölgesel gölgeleme ve sıcak nokta (hotspot) riskini önlemek için "
            "etkilenen alanların kısa sürede su ve mikrofiber bezle temizlenmesi gerekir."
        ),
        "caveat": "Test seti performansı — Precision: 0.59 | Recall: 0.76 | F1: 0.67",
    },
    "Clean": {
        "tr": "Temiz Panel",
        "severity": "Normal",
        "priority": "Rutin İzleme",
        "color": "#16a34a",
        "bg": "rgba(22, 163, 74, 0.14)",
        "action": (
            "Panel yüzeyi temiz görünüyor. Herhangi bir bakım veya temizlik işlemi "
            "gerekmiyor; planlı periyodik kontroller sürdürülebilir."
        ),
        "caveat": "Test seti performansı — Precision: 0.61 | Recall: 0.61 | F1: 0.61",
    },
    "Dusty": {
        "tr": "Tozlu Panel",
        "severity": "Bakım Önerilir",
        "priority": "Orta Öncelik",
        "color": "#ca8a04",
        "bg": "rgba(202, 138, 4, 0.14)",
        "action": (
            "Yüzeyde toz birikimi verimi düşürür. Sabah erken veya akşam serinliğinde "
            "yumuşak fırça ve düşük kireçli su ile temizlik yapılması önerilir."
        ),
        "caveat": "Test seti performansı — Precision: 0.64 | Recall: 0.88 | F1: 0.74",
    },
    "Electrical-damage": {
        "tr": "Elektriksel Hasar",
        "severity": "Acil Müdahale",
        "priority": "Yüksek Öncelik",
        "color": "#dc2626",
        "bg": "rgba(220, 38, 38, 0.14)",
        "action": (
            "Yanık izi veya bağlantı arızası tespit edilmiş olabilir. Panel hattını "
            "güvenlik prosedürüne göre izole edin ve yetkili teknik servis / termal "
            "kamera incelemesi planlayın."
        ),
        "caveat": "Modelin en güçlü sınıfı — Precision: 0.81 | Recall: 1.00 | F1: 0.90",
    },
    "Physical-Damage": {
        "tr": "Fiziksel Hasar",
        "severity": "Acil Müdahale",
        "priority": "Yüksek Öncelik",
        "color": "#b91c1c",
        "bg": "rgba(185, 28, 28, 0.14)",
        "action": (
            "Cam çatlağı veya mekanik deformasyon su sızması ve izolasyon arızasına "
            "yol açabilir. Güvenlik açısından paneli devre dışı bırakıp değişim "
            "değerlendirin."
        ),
        "caveat": (
            "Dikkat: Test setinde Precision 1.00 olsa da Recall 0.40 düzeyindedir; "
            "şüpheli görüntülerde manuel kontrol önerilir."
        ),
    },
    "Snow-Covered": {
        "tr": "Kar Kaplı",
        "severity": "Bakım Önerilir",
        "priority": "Hava Koşuluna Bağlı",
        "color": "#0284c7",
        "bg": "rgba(2, 132, 199, 0.14)",
        "action": (
            "Kar örtüsü güneş ışığını engelleyerek üretimi durdurur. Panele zarar "
            "vermeden yumuşak köpüklü/silikon uçlu aparatla temizleyin veya erimeyi bekleyin."
        ),
        "caveat": "Test seti performansı — Precision: 1.00 | Recall: 0.69 | F1: 0.81",
    },
}

TEST_METRICS_DF = pd.DataFrame(
    [
        {"Sınıf": "Bird-drop", "Precision": 0.59, "Recall": 0.76, "F1-Score": 0.67, "Örnek": 17},
        {"Sınıf": "Clean", "Precision": 0.61, "Recall": 0.61, "F1-Score": 0.61, "Örnek": 18},
        {"Sınıf": "Dusty", "Precision": 0.64, "Recall": 0.88, "F1-Score": 0.74, "Örnek": 16},
        {"Sınıf": "Electrical-damage", "Precision": 0.81, "Recall": 1.00, "F1-Score": 0.90, "Örnek": 13},
        {"Sınıf": "Physical-Damage", "Precision": 1.00, "Recall": 0.40, "F1-Score": 0.57, "Örnek": 15},
        {"Sınıf": "Snow-Covered", "Precision": 1.00, "Recall": 0.69, "F1-Score": 0.81, "Örnek": 16},
    ]
)

st.markdown(
    """
    <style>
      .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid currentColor;
      }
      .prob-row {
        margin-bottom: 10px;
      }
      .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.88rem;
        margin-bottom: 4px;
      }
      .prob-track {
        width: 100%;
        height: 9px;
        border-radius: 999px;
        background: rgba(128, 128, 128, 0.22);
        overflow: hidden;
      }
      .prob-fill {
        height: 100%;
        border-radius: 999px;
      }
      .result-box {
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Eğitilmiş CNN modeli yükleniyor...")
def load_trained_model(model_path_str: str):
    import keras

    return keras.models.load_model(model_path_str)


def preprocess_image(image: Image.Image, flip_horizontal: bool = False) -> np.ndarray:
    """Notebook ile birebir aynı ön işleme: RGB -> 224x224 -> [0, 1]."""
    rgb_img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    if flip_horizontal:
        rgb_img = rgb_img.transpose(Image.FLIP_LEFT_RIGHT)
    arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def check_image_quality(image: Image.Image) -> list[str]:
    """Basit parlaklık ve netlik (Laplacian varyansı) kontrolü."""
    warnings: list[str] = []
    gray = np.asarray(
        image.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR),
        dtype=np.float32,
    )
    mean_brightness = float(gray.mean())
    if mean_brightness < 45.0:
        warnings.append(
            f"Görüntü oldukça karanlık (ortalama parlaklık: {mean_brightness:.0f}/255). "
            "Daha aydınlık bir çekim doğruluğu artırabilir."
        )
    elif mean_brightness > 225.0:
        warnings.append(
            f"Görüntü aşırı parlak / patlamış görünüyor (ortalama parlaklık: {mean_brightness:.0f}/255)."
        )

    # Ekstra kütüphane gerektirmeyen 2D Laplacian varyansı
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    blur_score = float(lap.var())
    if blur_score < 60.0:
        warnings.append(
            f"Görüntü bulanık veya düşük kontrastlı görünüyor (netlik skoru: {blur_score:.0f}). "
            "Netlik düştükçe model yanılabilir."
        )
    return warnings


def predict_panel(model, image: Image.Image, use_tta: bool = False) -> tuple[str, float, np.ndarray]:
    if use_tta:
        batch = np.concatenate(
            [
                preprocess_image(image, flip_horizontal=False),
                preprocess_image(image, flip_horizontal=True),
            ],
            axis=0,
        )
        probs = model.predict(batch, verbose=0).mean(axis=0)
    else:
        batch = preprocess_image(image, flip_horizontal=False)
        probs = model.predict(batch, verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    return CLASS_NAMES[pred_idx], float(probs[pred_idx]), probs


def list_sample_images() -> dict[str, list[Path]]:
    samples: dict[str, list[Path]] = {}
    if not TEST_DIR.exists():
        return samples
    for cls in CLASS_NAMES:
        cls_dir = TEST_DIR / cls
        if cls_dir.exists():
            files = sorted(
                f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS
            )
            if files:
                samples[cls] = files
    return samples


def load_feedback_df() -> pd.DataFrame:
    if not FEEDBACK_CSV.exists():
        return pd.DataFrame(
            columns=["tarih_saat", "kaynak", "tahmin", "guven", "tta", "dogru_sinif", "not", "kayitli_gorsel"]
        )
    return pd.read_csv(FEEDBACK_CSV)


def save_feedback(
    image: Image.Image,
    source_label: str,
    pred_cls: str,
    pred_conf: float,
    use_tta: bool,
    correct_cls: str,
    note: str,
) -> Path:
    class_dir = FEEDBACK_DIR / correct_cls
    class_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(source_label).stem)[:40] or "goruntu"
    saved_path = class_dir / f"{timestamp}_{safe_stem}.png"
    image.convert("RGB").save(saved_path)

    new_row = pd.DataFrame(
        [
            {
                "tarih_saat": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "kaynak": source_label,
                "tahmin": pred_cls,
                "guven": f"%{pred_conf * 100:.1f}",
                "tta": "Açık" if use_tta else "Kapalı",
                "dogru_sinif": correct_cls,
                "not": note.strip(),
                "kayitli_gorsel": str(saved_path.relative_to(BASE_DIR)),
            }
        ]
    )

    if FEEDBACK_CSV.exists():
        new_row.to_csv(FEEDBACK_CSV, mode="a", header=False, index=False, encoding="utf-8")
    else:
        FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
        new_row.to_csv(FEEDBACK_CSV, mode="w", header=True, index=False, encoding="utf-8")

    return saved_path


if "history" not in st.session_state:
    st.session_state["history"] = []

# Sidebar ayarları
with st.sidebar:
    st.header("Analiz Ayarları")
    conf_threshold = st.slider(
        "Düşük güven uyarı eşiği (%)",
        min_value=30,
        max_value=90,
        value=60,
        step=5,
        help="Modelin en yüksek sınıf olasılığı bu değerin altındaysa uyarı gösterilir.",
    )
    use_tta = st.toggle(
        "Test-Time Augmentation (TTA)",
        value=True,
        help="Görüntünün normal ve yatay çevrilmiş halinin olasılık ortalamasını alır; tahminleri daha kararlı hale getirir.",
    )

    st.divider()
    st.subheader("Geri Bildirim Havuzu")
    fb_df_sidebar = load_feedback_df()
    st.metric("Kaydedilen Düzeltme", len(fb_df_sidebar))
    st.caption(
        "Yanlış tahminleri **Canlı Analiz** sekmesinden düzelttiğinde görüntüler "
        "`geri_bildirim/` klasörüne kaydedilir (ileride yeniden eğitim için)."
    )

# Header
st.title("☀️ Güneş Paneli Arıza ve Durum Tespiti")
st.caption("`en_iyi_cnn_modeli.keras` (Baseline CNN · 6 sınıf · 224×224 RGB) ile çalışan etkileşimli arayüz")

if not MODEL_PATH.exists():
    st.error(
        f"Model dosyası bulunamadı: `{MODEL_PATH.name}`\n\n"
        "Önce `gunes_paneli_projesi.ipynb` notebook'unu baştan sona çalıştırarak modeli oluşturun."
    )
    st.stop()

model = load_trained_model(str(MODEL_PATH))

tab_predict, tab_metrics, tab_history = st.tabs(
    ["Canlı Analiz", "Model Performansı", "Son Analizler"]
)

# ------------------------------------------------------------------
# TAB 1: CANLI ANALİZ
# ------------------------------------------------------------------
with tab_predict:
    col_left, col_right = st.columns([5, 6], gap="large")

    active_image: Image.Image | None = None
    source_label = ""
    true_label: str | None = None

    with col_left:
        st.subheader("Panel Görüntüsü")
        source_mode = st.radio(
            "Görüntü kaynağı",
            ["Kendi görüntünü yükle", "Test setinden örnek seç"],
            horizontal=True,
        )

        if source_mode == "Kendi görüntünü yükle":
            uploaded = st.file_uploader(
                "JPG, JPEG veya PNG dosyası seçin",
                type=["jpg", "jpeg", "png"],
            )
            if uploaded is not None:
                active_image = Image.open(uploaded).convert("RGB")
                source_label = uploaded.name
        else:
            samples = list_sample_images()
            if not samples:
                st.info("`Veri Seti/test` klasörü bulunamadı; dosya yükleme seçeneğini kullanabilirsiniz.")
            else:
                chosen_cls = st.selectbox(
                    "Sınıf",
                    list(samples.keys()),
                    format_func=lambda c: f"{CLASS_INFO[c]['tr']} ({c})",
                )
                chosen_files = samples[chosen_cls]
                chosen_file = st.selectbox(
                    "Örnek görüntü",
                    chosen_files,
                    format_func=lambda p: p.name,
                )
                active_image = Image.open(chosen_file).convert("RGB")
                source_label = f"test/{chosen_cls}/{chosen_file.name}"
                true_label = chosen_cls

        if active_image is not None:
            st.image(active_image, caption=f"Kaynak: {source_label}")
            for quality_warn in check_image_quality(active_image):
                st.warning(f"📷 {quality_warn}")
        else:
            st.info("Analiz için soldan bir güneş paneli görüntüsü yükleyin veya test setinden seçin.")

    with col_right:
        st.subheader("Tahmin Sonucu")

        if active_image is None:
            st.write("Görüntü seçildiğinde tahmin sınıfı, olasılık dağılımı ve bakım önerisi burada görünecek.")
        else:
            pred_cls, pred_conf, probs = predict_panel(model, active_image, use_tta=use_tta)
            info = CLASS_INFO[pred_cls]
            conf_pct = pred_conf * 100.0
            is_low_conf = conf_pct < conf_threshold

            ranked = sorted(
                [(CLASS_NAMES[i], float(probs[i])) for i in range(len(CLASS_NAMES))],
                key=lambda x: x[1],
                reverse=True,
            )
            margin_pct = (ranked[0][1] - ranked[1][1]) * 100.0

            # Tekrar aynı girdiyi geçmişe eklememek için anahtar kontrolü
            entry_key = f"{source_label}|{pred_cls}|{pred_conf:.4f}|{use_tta}"
            if st.session_state.get("last_logged_key") != entry_key:
                st.session_state["last_logged_key"] = entry_key
                st.session_state["history"].insert(
                    0,
                    {
                        "_key": entry_key,
                        "Saat": datetime.now().strftime("%H:%M:%S"),
                        "Kaynak": source_label,
                        "Gerçek Sınıf": true_label or "—",
                        "Tahmin": f"{info['tr']} ({pred_cls})",
                        "Güven": f"%{conf_pct:.1f}",
                        "TTA": "Açık" if use_tta else "Kapalı",
                        "Durum": "Düşük Güven" if is_low_conf else info["severity"],
                        "Düzeltme": "—",
                        "_low_conf": is_low_conf,
                        "_corrected": False,
                    },
                )
                st.session_state["history"] = st.session_state["history"][:30]

            match_html = ""
            if true_label is not None:
                if true_label == pred_cls:
                    match_html = '<span style="color:#16a34a;font-weight:600;margin-left:8px;">✓ Doğru tahmin</span>'
                else:
                    match_html = (
                        f'<span style="color:#dc2626;font-weight:600;margin-left:8px;">'
                        f"✗ Gerçek: {CLASS_INFO[true_label]['tr']} ({true_label})</span>"
                    )

            tta_badge = " · TTA Açık" if use_tta else ""
            st.markdown(
                f"""
                <div class="result-box">
                  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;">
                    <div>
                      <div style="font-size:0.8rem;opacity:0.7;">Tahmin Edilen Durum{tta_badge}</div>
                      <div style="font-size:1.75rem;font-weight:700;line-height:1.25;">{info['tr']}</div>
                      <div style="font-size:0.85rem;opacity:0.75;margin-top:2px;"><code>{pred_cls}</code>{match_html}</div>
                    </div>
                    <div style="text-align:right;">
                      <span class="badge" style="color:{info['color']};background:{info['bg']};">{info['severity']}</span>
                      <div style="font-size:0.9rem;font-weight:600;margin-top:8px;">Güven: %{conf_pct:.1f}</div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Düşük güven / kararsız tahmin uyarısı
            second_cls, second_prob = ranked[1]
            if is_low_conf:
                st.warning(
                    f"⚠️ **Düşük güven uyarısı:** Tahmin güveni (`%{conf_pct:.1f}`), belirlenen eşik "
                    f"(`%{conf_threshold}`) altında. İkinci en olası sınıf: "
                    f"**{CLASS_INFO[second_cls]['tr']}** (`%{second_prob * 100:.1f}`). "
                    "Lütfen görseli manuel olarak doğrulayın ve yanlışsa aşağıdan düzeltin."
                )
            elif margin_pct < 15.0:
                st.info(
                    f"ℹ️ Model iki sınıf arasında kararsız görünüyor: "
                    f"**{info['tr']}** (`%{conf_pct:.1f}`) ile "
                    f"**{CLASS_INFO[second_cls]['tr']}** (`%{second_prob * 100:.1f}`) arasındaki fark yalnızca `%{margin_pct:.1f}`."
                )

            st.markdown("**Sınıf Olasılık Dağılımı**")
            bars_html = ""
            for rank, (cls_name, prob) in enumerate(ranked):
                pct = prob * 100.0
                c_info = CLASS_INFO[cls_name]
                bar_color = c_info["color"] if rank == 0 else "rgba(100, 116, 139, 0.55)"
                weight = "700" if rank == 0 else "400"
                bars_html += f"""
                <div class="prob-row">
                  <div class="prob-header">
                    <span style="font-weight:{weight};">{c_info['tr']} <span style="opacity:0.65;">({cls_name})</span></span>
                    <span style="font-weight:{weight};font-variant-numeric:tabular-nums;">%{pct:.1f}</span>
                  </div>
                  <div class="prob-track">
                    <div class="prob-fill" style="width:{pct:.1f}%;background:{bar_color};"></div>
                  </div>
                </div>
                """
            st.markdown(bars_html, unsafe_allow_html=True)

            st.markdown(
                f"""
                <div class="result-box" style="margin-top:16px;">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
                    <strong>Önerilen Aksiyon &amp; Bakım Notu</strong>
                    <span style="font-size:0.8rem;opacity:0.75;">{info['priority']}</span>
                  </div>
                  <div style="font-size:0.93rem;line-height:1.5;margin-bottom:8px;">{info['action']}</div>
                  <div style="font-size:0.8rem;opacity:0.72;border-top:1px solid rgba(128,128,128,0.2);padding-top:8px;">
                    {info['caveat']}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Kullanıcı düzeltme / geri bildirim alanı
            default_idx = (
                CLASS_NAMES.index(true_label)
                if true_label in CLASS_NAMES
                else CLASS_NAMES.index(pred_cls)
            )
            auto_expand = (true_label is not None and true_label != pred_cls) or is_low_conf
            with st.expander("🛠️ Tahmin yanlış mı? Doğru sınıfı bildir ve kaydet", expanded=auto_expand):
                with st.form(key=f"feedback_form_{source_label}"):
                    correct_cls = st.selectbox(
                        "Bu görüntü için doğru sınıf hangisi?",
                        CLASS_NAMES,
                        index=default_idx,
                        format_func=lambda c: f"{CLASS_INFO[c]['tr']} ({c})",
                    )
                    note = st.text_input(
                        "Kısa not (isteğe bağlı)",
                        placeholder="Örn: Sağ alt köşede çatlak var, kuş pisliği değil",
                    )
                    submitted = st.form_submit_button("Düzeltmeyi Kaydet")

                if submitted:
                    saved_path = save_feedback(
                        image=active_image,
                        source_label=source_label,
                        pred_cls=pred_cls,
                        pred_conf=pred_conf,
                        use_tta=use_tta,
                        correct_cls=correct_cls,
                        note=note,
                    )
                    for row in st.session_state["history"]:
                        if row.get("_key") == entry_key:
                            row["Düzeltme"] = f"{CLASS_INFO[correct_cls]['tr']} ({correct_cls})"
                            row["_corrected"] = True
                            break
                    st.success(
                        f"Kaydedildi: **{CLASS_INFO[correct_cls]['tr']} (`{correct_cls}`)** → "
                        f"`{saved_path.relative_to(BASE_DIR)}`"
                    )

# ------------------------------------------------------------------
# TAB 2: MODEL PERFORMANSI
# ------------------------------------------------------------------
with tab_metrics:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Test Doğruluğu", "%71.58", "68 / 95 doğru")
    k2.metric("Val Doğruluğu", "%73.27", "Epoch 26")
    k3.metric("Test Kaybı (Loss)", "0.7008", "Val: 0.7091")
    k4.metric("Macro F1-Score", "0.72", "423.526 parametre")

    st.subheader("Sınıf Bazlı Test Raporu")
    st.dataframe(TEST_METRICS_DF, hide_index=True)

    st.subheader("Eğitim ve Değerlendirme Görselleri")
    g1, g2 = st.columns(2)
    curves_path = BASE_DIR / "cnn_egitim_grafikleri.png"
    cm_path = BASE_DIR / "confusion_matrix.png"
    samples_path = BASE_DIR / "ornek_tahminler.png"

    with g1:
        if curves_path.exists():
            st.image(str(curves_path), caption="Eğitim ve Doğrulama Grafikleri (30 epoch)")
    with g2:
        if cm_path.exists():
            st.image(str(cm_path), caption="Karışıklık Matrisi (Test seti · 95 görüntü)")

    if samples_path.exists():
        st.image(str(samples_path), caption="Tüm Sınıflardan Örnek Tahminler")

# ------------------------------------------------------------------
# TAB 3: SON ANALİZLER
# ------------------------------------------------------------------
with tab_history:
    h_left, h_mid, h_right = st.columns([3, 2, 1])
    with h_left:
        st.subheader("Bu Oturumdaki Analiz Kayıtları")
    with h_mid:
        history_filter = st.selectbox(
            "Filtre",
            ["Tümü", "Düşük Güven", "Düzeltilmiş"],
            label_visibility="collapsed",
        )
    with h_right:
        if st.button("Geçmişi Temizle"):
            st.session_state["history"] = []
            st.session_state.pop("last_logged_key", None)
            st.rerun()

    filtered_rows = st.session_state["history"]
    if history_filter == "Düşük Güven":
        filtered_rows = [r for r in filtered_rows if r.get("_low_conf")]
    elif history_filter == "Düzeltilmiş":
        filtered_rows = [r for r in filtered_rows if r.get("_corrected")]

    if not filtered_rows:
        st.info("Bu filtreye uygun analiz kaydı yok.")
    else:
        display_df = pd.DataFrame(
            [{k: v for k, v in r.items() if not k.startswith("_")} for r in filtered_rows]
        )
        st.dataframe(display_df, hide_index=True)
        csv_bytes = display_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Oturum Kayıtlarını CSV Olarak İndir",
            data=csv_bytes,
            file_name="gunes_paneli_analiz_kayitlari.csv",
            mime="text/csv",
        )

    st.divider()
    st.subheader("Kaydedilen Düzeltmeler (Geri Bildirim Havuzu)")
    fb_df = load_feedback_df()
    if fb_df.empty:
        st.info("Henüz kaydedilmiş bir düzeltme yok. **Canlı Analiz** sekmesinden yanlış tahminleri bildirebilirsiniz.")
    else:
        st.dataframe(fb_df, hide_index=True)
        fb_csv_bytes = fb_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Düzeltme Kayıtlarını CSV Olarak İndir",
            data=fb_csv_bytes,
            file_name="geri_bildirim_kayitlari.csv",
            mime="text/csv",
        )
