import streamlit as st
import joblib
import numpy as np
import pandas as pd
import cv2
import os
from PIL import Image
from skimage.measure import regionprops, label

# ============================================================
# 1. KONFIGURASI HALAMAN & MEMUAT MODEL
# ============================================================
st.set_page_config(page_title="Klasifikasi Jenis Kacang (Dry Bean)", layout="centered")

@st.cache_resource
def load_model():
    path_model = "model_final.joblib"

    if not os.path.exists(path_model):
        return None

    return joblib.load(path_model)


try:
    paket = load_model()

    if paket is None:
        st.error(
            "File model_final.joblib tidak ditemukan. "
            "Pastikan file model sudah tersedia di direktori aplikasi."
        )
        st.info(
            "Silakan unggah atau tambahkan file model_final.joblib "
            "ke repositori aplikasi, kemudian jalankan ulang aplikasi."
        )
        st.stop()

    model_svc = paket["model"]
    feature_names = paket["feature_names"]
    class_names = paket["class_names"]
    label_mapping = paket.get(
        "label_mapping",
        {int(i): str(label) for i, label in enumerate(class_names)}
    )

except Exception as e:
    st.error("Terjadi kesalahan saat memuat model klasifikasi.")
    st.exception(e)
    st.stop()

# ============================================================
# 2. FUNGSI PEMBANTU PERHITUNGAN 16 FITUR GEOMETRIS
# ============================================================
def hitung_top3_prediksi(df_fitur):
    """Mengambil 3 kemungkinan kelas teratas beserta persentasenya."""
    if hasattr(model_svc, "predict_proba"):
        probs = model_svc.predict_proba(df_fitur)[0]
    else:
        # Gunakan decision_function + Softmax jika SVC tidak memakai probability=True
        scores = model_svc.decision_function(df_fitur)[0]
        exp_scores = np.exp(scores - np.max(scores))
        probs = exp_scores / np.sum(exp_scores)

    # Urutkan dari persentase tertinggi ke terendah
    top3_idx = np.argsort(probs)[::-1][:3]
    hasil_top3 = []
    for idx in top3_idx:
        nama = label_mapping.get(int(idx), str(idx))
        persen = probs[idx] * 100
        hasil_top3.append((nama, persen))

    return hasil_top3

def susun_dataframe_16_fitur(area, perimeter, major_axis, minor_axis, convex_area, equiv_diameter, eccentricity, extent, solidity):
    aspect_ratio = major_axis / minor_axis if minor_axis != 0 else 0
    roundness = (4 * np.pi * area) / (perimeter ** 2) if perimeter != 0 else 0
    compactness = equiv_diameter / major_axis if major_axis != 0 else 0

    sf1 = major_axis / area if area != 0 else 0
    sf2 = area / (major_axis ** 3) if major_axis != 0 else 0
    sf3 = area / ((0.5 * major_axis) ** 2 * np.pi) if major_axis != 0 else 0
    sf4 = area / (np.pi * (0.5 * major_axis) * (0.5 * minor_axis)) if (major_axis * minor_axis) != 0 else 0

    data_fitur = {
        "Area": area,
        "Perimeter": perimeter,
        "MajorAxisLength": major_axis,
        "MinorAxisLength": minor_axis,
        "AspectRation": aspect_ratio,
        "Eccentricity": eccentricity,
        "ConvexArea": convex_area,
        "EquivDiameter": equiv_diameter,
        "Extent": extent,
        "Solidity": solidity,
        "roundness": roundness,
        "Compactness": compactness,
        "ShapeFactor1": sf1,
        "ShapeFactor2": sf2,
        "ShapeFactor3": sf3,
        "ShapeFactor4": sf4
    }
    return pd.DataFrame([data_fitur])[feature_names]

# ============================================================
# 3. FUNGSI EKSTRAKSI CITRA (AUTO-KALIBRASI + KOREKSI PERIMETER)
# ============================================================
def proses_gambar_kacang(image_pil, mode_latar="Otomatis", auto_kalibrasi=True, skala_manual=2.5, min_area_px=800):
    img_rgb = np.array(image_pil.convert("RGB"))
    
    h, w, _ = img_rgb.shape
    if w > 800:
        rasio = 800 / w
        img_rgb = cv2.resize(img_rgb, (800, int(h * rasio)))

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    sudut = np.concatenate([
        blur[0:10, 0:10].flatten(),
        blur[0:10, -10:].flatten(),
        blur[-10:, 0:10].flatten(),
        blur[-10:, -10:].flatten()
    ])
    latar_gelap = np.mean(sudut) < 127

    if mode_latar == "Otomatis":
        tipe_thresh = cv2.THRESH_BINARY if latar_gelap else cv2.THRESH_BINARY_INV
    elif mode_latar == "Latar Gelap / Hitam":
        tipe_thresh = cv2.THRESH_BINARY
    else:
        tipe_thresh = cv2.THRESH_BINARY_INV

    _, thresh = cv2.threshold(blur, 0, 255, tipe_thresh + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_bersih = np.zeros_like(thresh)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area_px:
            cv2.drawContours(mask_bersih, [cnt], -1, 255, thickness=cv2.FILLED)

    labeled_img = label(mask_bersih > 0)
    regions = regionprops(labeled_img)

    if len(regions) == 0:
        return [], mask_bersih, img_rgb, 1.0

    regions = sorted(regions, key=lambda r: r.bbox[1])

    if auto_kalibrasi:
        median_area_terdeteksi = np.median([r.area for r in regions])
        s = np.sqrt(44652.0 / median_area_terdeteksi) if median_area_terdeteksi > 0 else 1.0
    else:
        s = skala_manual

    img_hasil = img_rgb.copy()
    daftar_hasil = []

    for idx, kacang in enumerate(regions, start=1):
        area = kacang.area * (s ** 2)
        perimeter = (kacang.perimeter * 0.94) * s
        major_axis = kacang.major_axis_length * s
        minor_axis = kacang.minor_axis_length * s
        convex_area = kacang.convex_area * (s ** 2)
        equiv_diameter = kacang.equivalent_diameter * s

        df_fitur = susun_dataframe_16_fitur(
            area=area,
            perimeter=perimeter,
            major_axis=major_axis,
            minor_axis=minor_axis,
            convex_area=convex_area,
            equiv_diameter=equiv_diameter,
            eccentricity=kacang.eccentricity,
            extent=kacang.extent,
            solidity=kacang.solidity
        )

        pred_angka = int(model_svc.predict(df_fitur)[0])
        nama_kelas = label_mapping.get(pred_angka, str(pred_angka))

        # Ambil Top-3 kemungkinan beserta persentasenya
        top3 = hitung_top3_prediksi(df_fitur)

        # Gambar kotak hijau (ketebalan otomatis menyesuaikan ukuran font)
        minr, minc, maxr, maxc = kacang.bbox
        tebal_garis = 1 if ukuran_font < 0.45 else 2
        cv2.rectangle(img_hasil, (minc, minr), (maxc, maxr), (0, 255, 0), tebal_garis)

        # Teks label hanya menampilkan nomor urut saja
        teks_label = f"#{idx}"
        (tw, th), _ = cv2.getTextSize(teks_label, cv2.FONT_HERSHEY_SIMPLEX, ukuran_font, 1)

        # Latar belakang kotak hitam kecil di balik angka agar tetap jelas
        y_teks = max(minr - 3, th + 3)
        cv2.rectangle(img_hasil, (minc, y_teks - th - 2), (minc + tw + 2, y_teks + 2), (0, 0, 0), -1)
        cv2.putText(
            img_hasil,
            teks_label,
            (minc + 1, y_teks),
            cv2.FONT_HERSHEY_SIMPLEX,
            ukuran_font,
            (0, 255, 0),
            1,
            cv2.LINE_AA
        )


        daftar_hasil.append({
            "No": idx,
            "Prediksi Utama (#1)": f"{top3[0][0]} ({top3[0][1]:.1f}%)",
            "Kemungkinan #2": f"{top3[1][0]} ({top3[1][1]:.1f}%)",
            "Kemungkinan #3": f"{top3[2][0]} ({top3[2][1]:.1f}%)",
            "df_fitur": df_fitur
        })

    return daftar_hasil, mask_bersih, img_hasil, s

# ============================================================
# 4. ANTARMUKA PENGGUNA (STREAMLIT UI)
# ============================================================
st.title("🌱 Prediksi Klasifikasi Kacang Kering (Dry Bean)")

if not hasattr(model_svc, "steps"):
    st.warning("⚠️ Model SVC di `model_final.joblib` terdeteksi tanpa `StandardScaler` (`Pipeline`).")

with st.sidebar:
    st.header("Pengaturan Deteksi Citra")
    mode_latar = st.radio(
        "Warna Latar Belakang",
        ["Otomatis", "Latar Gelap / Hitam", "Latar Terang / Putih"]
    )
    auto_kal = st.checkbox(
        "Auto-Kalibrasi Skala (Median Dataset)",
        value=True,
        help="Otomatis menyelaraskan median luas kacang terdeteksi ke skala dataset asli (~44.652 px)."
    )
    skala = st.slider(
        "Faktor Skala Manual",
        min_value=0.5, max_value=8.0, value=2.5, step=0.1,
        disabled=auto_kal
    )
    min_area = st.slider(
        "Filter Noise Minimum (px)",
        min_value=100, max_value=5000, value=800, step=100
    )
    ukuran_font = st.slider(
        "Ukuran Teks Label Gambar",
        min_value=0.25, max_value=1.0, value=0.40, step=0.05,
        help="Perkecil jika biji kacang berdekatan agar label tidak saling bertumpuk."
    )

    st.divider()
    st.caption(f"Target Kelas ({len(class_names)} jenis):")
    st.caption(", ".join(class_names))

tab_gambar, tab_manual = st.tabs(["📷 Unggah Gambar Kacang", "⌨️ Input Fitur Manual (6 Dasar)"])

# --- TAB 1: UNGGAH GAMBAR ---
with tab_gambar:
    st.write("Unggah foto **satu atau beberapa biji kacang sekaligus** di atas latar belakang polos.")
    uploaded_file = st.file_uploader("Pilih gambar kacang (JPG/PNG)...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        daftar_hasil, mask_biner, img_deteksi, skala_terpakai = proses_gambar_kacang(
            image,
            mode_latar=mode_latar,
            auto_kalibrasi=auto_kal,
            skala_manual=skala,
            min_area_px=min_area
        )

        col1, col2 = st.columns(2)
        with col1:
            st.image(img_deteksi, caption=f"Deteksi Objek ({len(daftar_hasil)} kacang)", use_container_width=True)
        with col2:
            st.image(mask_biner, caption="Hasil Segmentasi (Biner)", use_container_width=True)

        if len(daftar_hasil) > 0:
            st.success(f"Berhasil mendeteksi **{len(daftar_hasil)}** objek kacang (Faktor skala: `{skala_terpakai:.2f}x`).")
            
            ringkasan = pd.DataFrame([
                {k: v for k, v in item.items() if k != "df_fitur"}
                for item in daftar_hasil
            ])
            st.table(ringkasan)

            with st.expander("Lihat Detail 16 Fitur Geometris per Kacang"):
                df_semua = pd.concat([item["df_fitur"] for item in daftar_hasil], ignore_index=True)
                df_semua.index = [f"Kacang #{i+1}" for i in range(len(daftar_hasil))]
                st.dataframe(df_semua.round(4))
        else:
            st.error("Objek kacang tidak terdeteksi.")

# --- TAB 2: INPUT FITUR MANUAL (TANPA RUMUS RUMIT) ---
with tab_manual:
    st.write("Masukkan **6 ukuran dasar**, Sistem akan otomatis menghitung 10 fitur geometris turunannya sebelum memprediksi.")
    
    with st.form("form_input_manual"):
        c1, c2 = st.columns(2)
        with c1:
            in_area = st.number_input("Area (Luas Piksel)", min_value=1000.0, max_value=300000.0, value=44652.0, step=100.0)
            in_major = st.number_input("MajorAxisLength (Sumbu Panjang)", min_value=10.0, max_value=1500.0, value=296.0, step=1.0)
            in_extent = st.number_input("Extent (Rasio Luas thd Kotak)",min_value=0.01, max_value=1.00, value=0.7500, step=0.0001, format="%.4f")
        with c2:
            in_perimeter = st.number_input("Perimeter (Keliling Piksel)", min_value=50.0, max_value=5000.0, value=795.0, step=5.0)
            in_minor = st.number_input("MinorAxisLength (Sumbu Pendek)", min_value=10.0, max_value=1000.0, value=192.0, step=1.0)
            in_solidity = st.number_input("Solidity (Kepadatan Bentuk)",min_value=0.50, max_value=1.00, value=0.9870, step=0.0001, format="%.4f")

        submit_manual = st.form_submit_button("🔍 Prediksi Jenis Kacang", use_container_width=True)

    if submit_manual:
        calc_convex_area = in_area / in_solidity if in_solidity != 0 else in_area
        calc_equiv_diameter = np.sqrt((4 * in_area) / np.pi)
        if in_major > 0 and in_major >= in_minor:
            calc_eccentricity = np.sqrt(1.0 - (in_minor ** 2) / (in_major ** 2))
        else:
            calc_eccentricity = 0.0

        df_manual = susun_dataframe_16_fitur(
            area=in_area,
            perimeter=in_perimeter,
            major_axis=in_major,
            minor_axis=in_minor,
            convex_area=calc_convex_area,
            equiv_diameter=calc_equiv_diameter,
            eccentricity=calc_eccentricity,
            extent=in_extent,
            solidity=in_solidity
            )

        pred_manual_angka = int(model_svc.predict(df_manual)[0])
        hasil_manual_kelas = label_mapping.get(pred_manual_angka, str(pred_manual_angka))

        st.success(f"### Hasil Prediksi Jenis Kacang: {hasil_manual_kelas}")
        with st.expander("Lihat 16 Fitur Lengkap (Hasil Perhitungan Otomatis)"):
            st.dataframe(df_manual.round(4))