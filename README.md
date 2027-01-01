# DryBeanClassification
Aplikasi Klasifikasi Jenis Biji Kacang  Berdasarkan Karakteristik Bentuk dan  Ukuran

# Anggota Kelompok

FEBRIANTO (250210064) 

TEDY SAFORIUS WAYA (220210070) 

MAYSA CHRISTINE MARGARETHA LUMBAN TOBING (220210060) 

MUHAMMAD RIZKY (220210080) 

AYU APRILIA PUTRI (220210020) 

SAMUEL ARDINATA PASARIBU (220210045) 

PASRA OKTA ZILIWU (220210055) 

# Deskripsi Proyek

Proyek ini merupakan aplikasi klasifikasi jenis biji kacang kering (*Dry Bean Classification*) menggunakan metode Supervised Learning.
Aplikasi dibangun untuk mengidentifikasi tujuh jenis biji kacang berdasarkan karakteristik geometris, seperti luas, keliling, panjang sumbu, lebar sumbu, dan fitur bentuk lainnya.
Aplikasi menyediakan dua metode masukan, yaitu mengunggah gambar biji kacang untuk diproses melalui deteksi dan ekstraksi fitur,
serta memasukkan enam fitur numerik dasar secara manual. Hasil pengolahan kemudian digunakan oleh model Machine Learning untuk memprediksi kelas biji kacang.

# Dataset

Dataset yang digunakan adalah Dry Bean Dataset dari UCI Machine Learning Repository.
- Sumber: https://archive.ics.uci.edu/dataset/602/dry+bean+dataset
- Jumlah data awal: 13.611 baris.
- Jumlah data setelah penghapusan duplikasi: 13.543 baris.
- Jumlah fitur: 16 fitur geometris.
- Target klasifikasi: 7 jenis biji kacang (BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, dan SIRA).

# Algoritma dan Model Final

Beberapa algoritma Supervised Learning dibandingkan dalam proyek ini, yaitu:
- Decision Tree
- K-Nearest Neighbors (KNN)
- Random Forest
- Support Vector Classifier (SVC)

Berdasarkan hasil perbandingan dan optimasi, Support Vector Classifier (SVC) dipilih sebagai model final dengan konfigurasi berikut:
- Kernel: RBF
- C: 10
- Gamma: scale
- Preprocessing: StandardScaler

Model kemudian disimpan dalam berkas `model_final.joblib` dan digunakan oleh aplikasi untuk melakukan prediksi.

# Versi Pustaka dan Lingkungan

Lingkungan deployment menggunakan Python 3.14 pada Streamlit Community Cloud.
Dependensi utama:
- Streamlit 1.68.0
- Scikit-learn 1.8.0
- Pandas 2.3.3
- NumPy 2.3.5
- Joblib 1.5.3

Daftar dependensi dan versinya dapat dilihat pada berkas `requirements.txt`.

# Struktur Repository

Berkas utama dalam repository:
- `app.py` — kode utama aplikasi Streamlit.
- `train_model.py` — skrip untuk proses pelatihan model.
- `model_final.joblib` — model Machine Learning yang digunakan aplikasi.
- `requirements.txt` — daftar pustaka dan dependensi proyek.

# Cara Menjalankan Aplikasi

Persyaratan
- Python sesuai lingkungan yang didukung oleh dependensi proyek.
- Git.
- Pustaka yang tercantum dalam `requirements.txt`.

Langkah menjalankan
1. Clone repository:
   ```bash
   git clone https://github.com/febrianto-source/DryBeanClassification.git
   ```
2. Masuk ke direktori proyek:
   ```bash
   cd DryBeanClassification
   ```
3. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
4. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```
5. Buka alamat lokal yang ditampilkan pada terminal untuk menggunakan aplikasi.

# Screenshot Aplikasi

<img width="1600" height="834" alt="image" src="https://github.com/user-attachments/assets/a2a40767-973b-4a53-9e8c-f796bbce3fab" />
<img width="1598" height="881" alt="image" src="https://github.com/user-attachments/assets/f6c5b3b4-f20d-4645-9f9c-9f553f93a18f" />
<img width="1591" height="870" alt="image" src="https://github.com/user-attachments/assets/08610fa3-e80d-4cc4-9e2f-58958b1613b8" />


# URL Aplikasi

Aplikasi telah di-deploy menggunakan Streamlit Community Cloud dan dapat diakses melalui tautan berikut:
[https://drybeanclassification-kelompok01-tembesi.streamlit.app/](https://drybeanclassification-kelompok01-tembesi.streamlit.app/)

Repository GitHub:
[https://github.com/febrianto-source/DryBeanClassification](https://github.com/febrianto-source/DryBeanClassification)

# Batas Penggunaan

Aplikasi memiliki beberapa batasan penggunaan:
1. Model hanya dapat mengklasifikasikan tujuh kelas biji kacang yang terdapat dalam dataset.
2. Masukan gambar yang didukung adalah format JPG, JPEG, dan PNG.
3. Pemrosesan gambar hanya mendukung satu berkas gambar dalam satu kali proses.
4. Masukan numerik harus berada dalam rentang yang telah ditentukan oleh aplikasi.
5. Pada metode masukan manual, pengguna hanya perlu mengisi enam fitur dasar. Sepuluh fitur turunan lainnya dihitung secara otomatis oleh aplikasi.
6. Hasil prediksi bergantung pada kualitas gambar, keberhasilan ekstraksi fitur, serta kemampuan model dalam mengenali karakteristik masukan. Oleh karena itu, hasil klasifikasi tidak selalu menjamin kesesuaian dengan jenis biji kacang sebenarnya.
