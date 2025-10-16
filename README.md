# Transfer Learning Based Malnutrition Classification Using VGG16 and Comparative Analysis of CNN Architectures

<p align="center">
  <em>Analisis Komparatif Arsitektur VGG16, ResNet50, MobileNetV2, dan DenseNet121 untuk Deteksi Malnutrisi pada Anak. Proyek ini sepenuhnya dioptimalkan untuk dijalankan di lingkungan Google Colaboratory.</em>
</p>

<p align="center">
    <a href="https://github.com/haerulyudaaditiya/Malnutrition-Classification-CNN/blob/main/LICENSE"><img src="https://img.shields.io/github/license/haerulyudaaditiya/Malnutrition-Classification-CNN?style=for-the-badge" alt="license"></a>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg?style=for-the-badge&logo=python" alt="Python"></a>
    <a href="https://www.tensorflow.org/"><img src="https://img.shields.io/badge/TensorFlow-2.10%2B-FF6F00.svg?style=for-the-badge&logo=tensorflow" alt="TensorFlow"></a>
</p>

<p align="center">
  <strong><a href="https://colab.research.google.com/github/haerulyudaaditiya/Malnutrition-Classification-CNN/blob/main/notebooks/malnutrition_cnn_classification.ipynb" target="_blank">⚡ Buka di Google Colab ⚡</a></strong>
</p>

---

## 📋 Daftar Isi
1. [Latar Belakang & Tujuan](#-latar-belakang--tujuan)
2. [Fitur Utama](#-fitur-utama)
3. [Teknologi & Framework](#-teknologi--framework)
4. [Arsitektur Model](#-arsitektur-model)
5. [Menjalankan Proyek di Google Colab](#-menjalankan-proyek-di-google-colab)
6. [Struktur Proyek](#-struktur-proyek)
7. [Hasil & Evaluasi](#-hasil--evaluasi)
8. [Kontribusi](#-kontribusi)
9. [Lisensi](#-lisensi)
10. [Referensi & Publikasi](#-referensi--publikasi)
11. [Penulis & Kontak](#-penulis--kontak)

---

## 📜 Latar Belakang & Tujuan
Malnutrisi pada anak merupakan masalah kesehatan global yang serius, dengan dampak jangka panjang terhadap pertumbuhan fisik, kognitif, dan kesejahteraan secara keseluruhan. Deteksi dini dan akurat sangat penting untuk intervensi yang tepat dan efektif. Penelitian ini bertujuan untuk mengembangkan dan mengevaluasi sistem klasifikasi citra otomatis menggunakan teknik *deep learning* untuk mengidentifikasi berbagai kondisi malnutrisi pada anak dari citra digital.

Kami melakukan analisis komparatif terhadap empat arsitektur *Convolutional Neural Network* (CNN) *pre-trained* terkemuka: VGG16, ResNet50, MobileNetV2, dan DenseNet121. Dengan memanfaatkan teknik *transfer learning*, model-model ini di-*fine-tuned* pada dataset citra anak spesifik. Tujuan akhirnya adalah untuk mengidentifikasi model dengan kinerja terbaik dalam hal akurasi, presisi, recall, dan F1-score, yang berpotensi menjadi alat bantu diagnostik yang cepat, objektif, dan dapat diimplementasikan di lingkungan dengan sumber daya terbatas.

---

## ✨ Fitur Utama
- **Klasifikasi Citra Multi-kelas**: Mampu mengklasifikasikan citra anak ke dalam berbagai kategori status gizi (*Healthy*, *Malnutrition*, *Stunting*).
- **Analisis Komparatif Arsitektur CNN**: Evaluasi *head-to-head* kinerja antara model-model VGG16, ResNet50, MobileNetV2, dan DenseNet121.
- **Implementasi Transfer Learning**: Pemanfaatan fitur yang telah dipelajari oleh model *pre-trained* dari ImageNet untuk mempercepat pelatihan dan meningkatkan generalisasi pada dataset yang lebih kecil.
- **Augmentasi Data Dinamis**: Penerapan teknik augmentasi data *on-the-fly* (seperti rotasi, zoom, flip) untuk meningkatkan variasi dataset pelatihan dan mengurangi *overfitting*.
- **Evaluasi Kinerja Menyeluruh**: Pengukuran model menggunakan metrik standar industri seperti Akurasi, Presisi, Recall, dan F1-Score, dilengkapi dengan visualisasi *Confusion Matrix* untuk analisis kesalahan yang mendalam.
- **Optimized for Google Colaboratory**: Seluruh eksperimen dirancang untuk dijalankan dengan mulus di lingkungan Google Colab, memanfaatkan akses GPU gratis untuk pelatihan model *deep learning*.

---

## 🛠️ Teknologi & Framework
Proyek ini sepenuhnya diimplementasikan dalam ekosistem Python, memanfaatkan kemampuan *cloud computing* dari Google Colaboratory. Semua *library* dan *framework* yang diperlukan sudah tersedia di Colab atau diinstal secara otomatis di awal notebook.

| Teknologi | Versi (min.) | Deskripsi |
| :--- | :---: | :--- |
| **Python** | 3.9 | Bahasa pemrograman utama yang digunakan. |
| **TensorFlow** | 2.10 | *Framework* *deep learning* yang kuat untuk membangun dan melatih model. |
| **Keras** | 2.10 (terintegrasi TF) | API tingkat tinggi untuk membangun jaringan saraf yang cepat dan mudah. |
| **NumPy** | 1.23 | Library fundamental untuk komputasi saintifik dengan Python. |
| **Pandas** | 1.5 | Digunakan untuk manipulasi dan analisis data, terutama untuk metrik hasil. |
| **Matplotlib** | 3.5 | Library untuk pembuatan plot statis, interaktif, dan animasi di Python. |
| **Seaborn** | 0.12 | Library visualisasi data berdasarkan Matplotlib, menyediakan antarmuka tingkat tinggi. |
| **Scikit-learn** | 1.2 | Untuk metrik evaluasi model dan *confusion matrix*. |
| **Google Colaboratory** | N/A | Lingkungan pengembangan berbasis cloud dengan akses GPU gratis. |

---

## 📊 Arsitektur Model
Dalam penelitian ini, kami mengadopsi strategi *transfer learning* menggunakan model-model *pre-trained* yang populer sebagai *backbone* untuk ekstraksi fitur. Setiap model dimodifikasi dengan menambahkan *custom classification head* yang disesuaikan untuk tugas klasifikasi malnutrisi.

Empat arsitektur CNN yang dibandingkan meliputi:
1.  **VGG16**: Salah satu arsitektur CNN awal yang sangat dalam, dikenal dengan blok konvolusi 3x3 yang berulang.
2.  **ResNet50**: Memperkenalkan *residual connections* untuk memungkinkan pelatihan jaringan yang jauh lebih dalam tanpa masalah *vanishing gradient*.
3.  **MobileNetV2**: Arsitektur ringan yang dirancang untuk aplikasi *mobile* dan *edge devices*, menggunakan *inverted residuals* dan *depthwise separable convolutions*.
4.  **DenseNet121**: Menghubungkan setiap *layer* ke semua *layer* berikutnya dalam blok yang sama, meningkatkan aliran informasi dan mengurangi *vanishing gradient*.

Untuk setiap model, lapisan konvolusional awal ("*base model*") dibekukan (*freeze*) agar bobot *pre-trained* tetap utuh, sementara lapisan *fully-connected* tambahan di bagian atas (*classification head*) dilatih dari awal pada dataset malnutrisi kami.

---

## 🚀 Menjalankan Proyek di Google Colab

Proyek ini sepenuhnya dioptimalkan dan dirancang untuk eksekusi di lingkungan Google Colaboratory, memanfaatkan akses gratis ke GPU untuk mempercepat pelatihan model *deep learning*.

### Langkah-langkah Eksekusi:

1.  **Buka Notebook di Colab:**
    * Klik tautan **"⚡ Buka di Google Colab ⚡"** di bagian atas `README.md` ini.
    * Atau, navigasi ke file `notebooks/malnutrition_cnn_classification.ipynb` di repositori GitHub ini dan klik tombol "Open in Colab".

2.  **Atur Runtime (Penting):**
    * Di Colab, pergi ke `Runtime` -> `Change runtime type`.
    * Pilih `T4 GPU` atau `V100 GPU` (jika tersedia) sebagai *Hardware accelerator*.

3.  **Siapkan Dataset di Google Drive Anda (Langkah Manual):**
    * **Penting:** Dataset **tidak** disertakan dalam repositori GitHub ini dan tidak diunduh secara otomatis. Anda harus mengunduh dan menyiapkannya di Google Drive Anda.
    * **Langkah 1: Unduh Dataset dari Roboflow**
        Kunjungi proyek dataset publik kami di Roboflow melalui tautan berikut:
        **[https://universe.roboflow.com/database-ayu/deteksi-stunting](https://universe.roboflow.com/database-ayu/deteksi-stunting)**.
        Ekspor dan unduh dataset dalam format **"COCO JSON"** atau format lain yang sesuai. Anda akan mendapatkan sebuah file `.zip`.
    * **Langkah 2: Unggah Dataset ke Google Drive Anda**
        Buka Google Drive Anda, buat folder baru (misalnya bernama `datasets`), lalu unggah file `.zip` yang baru saja Anda unduh ke dalam folder tersebut.
    * **Langkah 3: Mount Google Drive di Colab**
        Sel kode pertama di notebook adalah untuk menghubungkan (me-*mount*) Google Drive Anda ke lingkungan Colab. Jalankan sel tersebut dan ikuti petunjuk untuk memberikan otorisasi.
    * **Langkah 4: Ekstrak Dataset di Notebook**
        Sel kode berikutnya akan mengekstrak file `.zip` dari Google Drive Anda ke lingkungan kerja Colab. Pastikan path file di dalam kode sesuai dengan lokasi Anda menyimpan file di Google Drive.

4.  **Jalankan Sel Kode Lainnya Secara Berurutan:**
    * Setelah dataset siap di lingkungan Colab, lanjutkan menjalankan semua sel kode di notebook.
    * Notebook akan memandu Anda melalui pemuatan data, augmentasi, pembangunan dan pelatihan model, evaluasi, dan visualisasi hasil.

---

## 📂 Struktur Proyek
Repositori ini mengikuti struktur yang terorganisir untuk menjaga kejelasan dan kemudahan navigasi. Perhatikan bahwa folder `data/` dan `models/` **tidak di-*commit*** ke GitHub karena ukurannya yang besar dan penanganannya dijelaskan di dalam notebook Colab.

```
Malnutrition-Classification-CNN/
├── LICENSE                             # Informasi lisensi proyek
├── README.md                           # Dokumentasi utama proyek
├── notebooks/                          # Kode utama proyek dalam format Jupyter Notebook
│   └── malnutrition_cnn_classification.ipynb
└── results/                            # Folder untuk menyimpan hasil visualisasi
    ├── confusion_matrix_densenet121.png
```

---

## 📈 Hasil & Evaluasi
Eksperimen yang dilakukan menunjukkan variasi kinerja di antara berbagai arsitektur CNN yang diuji. Setelah proses pelatihan dan evaluasi, model **VGG16** menunjukkan performa terbaik secara keseluruhan, mencapai akurasi validasi tertinggi sebesar **91.81%** hanya dalam 10 epoch pelatihan.

Temuan ini menyoroti bahwa arsitektur yang lebih klasik seperti VGG16 dapat sangat efektif dan efisien dalam tugas ini, bahkan mengungguli model yang lebih modern. Performa puncak yang dicapai pada epoch rendah juga mengindikasikan bahwa model belajar dengan cepat dan pelatihan yang lebih panjang dapat menyebabkan *overfitting*.

### Tabel Perbandingan Kinerja Puncak
Tabel berikut merangkum metrik kinerja **terbaik** yang dicapai oleh setiap model selama proses eksperimen:

| Model         | Akurasi Terbaik | F1-Score | Presisi | Recall | Epoch Terbaik |
| :------------ | :-------------: | :------: | :-----: | :----: | :-----------: |
| **VGG16**     | **91.81%**      | 89.93%   | 88.21%  | 91.81% | **10**        |
| MobileNetV2   | 91.23%          | 90.38%   | 89.88%  | 91.23% | 10            |
| DenseNet121   | 90.64%          | 89.61%   | 89.44%  | 90.64% | 50            |
| ResNet50      | 76.02%          | 74.55%   | 74.69%  | 76.02% | 10            |

<p align="center">
  <img src="https://github.com/haerulyudaaditiya/Malnutrition-Classification-CNN/blob/main/results/confusion_matrix_vgg16.png?raw=true" alt="Confusion Matrix" width="600"/>
  <br>
  <em>Contoh Confusion Matrix untuk model dengan performa terbaik (VGG16).</em>
</p>

---

## 🤝 Kontribusi
Proyek ini dibuat sebagai bagian dari penelitian. Meskipun saat ini tidak secara aktif mencari kontributor eksternal, kami sangat menghargai *feedback* dan *bug report*. Jika Anda menemukan masalah atau memiliki saran untuk perbaikan, silakan buka *issue* di repositori ini.

---

## 📄 Lisensi
Proyek ini dilisensikan di bawah **MIT License**. Lihat file `LICENSE` untuk informasi lebih lanjut mengenai ketentuan penggunaannya.

---

## 📝 Referensi & Publikasi
Hasil dari penelitian ini telah disubmit dan saat ini sedang dalam proses *review* untuk publikasi ilmiah.

- **Jurnal Target:** Bulletin of Electrical Engineering and Informatics (BEEI) - Sinta 2
- **Judul Paper:** **Transfer Learning Based Malnutrition Classification Using VGG16 and Comparative Analysis of CNN Architectures**
- **Status:** *Under Review*

---

## 🧑‍💻 Penulis & Kontak

### **Tim Penulis**

- **Ahmad Fauzi¹**
- **Haerul Yuda Aditiya¹**
- **Maharina¹**
- **Sihabudin²**
- **Muhammad Ansari Adista³**
- **Iflan Nauval³**
- **Natasya Eka Nanda Sonia Puri¹**
- **Candra Zonyfar¹,⁴**

### **Afiliasi**

¹Fakultas Ilmu Komputer, Universitas Buana Perjuangan Karawang, Indonesia  
²Fakultas Ekonomi dan Bisnis, Universitas Buana Perjuangan Karawang, Indonesia  
³Fakultas Kedokteran, Universitas Syiah Kuala, Aceh, Indonesia  
⁴Departemen Ilmu dan Teknik Komputer, Sun Moon University, Republik Korea

---

### **Korespondensi Penulis**

- **Candra Zonyfar, S.Kom., M.Kom.**
  - **Afiliasi:**
    - Fakultas Ilmu Komputer, Universitas Buana Perjuangan Karawang, Karawang 41361, Indonesia
    - Departemen Ilmu dan Teknik Komputer, Sun Moon University, Asan 31460, Republik Korea
  - **Email:** `candrazonyfar@sunmoon.ac.kr`

---