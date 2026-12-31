# AirScope Jakarta

AirScope Jakarta menganalisis kualitas udara harian di lima stasiun DKI Jakarta dari Januari 2024 hingga November 2025. Proyek ini mengelompokkan pola polutan, menguji klasifikasi Indeks Standar Pencemar Udara (ISPU), dan memperkirakan indeks PM2.5 saat pengukuran hari itu kosong.

[Baca laporan lengkap (PDF)](laporan/main.pdf) 
Link Google Collab : https://colab.research.google.com/drive/1Ppa9Blr6HNtvX__RDN21ZmTkJIRUuWkz?usp=sharing


## Data

Data berasal dari Dinas Lingkungan Hidup DKI Jakarta melalui [Satu Data Jakarta](https://satudata.jakarta.go.id/open-data/detail/data-indeks-standar-pencemar-udara-ispu-di-provinsi-dki-jakarta). Kedua notebook dan skrip validasi membaca [salinan CSV di Google Sheets](https://docs.google.com/spreadsheets/d/1eFU-AcVYuStAngvfTgGENs_Btl0UsSXK/export?format=csv) secara otomatis.

Setiap baris memuat indeks PM10, PM2.5, SO₂, CO, O₃, dan NO₂ untuk satu stasiun pada satu tanggal. Stasiun yang diamati meliputi Bundaran HI, Kelapa Gading, Jagakarsa, Lubang Buaya, dan Kebon Jeruk.

Dari 3.501 baris awal, 3.069 tersisa setelah menghapus baris tanpa label, data yang tidak lengkap, dan label yang tidak sesuai dengan indeks maksimum. Kategori SEDANG mencakup 78,6% data bersih, sehingga evaluasi klasifikasi mengutamakan F1-macro yang memberi bobot sama pada setiap kelas.

## Hasil utama

| Analisis | Hasil |
| --- | --- |
| Klasterisasi | K-Means menghasilkan empat klaster dengan skor silhouette tertinggi (0,239) untuk 2–8 klaster. Pola antarklaster masih saling tumpang tindih. |
| Klasifikasi ISPU | Pada 613 data uji, KNN dengan 5 tetangga mencapai F1-macro 0,872 dan akurasi 93,3%. Gaussian Naive Bayes mencapai F1-macro 0,863 dan akurasi 92,0%. |
| Estimasi PM2.5 | Menambahkan indeks PM2.5 sehari sebelumnya dari stasiun yang sama ke regresi linear menurunkan RMSE dari 15,80 menjadi 13,10 poin indeks. |

Kategori ISPU ditentukan oleh indeks polutan tertinggi. Eksperimen klasifikasi menguji kemampuan model mempelajari aturan tersebut dari keenam indeks tanpa menggunakan kolom `max` sebagai fitur. Estimasi PM2.5 menggunakan lima indeks polutan lain pada hari yang sama.

## Menjalankan analisis

Gunakan Python 3.13. Jalankan perintah berikut dari direktori utama repositori di Linux atau macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas matplotlib seaborn scikit-learn jupyterlab
jupyter lab
```

Buka `AirScope_Jakarta_simple.ipynb` untuk mengikuti analisis yang digunakan dalam laporan. Versi lengkap `AirScope_Jakarta.ipynb` memuat penjelasan metode dan perbandingan waktu komputasi dengan scikit-learn.

Pilih kernel Python dari lingkungan `.venv`. Lewati sel instalasi `!uv pip install ...` karena dependensi sudah terpasang. Jalankan sel berikutnya secara berurutan. Koneksi internet diperlukan untuk memuat CSV.

## Validasi

Skrip [validasi.py](validasi.py) menjalankan uji tambahan untuk laporan. Jalankan semua bagian dengan perintah berikut.

```bash
python validasi.py
```

Untuk menjalankan bagian tertentu, pilih satu atau beberapa nama dari `data`, `kasus`, `klasifikasi`, `regresi`, dan `klaster`. Contoh berikut memeriksa data dan klasifikasi menggunakan salinan CSV lokal.

```bash
python validasi.py data klasifikasi --csv data.csv
```

## Kompilasi laporan

Untuk membangun ulang PDF dari [main.tex](laporan/main.tex), gunakan Make, TeX Live dengan BibTeX, dan latexmk. Jika IEEEtran belum terpasang, Makefile mengunduhnya dari CTAN menggunakan curl.

```bash
make -C laporan
```

## Tim

- Muhammad Shofwan Raditya (101032400091)
- Reynadi Andreas Presley (101032400028)
- Deo Prima Listiono (101032400015)
