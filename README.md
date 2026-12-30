# Topik A — Akselerasi Pemrosesan Sinyal RF: CPU Multi-Core vs. GPU Tesla T4

Repositori eksperimen untuk Proyek Akhir Pemrograman Paralel (Berbasis Python), Kelompok 4.
Fokusnya adalah titik impas (*break-even*) antara CPU multi-core dan GPU untuk dua operasi pada
sinyal RF I/Q `complex64`: **FFT 1D** dan **korelasi silang (matched filter)**, serta seberapa besar
biaya transfer PCIe dibandingkan waktu komputasi di GPU.

## 0. Ringkasan hasil utama

Angka berikut diambil dari `results/*.csv` (median 5 run). Setiap angka dapat ditelusuri ke log mentah.

* **Skalabilitas CPU.** FFT tidak menskala dengan penambahan thread. Pada N = 10⁷, p = 8 justru lebih lambat daripada p = 1 (S_rel = 0,56). Korelasi menskala cukup baik sampai p = 4 (S_rel = 1,89 pada N = 10⁷), dengan S_rel maksimum 2,94 pada N = 10⁵, p = 8.
* **GPU vs. CPU terbaik.** Untuk korelasi, GPU sudah lebih cepat pada N = 10⁴ (5,2×), dan keuntungannya mencapai 27,7× pada N = 10⁶. Untuk FFT, GPU **lebih lambat** pada N = 10⁴ (0,62×), lalu lebih cepat 3,4× pada N = 10⁵, 5,1× pada N = 10⁶, dan 6,3× pada N = 10⁷.
* **Titik impas.** Korelasi: N\* ≤ 10⁴. FFT: N\* terletak di antara 10⁴ dan 10⁵.
* **Biaya transfer.** Pada FFT N = 10⁷, transfer H2D (42%) dan D2H (53%) menyumbang hampir seluruh waktu GPU, sedangkan kernel hanya 5%. Keuntungan GPU pada FFT dibatasi oleh PCIe, bukan oleh komputasi.
* **Kebenaran numerik.** Galat relatif ternormalisasi maksimum CPU 2,0×10⁻⁷ dan GPU 2,9×10⁻⁷, jauh di bawah ambang 10⁻⁴.

## 1. Spesifikasi lingkungan pengujian

Laptop kelompok tidak memiliki GPU NVIDIA diskrit, sehingga eksperimen dijalankan di dua mesin.
Perbandingan lintas mesin diizinkan oleh aturan TOR (Bagian 2, Topik A) dengan syarat spesifikasi
kedua mesin dilaporkan lengkap.

**Mesin CPU (lokal)**

| Komponen | Nilai |
|---|---|
| Prosesor | Intel Core i7-1185G7, 4 inti fisik, 8 thread logis, 3,00–4,80 GHz |
| RAM | 16 GB (MSI Summit E13 Flip Evo A11MT, Intel Core i7-1185G7) |
| Sistem operasi | Linux WSL2, Ubuntu 22.04.5 LTS |
| Python | 3.11.0rc1 (CPython, GIL aktif) |
| Pustaka | NumPy 2.2.6, SciPy 1.15.3, Numba 0.68.1, threadpoolctl 3.8.0 (lihat `requirements.lock`) |
| Kondisi daya | Terhubung ke pengisi daya, mode *Best Performance* |
| Thermal throttling | tidak terdeteksi (tidak ada log sensor suhu khusus selama run) |

**Mesin GPU (Google Colab)**

| Komponen | Nilai |
|---|---|
| GPU | NVIDIA Tesla T4 (Turing, 2.560 inti CUDA, VRAM 16 GB, 14,56 GB tersedia) |
| Runtime | CUDA Runtime 13.0, Linux (glibc 2.39) |
| Python | 3.13.18 |
| Pustaka | NumPy 2.4.6, CuPy 14.0.1 |

Versi Python, NumPy, dan CuPy di Colab mengikuti runtime terkelola Google Colab dan **berbeda** dari
lingkungan CPU lokal. Perbedaan ini dicatat secara eksplisit dan dibahas di Bagian 8.

## 2. Struktur repositori

```
.
├── README.md
├── requirements.lock                  # versi dependensi terkunci (lingkungan CPU)
├── requirements.txt                   # daftar dependensi (UTF-8)
├── download_verified_datasets.py      # skrip resmi dosen: verify (freeze hanya untuk dosen)
├── src/
│   └── rf_ops.py                      # FFT & korelasi sekuensial dan paralel (CPU)
├── tests/
│   └── test_correctness.py            # uji kebenaran (rel_error < 1e-4)
├── bench/
│   ├── run_all.sh                     # reproduksi seluruh eksperimen dengan satu perintah
│   ├── run_cpu.py                     # benchmark CPU: sekuensial + strong scaling p = 1, 2, 4, 8
│   ├── run_gpu.py                     # benchmark GPU T4: CUDA event, H2D / kernel / D2H terpisah
│   ├── run_frames_detection.py        # benchmark korelasi pada frame sintetis (throughput)
│   ├── detection_metrics.py           # metrik deteksi: energy detector (oracle), Pd & cek Pfa
│   ├── coldstart.py                   # cold-start (JIT, pool thread, plan & kernel GPU), proses baru tiap run
│   ├── plot_results.py                # grafik + ringkasan_statistik.txt (median, mean ± std)
│   └── colab_gpu_t4.ipynb             # notebook Colab untuk bagian GPU
├── results/
│   ├── cpu_benchmark.csv              # log mentah CPU (200 baris)
│   ├── gpu_t4_benchmark.csv           # log mentah GPU (40 baris)
│   ├── frames_detection_benchmark.csv # korelasi frame, CPU
│   ├── gpu_frames_detection.csv       # korelasi frame, GPU
│   ├── detection_energy.csv           # Pd per modulasi & SNR (dihasilkan detection_metrics.py)
│   ├── detection_pfa_check.csv        # verifikasi Pfa empiris dari derau murni
│   ├── coldstart_cpu.csv              # cold-start CPU (dihasilkan run_all.sh)
│   ├── coldstart_gpu.csv              # cold-start GPU (dihasilkan notebook)
│   ├── environment_gpu.txt                # spesifikasi lingkungan GPU (Colab T4)
│   ├── ringkasan_statistik.txt        # dihasilkan oleh plot_results.py
│   └── fig1..fig3 *.png               # grafik (300 DPI)
└── verified/
    ├── .gitignore
    └── topik_a/dataset_manifest.json  # manifest SHA-256 (berkas data TIDAK disertakan)
```

## 3. Prasyarat dan instalasi

Eksperimen CPU dijalankan di **Linux atau WSL2** dengan Python 3.11 atau lebih baru.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
```

Untuk bagian GPU, gunakan notebook `bench/colab_gpu_t4.ipynb` di Google Colab dengan runtime T4.
CuPy sudah tersedia di Colab, sehingga tidak perlu dipasang manual.

## 4. Data

Data mentah **tidak disertakan** di repositori, sesuai ketentuan dosen. Semua data bersifat sintetis.

| Berkas | Isi | SHA-256 (dari manifest) |
|---|---|---|
| `iq_stream_10M_complex64.npy` | Aliran I/Q QPSK, 8 sample/simbol, SNR 10 dB, 10⁷ sample, complex64 | `18691b6116bf9d87cd36403500097f6954828e0b1fa131f855d5ce2f97f01db7` |
| `frames_sintetis_N2x128.npz` | 15.000 frame (N, 2, 128): 5 modulasi linear × 6 SNR, pulsa persegi 8 sps, CFO & fase acak, AWGN | `5aead8abf08b37345d9fe68ba443e1720497303843da519abedfc60ad03b6eff` |

Data dibangkitkan oleh skrip resmi dosen `download_verified_datasets.py` (versi 2.0.0, benih acak 2026)
dan dibagikan sebagai folder `verified/`. Mahasiswa hanya memverifikasi, tidak membangkitkan ulang.

Cara menempatkan data, ada dua jalur:

* **(a) Data dosen (jalur utama, untuk hasil akhir).** Salin `iq_stream_10M_complex64.npy` dan `frames_sintetis_N2x128.npz` dari folder `verified/topik_a/` dosen ke `verified/topik_a/` di repositori. Lalu jalankan:
  ```bash
  python download_verified_datasets.py verify --topik A
  ```
  Hasilnya harus `Ringkasan: A=LOLOS`. Jika tidak, hasil tidak boleh dilaporkan.
* **(b) Bangkitkan ulang (uji reproduksibilitas).** Jalankan `freeze` ke folder sementara, jangan ke `verified/`, lalu salin hanya berkas data:
  ```bash
  python download_verified_datasets.py freeze --topik A --out /tmp/gen_verified
  cp /tmp/gen_verified/topik_a/*.np* verified/topik_a/
  ```
  Manifest asli di `verified/topik_a/dataset_manifest.json` tidak ditimpa, sehingga tetap menjadi pembanding SHA-256.

**Temuan reproduksibilitas.** Pada uji di container, aliran `iq_stream_10M_complex64.npy` dibangkitkan ulang dan hash-nya identik dengan manifest. Frame `frames_sintetis_N2x128.npz` juga identik pada tingkat isi array (`X`, `mod`, `snr`), tetapi SHA-256 berkas `.npz` berbeda karena byte arsip zip. Akibatnya, jalur (b) akan menampilkan `GAGAL` untuk `.npz` meskipun isinya sama. Untuk hasil akhir, gunakan jalur (a). Perbedaan ini sudah dicatat di Bagian 8.

Perintah `freeze` tanpa `--out` tidak boleh dijalankan di repositori, karena akan menimpa manifest dan membuat verifikasi kehilangan maknanya.

**Catatan RadioML.** Frame RadioML 2016.10A tidak digunakan, karena berkas aslinya tidak tersedia dalam
paket dosen. Frame sintetis hanya dipakai sebagai masukan benchmark dan dirangkai menjadi aliran panjang,
sesuai catatan dalam manifest. Hal ini dinyatakan secara eksplisit dalam paper.

## 5. Reproduksi

### 5.1 CPU (laptop / WSL2)

Setelah data terverifikasi, jalankan seluruh bagian CPU dengan satu perintah:

```bash
bash bench/run_all.sh
```

Skrip ini berurutan melakukan: verifikasi dataset → uji kebenaran → benchmark CPU → cold-start CPU →
korelasi frame CPU → grafik dan ringkasan statistik. Keluaran ditulis ke `results/`.

Perlu diketahui: `numba` membatasi jumlah thread maksimum sesuai jumlah core yang tersedia. Pada laptop
dengan 8 thread logis, nilai p = 8 dapat dijalankan tanpa masalah. Pada mesin dengan core lebih sedikit,
set `NUMBA_NUM_THREADS` secara eksplisit.

### 5.2 GPU (Google Colab)

Buka `bench/colab_gpu_t4.ipynb` di Colab, pilih runtime T4, lalu jalankan sel secara berurutan.
Notebook melakukan clone repositori dari `https://github.com/wangsit-coder/Kelompok4_UAS_PemrogramanParalel_TopikA.git`,
menyediakan data (jalur a dari Drive atau jalur b dengan regenerasi ke `/tmp`), memverifikasi SHA-256 terhadap
manifest asli, lalu menjalankan benchmark GPU, korelasi frame GPU, dan cold-start GPU. Sel verifikasi pada jalur (a)
harus menampilkan `LOLOS` sebelum benchmark dijalankan.

### 5.3 Menggabungkan hasil

Unduh zip hasil dari Colab, salin isinya ke `results/`, lalu jalankan:

```bash
python bench/plot_results.py
```

## 6. Metodologi singkat

* **Baseline absolut** T₁ = `numpy.fft` untuk FFT, dan Numba sekuensial satu thread untuk korelasi.
* **Baseline relatif** T₁ = versi paralel dengan p = 1. Metrik: S_rel(p) = T₁/Tₚ, E(p) = S_rel/p, dan fraksi serial Karp–Flatt e = (1/S − 1/p)/(1 − 1/p).
* **Penguncian thread.** `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, dan `NUMEXPR_NUM_THREADS` diset ke 1 sebelum pustaka dimuat. Jumlah thread Numba dan worker SciPy diatur per run.
* **Warm-up** dijalankan sebelum setiap pengukuran inti. Waktu cold-start (kompilasi JIT, inisialisasi pool, plan dan kernel GPU) dicatat terpisah oleh `bench/coldstart.py`, dengan setiap pengukuran dijalankan di proses baru.
* **Pengulangan.** Minimal 5 run per skenario. Laporan memakai median, dan mean ± std tersedia di `ringkasan_statistik.txt`.
* **Timer.** `time.perf_counter()` untuk CPU. `cp.cuda.Event` dengan `synchronize()` untuk GPU, dengan H2D, kernel, dan D2H diukur sebagai interval terpisah.
* **Kebenaran.** Galat relatif ternormalisasi ‖a − b‖/‖a‖ < 10⁻⁴ dicatat di kolom `rel_error` untuk setiap run. Uji unit (`tests/test_correctness.py`) memeriksa kriteria ini untuk N = 10⁴ dan 10⁵ pada p = 1, 2, 4, 8, serta uji dasar pada N = 5000.
* **Titik impas.** Di `fig1_loglog_breakeven.png`, N\* dihitung sebagai perpotongan rasio CPU paralel terbaik terhadap GPU total (termasuk PCIe). FFT: N\* ≈ 19.191 (interpolasi log-log antara 10⁴ dan 10⁵). Korelasi: N\* ≤ 10⁴ (sudah terbatas oleh sampel pertama).

## 7. Hasil (median, ms)

**CPU**

| Operasi | N | Sekuensial | p = 1 | p = 2 | p = 4 | p = 8 |
|---|---|---|---|---|---|---|
| FFT | 10⁴ | 0,213 | 0,169 | 0,144 | 0,160 | 0,125 |
| FFT | 10⁵ | 13,79 | 1,466 | 1,564 | 1,481 | 1,562 |
| FFT | 10⁶ | 56,34 | 16,95 | 16,98 | 19,92 | 24,15 |
| FFT | 10⁷ | 1341,9 | 323,5 | 346,0 | 439,9 | 580,2 |
| Korelasi | 10⁴ | 2,023 | 2,880 | 1,636 | 1,594 | 1,243 |
| Korelasi | 10⁵ | 27,04 | 28,80 | 15,34 | 12,03 | 9,799 |
| Korelasi | 10⁶ | 231,0 | 224,6 | 140,0 | 107,3 | 117,5 |
| Korelasi | 10⁷ | 2956,8 | 3082,3 | 2216,4 | 1626,8 | 1929,7 |

**GPU T4 dan perbandingan dengan CPU terbaik**

| Operasi | N | GPU total | H2D / kernel / D2H | CPU terbaik (p) | S_GPU |
|---|---|---|---|---|---|
| FFT | 10⁴ | 0,202 | 0,078 / 0,075 / 0,045 | 0,125 (8) | 0,62 |
| FFT | 10⁵ | 0,431 | 0,194 / 0,032 / 0,199 | 1,466 (1) | 3,40 |
| FFT | 10⁶ | 3,313 | 1,840 / 0,246 / 1,172 | 16,95 (1) | 5,12 |
| FFT | 10⁷ | 51,63 | 21,87 / 2,64 / 27,12 | 323,5 (1) | 6,27 |
| Korelasi | 10⁴ | 0,238 | 0,080 / 0,048 / 0,056 | 1,243 (8) | 5,23 |
| Korelasi | 10⁵ | 0,482 | 0,191 / 0,098 / 0,191 | 9,799 (8) | 20,34 |
| Korelasi | 10⁶ | 3,875 | 1,893 / 0,848 / 1,146 | 107,3 (4) | 27,70 |
| Korelasi | 10⁷ | 71,40 | 23,46 / 14,93 / 31,89 | 1626,8 (4) | 22,79 |

Komponen GPU (H2D + kernel + D2H) menjumlah 98–100% dari total untuk N ≥ 10⁵, yang menunjukkan
pengukuran sinkron dan tidak ada waktu yang hilang di luar tiga komponen tersebut.

**Korelasi frame (throughput, 1.920.000 sampel)**

| Platform | Median (ms) | Keterangan |
|---|---|---|
| CPU sekuensial | 65,36 | `np.correlate`, thread BLAS dikunci ke 1 |
| CPU paralel | 147,9 | Numba `prange`, p = 4 |
| GPU T4 | 9,29 | CuPy `RawKernel` |

Versi CPU paralel ternyata lebih lambat daripada baseline `np.correlate`. Baseline ini bukan versi
Numba sekuensial, sehingga perbandingannya tidak setara dan tidak dijadikan dasar kesimpulan skalabilitas.

**Metrik deteksi (energy detector, oracle).** Frame sintetis punya daya sinyal 1 dan daya derau N0 = 10^(−SNR/10);
konvensi ini sudah diverifikasi terhadap data (daya rata-rata frame sesuai 1 + N0 pada setiap SNR). Detektor
menghitung energi rata-rata 128 sampel dan membandingkannya dengan threshold dari distribusi Gamma derau murni
untuk Pfa = 0,01. Pd rata-rata per SNR (semua modulasi):

| SNR (dB) | −10 | −4 | 0 | 6 | 12 | 18 |
|---|---|---|---|---|---|---|
| Pd | 0,116 | 0,934 | 1,000 | 1,000 | 1,000 | 1,000 |

Pfa empiris dari 200.000 trial derau murni per SNR berada di 0,0099–0,0106, sehingga threshold terkalibrasi.
Detektor ini tidak membedakan modulasi, sebagaimana diharapkan dari energy detector. Angka Pd di atas adalah
**batas atas kinerja** karena daya derau diasumsikan diketahui (oracle).

**Karp–Flatt dan Amdahl.** Untuk korelasi N = 10⁵, p = 8, fraksi serial Karp–Flatt e = 0,25. Hukum Amdahl
dengan e tersebut memprediksi S ≈ 1/(0,25 + 0,75/8) = 2,91, dan nilai terukur 2,94 sangat dekat. Ini
menunjukkan bagian serial dan overhead paralel menjelaskan batas skalabilitas. Untuk FFT pada N = 10⁷,
e > 1 untuk p ≥ 2, yang menandakan overhead paralel lebih besar daripada manfaat komputasi.

## 8. Keterbatasan

1. **Lintas mesin.** CPU dan GPU dijalankan di mesin berbeda, dengan versi Python (3.11 vs. 3.13), NumPy (2.2.6 vs. 2.4.6), dan perangkat keras yang berbeda. S_GPU karena itu bersifat lintas platform.
2. **Core fisik terbatas.** Laptop hanya memiliki 4 inti fisik. Peningkatan dari p = 4 ke p = 8 hanya memanfaatkan hyper-threading, yang menjelaskan efisiensi yang turun pada p = 8.
3. **Data sintetis.** QPSK dengan AWGN belum mewakili sinyal RF nyata. Frame sintetis dirangkai untuk keperluan benchmarking.
4. **Kisi N kasar.** Hanya empat titik per dekade, sehingga titik impas FFT hanya diketahui dalam rentang 10⁴–10⁵. Pengujian pada N di antara kedua nilai tersebut akan mempersempit rentang ini.
5. **Detektor oracle.** Energy detector di `detection_metrics.py` mengasumsikan daya derau diketahui dari label SNR. Ini batas atas kinerja, bukan estimasi untuk sistem nyata. Detektor berbasis korelasi dengan template yang diketahui belum diuji, karena simbol acak dalam frame tidak memiliki referensi yang diketahui.
6. **Penyebab FFT tidak menskala belum diverifikasi.** Dugaan bandwidth memori belum diuji dengan profiling, sehingga di paper ditulis sebagai hipotesis.
7. **Baseline FFT.** `scipy.fft` dengan `workers=1` lebih cepat daripada `numpy.fft`. Karena itu Sabs FFT terhadap `numpy.fft` melebih-lebihkan keuntungan paralel. Perbedaan ini dilaporkan di paper.
8. **Verifikasi `.npz`.** Frame sintetis yang dibangkitkan ulang memiliki isi array yang sama, tetapi SHA-256 arsip `.npz` berbeda. Verifikasi byte-level terlalu ketat untuk berkas `.npz`. Hasil akhir memakai data asli dosen (jalur a).
9. **Kondisi laptop.** Tidak terdeteksi thermal throttling pada log run; pengujian dijalankan di MSI Summit E13 Flip Evo A11MT (RAM 16 GB, WSL2 Ubuntu 22.04.5, .venv aktif) dengan aplikasi latar belakang minimal.

## 9. Pernyataan penggunaan AI

Alat AI digunakan untuk membantu penyusunan skrip benchmark/plotting, audit kelengkapan artefak, dan penyuntingan bahasa dokumentasi serta draf paper. Seluruh eksekusi benchmark, verifikasi manifest, uji unit, angka hasil, dan naskah akhir diperiksa serta divalidasi manual oleh Kelompok 4. Data hasil uji tidak dibuat atau diubah oleh AI, dan data primer institusi tidak dimasukkan ke layanan AI pihak ketiga.
## 10. Sitasi dan lisensi

* Data sintetis dibangkitkan oleh `download_verified_datasets.py` v2.0.0 (dosen pengampu), benih acak 2026. Sitasi: paket data Proyek Akhir Pemrograman Paralel, Universitas Andalas, 2026.
* RadioML tidak digunakan. Jika dipakai di kemudian hari, sitasi O'Shea & West (2016) dan ikuti lisensi sumbernya.

## 11. Menjalankan tes

```bash
python -m unittest discover -s tests -v
```

Tes ini memeriksa FFT paralel untuk p = 1, 2, 4, 8 dan korelasi paralel terhadap sekuensial, dengan galat
di bawah 10⁻⁴.

**Cold-start GPU (median 5 proses baru, ms; `results/coldstart_gpu.csv`).** Inisialisasi konteks CUDA dan pembuatan plan cuFFT pada panggilan pertama sekitar 230 ms (panggilan kedua 0,31 ms). Kompilasi NVRTC untuk `RawKernel` sekitar 20 ms (panggilan kedua 0,25 ms). Biaya inisialisasi konteks CUDA bukan biaya per panggilan dalam aplikasi nyata.

<!-- MEMORY_PROFILE_SECTION -->
## Profil Memori (CPU & GPU)

Pengukuran memori dijalankan per konfigurasi dalam proses terisolasi melalui `bench/profile_memory.py` (dan dipanggil dari `bench/run_all.sh`):

- **CPU (WSL / laptop):** `results/memory_profile.csv` (mencatat `peak_rss_mb` via `ru_maxrss`; pada lingkungan tanpa GPU/CuPy, kolom `gpu_*` bernilai `0.0`).
- **GPU (Colab T4):** `results/memory_profile_gpu.csv` (berisi baris `mode == "gpu"` saja, mencatat metrik alokasi/pool memori GPU terpisah agar tidak menimpa hasil CPU WSL).

> **Catatan kolom waktu (`elapsed_ms`):** Nilai `elapsed_ms` pada `results/memory_profile.csv` dan `results/memory_profile_gpu.csv` **bukan** waktu benchmark resmi. Kolom tersebut memuat *overhead* eksekusi proses terisolasi, pemuatan/penyalinan data, dan sinkronisasi—sehingga tidak boleh disamakan dengan latensi/median benchmark utama.
<!-- /MEMORY_PROFILE_SECTION -->
