# Topik A — Akselerasi Pemrosesan Sinyal RF (CPU Multi-Core vs. GPU Tesla T4)

Repositori eksperimen dan *benchmarking* untuk mengevaluasi titik impas komputasi (*break-even point*) serta hambatan transfer memori PCIe antara komputasi paralel *multi-core* CPU dan akselerator GPU pada operasi pemrosesan sinyal RF *baseband* (FFT 1D dan korelasi geser kompleks `complex64`).

## 1. Spesifikasi Lingkungan Pengujian

Karena keterbatasan perangkat keras lokal yang tidak memiliki GPU diskrit NVIDIA, eksperimen dijalankan melintasi dua lingkungan terstandarisasi sesuai pengecualian aturan panduan proyek:

* **Mesin Lokal (CPU Multi-Core):**
  * **Prosesor:** Intel Core i7-1185G7 (4 inti fisik, 8 *thread* logis, frekuensi 3,00–4,80 GHz).
  * **Sistem Operasi:** Linux WSL2 (`Ubuntu 22.04.5 LTS`).
  * **Runtime & Pustaka:** Python `3.11.0rc1` (CPython standar dengan GIL aktif), NumPy `2.2.6`, SciPy, Numba, `threadpoolctl` (seluruh dependensi terkunci di `requirements.lock`).
  * **Kondisi Daya:** Laptop terhubung ke pengisi daya listrik dalam mode performa tertinggi (*Best Performance*).
* **Mesin Akselerator (GPU Diskrit):**
  * **Perangkat Keras:** Google Colab dengan **NVIDIA Tesla T4** (arsitektur Turing, 2.560 inti CUDA, memori VRAM 16 GB GDDR6 / 14,56 GB tersedia).
  * **Runtime & Pustaka:** Linux (Google Colab), CUDA Runtime `13.0`, **Python `3.13.18`**, **NumPy `2.4.6`**, dan **CuPy `14.0.1`**. *(Catatan: Versi Python, NumPy, dan CuPy pada lingkungan GPU mengikuti runtime terkelola Google Colab dan dicatat secara eksplisit berbeda dari `requirements.lock` lingkungan CPU lokal).*

## 2. Struktur Repositori
* `bench/run_cpu.py`: Pengujian CPU sekuensial (`numpy.fft`, `np.correlate`) dan *strong scaling* paralel ($p = 1, 2, 4, 8$) menggunakan `scipy.fft` dan Numba `prange` dengan penguncian *thread* BLAS/OpenMP.
* `bench/run_gpu.py`: Pengujian GPU Tesla T4 menggunakan `cupy.fft` dan CUDA `RawKernel` (`complex64`) dengan isolasi waktu 4 titik `cp.cuda.Event` + `synchronize()`.
* `bench/run_frames_detection.py`: Pengujian *throughput* komputasi korelasi menggunakan paket data frame `frames_sintetis_N2x128.npz` (rangkaian untuk keperluan *benchmarking*).
* `bench/colab_gpu_t4.ipynb`: Buku catatan eksekusi Google Colab T4 untuk reproduksi eksperimen GPU.
* `bench/plot_results.py`: Skrip pembuat grafik evaluasi dan ringkasan statistik otomatis (`results/ringkasan_statistik.txt`).
* `src/rf_ops.py`: Implementasi modul operasi sinyal RF.
* `tests/test_correctness.py`: Pengujian kebenaran numerik (`rel_error < 1e-4`).
* `results/`: Berkas keluaran log mentah CSV, ringkasan statistik, dan grafik resolusi tinggi (300 DPI).
* `verified/topik_a/dataset_manifest.json`: Manifes integritas dataset (SHA-256).

## 3. Instalasi & Verifikasi Dataset

Berkas biner dataset (`iq_stream_10M_complex64.npy` dan `frames_sintetis_N2x128.npz`) tidak disertakan di dalam repositori sesuai ketentuan panduan. Data dibangkitkan dan diverifikasi secara luring menggunakan paket skrip resmi dosen (`download_verified_datasets.py` v2.0.0, benih acak 2026) terhadap `verified/topik_a/dataset_manifest.json`:

```bash
python3.11 -m venv .venv_wsl
source .venv_wsl/bin/activate
pip install -r requirements.lock
python download_verified_datasets.py verify --topik A
