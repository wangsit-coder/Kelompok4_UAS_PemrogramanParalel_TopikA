# Topik A — Akselerasi Pemrosesan Sinyal RF (CPU Multi-Core vs. GPU Tesla T4)

Repositori eksperimen dan *benchmarking* untuk mengevaluasi titik impas komputasi (*break-even point*) serta hambatan transfer memori PCIe antara komputasi paralel *multi-core* CPU dan akselerator GPU pada operasi pemrosesan sinyal RF *baseband* (FFT 1D dan korelasi geser kompleks `complex64`).

## 1. Spesifikasi Lingkungan Pengujian
* **Mesin Lokal (CPU):** Intel Core i7-1185G7 (4 inti fisik, 8 *thread* logis, 3,00–4,80 GHz), berjalan pada **Linux WSL2 (`Ubuntu 22.04.5 LTS`)**, **Python `3.11.0rc1`** (CPython dengan GIL aktif), terhubung ke sumber daya listrik dalam mode performa tinggi (*Best Performance*).
* **Mesin Akselerator (GPU):** Google Colab dengan **NVIDIA Tesla T4** (arsitektur Turing, 2.560 inti CUDA, VRAM 16 GB GDDR6 / 14,56 GB tersedia), *runtime* CUDA 13.0, CuPy.

## 2. Struktur Repositori
* `bench/run_cpu.py`: Pengujian CPU sekuensial (`numpy.fft`, `np.correlate`) dan *strong scaling* paralel ($p = 1, 2, 4, 8$) menggunakan `scipy.fft` dan Numba `prange` dengan penguncian *thread* BLAS/OpenMP.
* `bench/run_gpu.py`: Pengujian GPU Tesla T4 menggunakan `cupy.fft` dan CUDA `RawKernel` (`complex64`) dengan isolasi waktu 4 titik `cp.cuda.Event` + `synchronize()`.
* `bench/run_frames_detection.py`: Pengujian korelasi dan deteksi menggunakan paket data frame `frames_sintetis_N2x128.npz` (rangkaian untuk keperluan *benchmarking*).
* `bench/colab_gpu_t4.ipynb`: Buku catatan eksekusi Google Colab T4 untuk reproduksi eksperimen GPU.
* `bench/plot_results.py`: Skrip pembuat grafik evaluasi dan ringkasan statistik median.
* `src/rf_ops.py`: Implementasi modul operasi sinyal RF.
* `tests/test_correctness.py`: Pengujian kebenaran numerik (`rel_error < 1e-4`).
* `results/`: Berkas keluaran log mentah CSV, ringkasan statistik, dan grafik resolusi tinggi.
* `verified/topik_a/dataset_manifest.json`: Manifes integritas dataset (SHA-256).

## 3. Instalasi & Verifikasi Dataset
```bash
python3.11 -m venv .venv_wsl
source .venv_wsl/bin/activate
pip install -r requirements.lock
python download_verified_datasets.py verify --topik A
