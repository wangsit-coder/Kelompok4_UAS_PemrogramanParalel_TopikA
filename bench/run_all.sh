#!/usr/bin/env bash
# Reproduksi seluruh eksperimen Topik A dengan satu perintah.
#   bash bench/run_all.sh          # CPU saja (laptop / WSL2)
#   bash bench/run_all.sh --gpu    # CPU + GPU (butuh CuPy dan GPU NVIDIA)
# Prasyarat: venv Python 3.11+ dengan requirements.lock terpasang, dan folder
# verified/topik_a/ berisi berkas asli dari dosen (lihat README Bagian 3).
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=0
for arg in "$@"; do
  [[ "$arg" == "--gpu" ]] && GPU=1
done

echo "== 1. Verifikasi dataset (SHA-256 terhadap manifest) =="
python download_verified_datasets.py verify --topik A

echo "== 2. Uji kebenaran =="
python -m unittest discover -s tests -v

echo "== 3. Benchmark CPU (sekuensial + strong scaling p=1,2,4,8) =="
python bench/run_cpu.py

echo "== 4. Cold-start CPU (proses baru per pengukuran) =="
python bench/coldstart.py --out results/coldstart_cpu.csv

echo "== 5. Benchmark korelasi frame (throughput) CPU =="
python bench/run_frames_detection.py --out results/frames_detection_benchmark.csv

if [[ "$GPU" == "1" ]]; then
  echo "== 6. Benchmark GPU T4 (CUDA event, isolasi H2D/kernel/D2H) =="
  python bench/run_gpu.py --data verified/topik_a/iq_stream_10M_complex64.npy --out results/gpu_t4_benchmark.csv
  echo "== 7. Benchmark korelasi frame GPU =="
  PYTHONPATH=bench python bench/run_frames_detection.py --data verified/topik_a/frames_sintetis_N2x128.npz --out results/gpu_frames_detection.csv
  echo "== 8. Cold-start GPU =="
  python bench/coldstart.py --gpu-only --out results/coldstart_gpu.csv
fi

echo "== 5b. Metrik deteksi (energy detector, oracle): Pd per modulasi & SNR, cek Pfa =="
python bench/detection_metrics.py

echo "== Pembuatan grafik dan ringkasan statistik =="
# === PROFILE_MEMORY_INTEGRATION ===
echo "== 5c. Profil memori per konfigurasi (proses terisolasi) =="
MEM_GPU_FLAG=""
if [[ "${GPU:-0}" == "1" ]]; then
  MEM_GPU_FLAG="--include-gpu"
fi
python bench/profile_memory.py \
  --data-path verified/topik_a/iq_stream_10M_complex64.npy \
  --out results/memory_profile.csv \
  $MEM_GPU_FLAG
# === END PROFILE_MEMORY_INTEGRATION ===

python bench/plot_results.py
echo "Selesai. Hasil ada di results/."
