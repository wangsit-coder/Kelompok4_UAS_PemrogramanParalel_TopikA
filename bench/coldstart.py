"""
Pengukuran cold-start (dicatat terpisah dari waktu inti, sesuai Bagian 4 butir 4 TOR).

Setiap pengukuran dijalankan di PROSES BARU agar kompilasi JIT Numba, inisialisasi
pool thread scipy, pembuatan plan cuFFT, dan kompilasi NVRTC benar-benar terhitung.

Cara pakai (dari root repositori):
    python bench/coldstart.py                 # CPU saja
    python bench/coldstart.py --gpu           # CPU + GPU (butuh CuPy & GPU NVIDIA)
    python bench/coldstart.py --gpu-only --out results/coldstart_gpu.csv   # Colab
    python bench/coldstart.py --runs 5 --out results/coldstart.csv

Keluaran CSV: task, p, run, t_first_ms, t_second_ms, cold_overhead_ms
    t_first_ms        : panggilan pertama di proses baru (termasuk cold-start)
    t_second_ms       : panggilan kedua di proses yang sama (warm)
    cold_overhead_ms  : t_first_ms - t_second_ms
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "verified" / "topik_a" / "iq_stream_10M_complex64.npy"
N_PROBE = 10_000  # ukuran kecil agar waktu didominasi cold-start, bukan komputasi
M_TEMPLATE = 128

CPU_TASKS = [("numba_corr", p) for p in (1, 2, 4, 8)] + [("scipy_fft", p) for p in (1, 2, 4, 8)]
GPU_TASKS = [("cupy_fft", 1), ("cupy_rawkernel", 1)]


def child(task: str, p: int) -> dict:
    """Jalankan satu pengukuran di proses ini (proses baru dibuat oleh induk)."""
    # Kunci thread numerik sebelum pustaka dimuat, sama seperti run_cpu.py
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"

    import time
    import numpy as np

    sys.path.insert(0, str(REPO / "src"))
    stream = np.load(DATA, mmap_mode="r")[:N_PROBE].astype(np.complex64)
    h = np.ascontiguousarray(stream[:M_TEMPLATE], dtype=np.complex64)

    def timed(fn):
        t0 = time.perf_counter()
        fn()
        return (time.perf_counter() - t0) * 1000.0

    if task == "numba_corr":
        import numba
        from rf_ops import correlate_parallel_cpu
        numba.set_num_threads(p)
        first = timed(lambda: correlate_parallel_cpu(stream, h))
        second = timed(lambda: correlate_parallel_cpu(stream, h))

    elif task == "scipy_fft":
        import scipy.fft
        first = timed(lambda: scipy.fft.fft(stream, workers=p))
        second = timed(lambda: scipy.fft.fft(stream, workers=p))

    elif task == "cupy_fft":
        import cupy as cp

        def run():
            x = cp.asarray(stream)  # termasuk inisialisasi konteks CUDA di panggilan pertama
            cp.fft.fft(x)
            cp.cuda.Device().synchronize()

        first = timed(run)
        second = timed(run)

    elif task == "cupy_rawkernel":
        import cupy as cp
        from run_gpu import gpu_correlate_valid  # noqa: E402 (butuh cupy)

        h_dev = cp.asarray(h)

        def run():
            gpu_correlate_valid(cp.asarray(stream), h_dev)
            cp.cuda.Device().synchronize()

        first = timed(run)  # kompilasi NVRTC RawKernel terjadi di sini
        second = timed(run)

    else:
        raise ValueError(f"task tidak dikenal: {task}")

    return {"t_first_ms": first, "t_second_ms": second}


def run_child(task: str, p: int, runs: int, rows: list, gpu: bool):
    for r in range(1, runs + 1):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", task, "--p", str(p)]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
        if proc.returncode != 0:
            raise RuntimeError(f"Pengukuran {task} p={p} run={r} gagal:\n{proc.stderr}")
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        rows.append({
            "task": task,
            "p": p,
            "run": r,
            "t_first_ms": round(result["t_first_ms"], 3),
            "t_second_ms": round(result["t_second_ms"], 3),
            "cold_overhead_ms": round(result["t_first_ms"] - result["t_second_ms"], 3),
        })
        print(f"[{task} p={p} run={r}] first={result['t_first_ms']:.2f} ms  second={result['t_second_ms']:.2f} ms", flush=True)


def main():
    if "--child" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--child", required=True)
        parser.add_argument("--p", type=int, default=1)
        args = parser.parse_args()
        print(json.dumps(child(args.child, args.p)))
        return

    parser = argparse.ArgumentParser(description="Cold-start benchmark Topik A")
    parser.add_argument("--runs", type=int, default=5, help="jumlah proses baru per pengukuran")
    parser.add_argument("--gpu", action="store_true", help="sertakan pengukuran GPU (CuPy)")
    parser.add_argument("--gpu-only", action="store_true", help="hanya pengukuran GPU (untuk Colab)")
    parser.add_argument("--out", type=Path, default=REPO / "results" / "coldstart.csv")
    args = parser.parse_args()

    if args.gpu_only:
        args.gpu = True
        tasks = GPU_TASKS
    else:
        tasks = CPU_TASKS + (GPU_TASKS if args.gpu else [])
    rows: list = []
    for task, p in tasks:
        run_child(task, p, args.runs, rows, args.gpu)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Tersimpan di {args.out} ({len(rows)} baris)")


if __name__ == "__main__":
    main()
