import argparse
import csv
import time
from pathlib import Path
import numpy as np
from numba import njit, prange, set_num_threads
from threadpoolctl import threadpool_limits

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

@njit(parallel=True)
def numba_corr_valid(x, h):
    N = x.shape[0]
    M = h.shape[0]
    out_len = N - M + 1
    y = np.empty(out_len, dtype=np.complex64)
    for i in prange(out_len):
        acc = np.complex64(0.0 + 0.0j)
        for k in range(M):
            acc += x[i + k] * np.conj(h[k])
        y[i] = acc
    return y

def load_concatenated_frames(npz_path: Path) -> np.ndarray:
    data = np.load(npz_path)
    X = data["X"]  # shape: (15000, 2, 128), float32
    iq_frames = X[:, 0, :] + 1j * X[:, 1, :]
    # Dirangkai menjadi aliran panjang (wajib dicatat di paper sebagai rangkaian untuk benchmarking)
    stream = np.ascontiguousarray(iq_frames.reshape(-1), dtype=np.complex64)
    return stream

def main():
    parser = argparse.ArgumentParser(description="Benchmark Korelasi & Deteksi pada frames_sintetis_N2x128.npz")
    parser.add_argument("--data", type=Path, default=Path("verified/topik_a/frames_sintetis_N2x128.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/frames_detection_benchmark.csv"))
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    stream = load_concatenated_frames(args.data)
    N = stream.size  # 1.920.000 sampel
    M = 128
    h = np.ascontiguousarray(stream[:M], dtype=np.complex64)

    ref = np.correlate(stream, h, mode="valid")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["platform", "dataset", "N", "p", "run", "waktu_total_ms", "waktu_h2d_ms", "waktu_kernel_ms", "waktu_d2h_ms", "rel_error"]

    mode = "a" if args.out.exists() and HAS_CUPY else "w"
    with open(args.out, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()

        if not HAS_CUPY:
            with threadpool_limits(limits=1):
                # 1. CPU Sequential
                for r in range(1, args.runs + 1):
                    t0 = time.perf_counter()
                    y_seq = np.correlate(stream, h, mode="valid")
                    dt = (time.perf_counter() - t0) * 1000.0
                    err = float(np.linalg.norm(ref - y_seq) / np.linalg.norm(ref))
                    writer.writerow({"platform": "CPU_Sequential", "dataset": "frames_N2x128_concat", "N": N, "p": 1, "run": r, "waktu_total_ms": dt, "waktu_h2d_ms": 0.0, "waktu_kernel_ms": dt, "waktu_d2h_ms": 0.0, "rel_error": err})

                # 2. CPU Parallel (p=4 inti fisik)
                set_num_threads(4)
                _ = numba_corr_valid(stream, h)  # warm-up JIT
                for r in range(1, args.runs + 1):
                    t0 = time.perf_counter()
                    y_par = numba_corr_valid(stream, h)
                    dt = (time.perf_counter() - t0) * 1000.0
                    err = float(np.linalg.norm(ref - y_par) / np.linalg.norm(ref))
                    assert err < 1e-4
                    writer.writerow({"platform": "CPU_Parallel", "dataset": "frames_N2x128_concat", "N": N, "p": 4, "run": r, "waktu_total_ms": dt, "waktu_h2d_ms": 0.0, "waktu_kernel_ms": dt, "waktu_d2h_ms": 0.0, "rel_error": err})
            print("Selesai benchmark CPU untuk frames_sintetis_N2x128.npz!")
        else:
            from run_gpu import gpu_correlate_valid, measure_gpu_isolated
            h_dev = cp.asarray(h)
            _ = gpu_correlate_valid(cp.asarray(stream), h_dev)  # warm-up
            cp.cuda.Device().synchronize()
            for r in range(1, args.runs + 1):
                y_gpu, t_tot, t_h2d, t_kern, t_d2h = measure_gpu_isolated(gpu_correlate_valid, stream, h_dev)
                err = float(np.linalg.norm(ref - y_gpu) / np.linalg.norm(ref))
                assert err < 1e-4
                writer.writerow({"platform": "GPU_T4", "dataset": "frames_N2x128_concat", "N": N, "p": 1, "run": r, "waktu_total_ms": t_tot, "waktu_h2d_ms": t_h2d, "waktu_kernel_ms": t_kern, "waktu_d2h_ms": t_d2h, "rel_error": err})
            print("Selesai benchmark GPU T4 untuk frames_sintetis_N2x128.npz!")

if __name__ == "__main__":
    main()
