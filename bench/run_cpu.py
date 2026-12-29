import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import numpy as np
import pandas as pd
import scipy.fft
import numba
from numba import njit, prange

def fft_seq(x):
    return np.fft.fft(x)

def fft_par(x, p):
    return scipy.fft.fft(x, workers=p)

@njit(fastmath=False)
def corr_seq(x, h):
    N = len(x)
    M = len(h)
    out_len = N - M + 1
    out = np.empty(out_len, dtype=np.complex64)
    for i in range(out_len):
        acc = np.complex64(0.0 + 0.0j)
        for j in range(M):
            acc += x[i + j] * np.conj(h[j])
        out[i] = acc
    return out

@njit(parallel=True, fastmath=False)
def corr_par(x, h):
    N = len(x)
    M = len(h)
    out_len = N - M + 1
    out = np.empty(out_len, dtype=np.complex64)
    for i in prange(out_len):
        acc = np.complex64(0.0 + 0.0j)
        for j in range(M):
            acc += x[i + j] * np.conj(h[j])
        out[i] = acc
    return out

def rel_error(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))

data_path = "verified/topik_a/iq_stream_10M_complex64.npy"
stream = np.load(data_path).astype(np.complex64)

M_template = 128
template = stream[:M_template].copy()

sizes = [10_000, 100_000, 1_000_000, 10_000_000]
workers_list = [1, 2, 4, 8]
n_runs = 5
records = []

_ = corr_seq(stream[:1000], template)
numba.set_num_threads(2)
_ = corr_par(stream[:1000], template)

print("Mulai Benchmark CPU (Intel Core i7-1185G7)...")
for N in sizes:
    x = stream[:N]
    ref_fft = fft_seq(x)
    ref_corr = corr_seq(x, template)

    for r in range(1, n_runs + 1):
        t0 = time.perf_counter()
        out = fft_seq(x)
        t_ms = (time.perf_counter() - t0) * 1000.0
        records.append(["CPU_Sequential", "FFT", N, 1, r, t_ms, 0.0, t_ms, 0.0, rel_error(ref_fft, out)])

        t0 = time.perf_counter()
        out = corr_seq(x, template)
        t_ms = (time.perf_counter() - t0) * 1000.0
        records.append(["CPU_Sequential", "Correlation", N, 1, r, t_ms, 0.0, t_ms, 0.0, rel_error(ref_corr, out)])

    for p in workers_list:
        numba.set_num_threads(p)
        _ = fft_par(x, p)
        _ = corr_par(x, template)

        for r in range(1, n_runs + 1):
            t0 = time.perf_counter()
            out = fft_par(x, p)
            t_ms = (time.perf_counter() - t0) * 1000.0
            records.append(["CPU_Parallel", "FFT", N, p, r, t_ms, 0.0, t_ms, 0.0, rel_error(ref_fft, out)])

            t0 = time.perf_counter()
            out = corr_par(x, template)
            t_ms = (time.perf_counter() - t0) * 1000.0
            records.append(["CPU_Parallel", "Correlation", N, p, r, t_ms, 0.0, t_ms, 0.0, rel_error(ref_corr, out)])

    print(f"Selesai N = {N}")

os.makedirs("results", exist_ok=True)
cols = ["platform", "operasi", "N", "p", "run", "waktu_total_ms", "waktu_h2d_ms", "waktu_kernel_ms", "waktu_d2h_ms", "rel_error"]
df = pd.DataFrame(records, columns=cols)
df.to_csv("results/cpu_benchmark.csv", index=False)
print("Tersimpan di results/cpu_benchmark.csv! Max rel_error:", df["rel_error"].max())
