import argparse
import csv
import platform
from pathlib import Path
import numpy as np
import cupy as cp

# Kernel CUDA eksplisit untuk korelasi kompleks 1D (menjaga presisi complex64 / float2)
CORR_KERNEL_CODE = r"""
extern "C" __global__
void complex_correlate_valid(
    const float2* __restrict__ x,
    const float2* __restrict__ h,
    float2* __restrict__ y,
    int N,
    int M
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int out_len = N - M + 1;
    if (idx >= out_len) return;

    float sum_re = 0.0f;
    float sum_im = 0.0f;

    // np.correlate(x, h, mode='valid') menghitung sum_{k=0}^{M-1} x[idx + k] * conj(h[k])
    for (int k = 0; k < M; ++k) {
        float2 xv = x[idx + k];
        float2 hv = h[k];
        // (a + bi) * (c - di) = (ac + bd) + (bc - ad)i
        sum_re += xv.x * hv.x + xv.y * hv.y;
        sum_im += xv.y * hv.x - xv.x * hv.y;
    }
    y[idx] = make_float2(sum_re, sum_im);
}
"""

corr_kernel = cp.RawKernel(CORR_KERNEL_CODE, "complex_correlate_valid")


def gpu_correlate_valid(x_dev: cp.ndarray, h_dev: cp.ndarray) -> cp.ndarray:
    N = x_dev.size
    M = h_dev.size
    out_len = N - M + 1
    y_dev = cp.empty(out_len, dtype=cp.complex64)
    threads = 256
    blocks = (out_len + threads - 1) // threads
    corr_kernel((blocks,), (threads,), (x_dev, h_dev, y_dev, N, M))
    return y_dev


def measure_gpu_isolated(op_fn, x_host: np.ndarray, *extra_dev_args):
    ev_start = cp.cuda.Event()
    ev_h2d = cp.cuda.Event()
    ev_kern = cp.cuda.Event()
    ev_d2h = cp.cuda.Event()

    cp.cuda.Device().synchronize()

    # 1. Host to Device (H2D)
    ev_start.record()
    x_dev = cp.asarray(x_host)
    ev_h2d.record()

    # 2. Eksekusi Kernel GPU
    y_dev = op_fn(x_dev, *extra_dev_args)
    ev_kern.record()

    # 3. Device to Host (D2H)
    y_host = cp.asnumpy(y_dev)
    ev_d2h.record()

    ev_d2h.synchronize()

    t_h2d = float(cp.cuda.get_elapsed_time(ev_start, ev_h2d))
    t_kern = float(cp.cuda.get_elapsed_time(ev_h2d, ev_kern))
    t_d2h = float(cp.cuda.get_elapsed_time(ev_kern, ev_d2h))
    t_tot = float(cp.cuda.get_elapsed_time(ev_start, ev_d2h))

    return y_host, t_tot, t_h2d, t_kern, t_d2h


def get_env_specs():
    dev = cp.cuda.Device(0)
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    return {
        "gpu": props["name"].decode("utf-8"),
        "vram_gb": round(dev.mem_info[1] / (1024**3), 2),
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "cupy": cp.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "os": platform.platform(),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark GPU T4 Topik A (FFT & Correlation)")
    parser.add_argument("--data", type=Path, default=Path("verified/topik_a/iq_stream_10M_complex64.npy"))
    parser.add_argument("--out", type=Path, default=Path("results/gpu_t4_benchmark.csv"))
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    print("Spesifikasi Lingkungan GPU:", get_env_specs())
    stream = np.load(args.data)
    assert stream.dtype == np.complex64, f"Tipe data harus complex64, ditemukan {stream.dtype}"

    sizes = [10_000, 100_000, 1_000_000, 10_000_000]
    M = 128
    h_host = np.ascontiguousarray(stream[:M], dtype=np.complex64)
    h_dev = cp.asarray(h_host)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "platform", "operasi", "N", "p", "run",
        "waktu_total_ms", "waktu_h2d_ms", "waktu_kernel_ms", "waktu_d2h_ms", "rel_error"
    ]

    max_err = 0.0
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for N in sizes:
            x_host = np.ascontiguousarray(stream[:N], dtype=np.complex64)

            # Referensi CPU untuk uji kebenaran
            ref_fft = np.fft.fft(x_host)
            ref_corr = np.correlate(x_host, h_host, mode="valid")

            # --- 1. FFT ---
            # Warm-up (kompilasi & pembuatan plan cuFFT)
            _ = cp.fft.fft(cp.asarray(x_host))
            cp.cuda.Device().synchronize()

            for r in range(1, args.runs + 1):
                y_gpu, t_tot, t_h2d, t_kern, t_d2h = measure_gpu_isolated(cp.fft.fft, x_host)
                err = float(np.linalg.norm(ref_fft - y_gpu) / np.linalg.norm(ref_fft))
                assert err < 1e-4, f"FFT gagal uji kebenaran pada N={N}: {err}"
                max_err = max(max_err, err)

                writer.writerow({
                    "platform": "GPU_T4",
                    "operasi": "FFT",
                    "N": N,
                    "p": 1,
                    "run": r,
                    "waktu_total_ms": t_tot,
                    "waktu_h2d_ms": t_h2d,
                    "waktu_kernel_ms": t_kern,
                    "waktu_d2h_ms": t_d2h,
                    "rel_error": err,
                })

            # --- 2. CORRELATION ---
            # Warm-up (kompilasi NVRTC RawKernel)
            _ = gpu_correlate_valid(cp.asarray(x_host), h_dev)
            cp.cuda.Device().synchronize()

            for r in range(1, args.runs + 1):
                y_gpu, t_tot, t_h2d, t_kern, t_d2h = measure_gpu_isolated(
                    gpu_correlate_valid, x_host, h_dev
                )
                err = float(np.linalg.norm(ref_corr - y_gpu) / np.linalg.norm(ref_corr))
                assert err < 1e-4, f"Correlation gagal uji kebenaran pada N={N}: {err}"
                max_err = max(max_err, err)

                writer.writerow({
                    "platform": "GPU_T4",
                    "operasi": "Correlation",
                    "N": N,
                    "p": 1,
                    "run": r,
                    "waktu_total_ms": t_tot,
                    "waktu_h2d_ms": t_h2d,
                    "waktu_kernel_ms": t_kern,
                    "waktu_d2h_ms": t_d2h,
                    "rel_error": err,
                })

            print(f"Selesai GPU N = {N}")

    print(f"Tersimpan di {args.out}! Max rel_error: {max_err}")


if __name__ == "__main__":
    main()
