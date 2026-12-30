import argparse, csv, json, os, platform, resource, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def ru_maxrss_mb() -> float:
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss / (1024.0 ** 2) if platform.system() == "Darwin" else rss / 1024.0

def cupy_stats():
    try:
        import cupy as cp
        pool = cp.get_default_memory_pool()
        return True, int(pool.used_bytes()), int(pool.total_bytes()), cp
    except Exception:
        return False, 0, 0, None
def run_worker(mode, op, n, p, data_path):
    import numpy as np
    ok, pre_u, pre_t, cp = cupy_stats()
    peak_u, peak_t = pre_u, pre_t
    t0 = time.perf_counter()

    if mode in ("cpu_seq", "cpu_par"):
        if mode == "cpu_par":
            import numba
            cap = int(getattr(numba.config, "NUMBA_DEFAULT_NUM_THREADS", os.cpu_count() or 1))
            p = max(1, min(p, cap))
            numba.set_num_threads(p)
        x = np.load(data_path, mmap_mode="r")[:n].astype(np.complex64, copy=True)
        _ = np.fft.fft(x) if op == "fft" else np.correlate(x, x[: min(128, n)].conj(), mode="same")
        post_u = post_t = 0
    elif mode == "gpu":
        if not ok or cp is None:
            raise RuntimeError("CuPy tidak tersedia untuk mode gpu")
        pool = cp.get_default_memory_pool()
        pool.free_all_blocks()
        pre_u, pre_t = int(pool.used_bytes()), int(pool.total_bytes())
        dx = cp.asarray(np.load(data_path, mmap_mode="r")[:n].astype(np.complex64, copy=False))
        peak_u, peak_t = max(peak_u, int(pool.used_bytes())), max(peak_t, int(pool.total_bytes()))
        _ = cp.fft.fft(dx) if op == "fft" else cp.correlate(dx, dx[: min(128, n)].conj(), mode="same")
        cp.cuda.Stream.null.synchronize()
        post_u, post_t = int(pool.used_bytes()), int(pool.total_bytes())
        peak_u, peak_t = max(peak_u, post_u), max(peak_t, post_t)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "mode": mode, "op": op, "N": n, "p": p,
        "elapsed_ms": round(ms, 3), "peak_rss_mb": round(ru_maxrss_mb(), 3),
        "gpu_used_before_mb": round(pre_u / 1048576, 3), "gpu_total_before_mb": round(pre_t / 1048576, 3),
        "gpu_used_after_mb": round(post_u / 1048576, 3), "gpu_total_after_mb": round(post_t / 1048576, 3),
        "gpu_peak_used_mb": round(peak_u / 1048576, 3), "gpu_peak_total_mb": round(peak_t / 1048576, 3),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--mode", choices=["cpu_seq", "cpu_par", "gpu"])
    ap.add_argument("--op", choices=["fft", "corr"])
    ap.add_argument("--n", type=int)
    ap.add_argument("--p", type=int, default=1)
    ap.add_argument("--data-path", default=str(ROOT / "verified/topik_a/iq_stream_10M_complex64.npy"))
    ap.add_argument("--sizes", nargs="+", type=int, default=[10000, 100000, 1000000, 10000000])
    ap.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--include-gpu", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results/memory_profile.csv"))
    args = ap.parse_args()

    if args.worker:
        print(json.dumps(run_worker(args.mode, args.op, args.n, args.p, args.data_path)))
        return

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfgs = [("cpu_seq", op, n, 1) for n in args.sizes for op in ("fft", "corr")]
    cfgs += [("cpu_par", op, n, p) for n in args.sizes for op in ("fft", "corr") for p in args.workers]
    if args.include_gpu:
        cfgs += [("gpu", op, n, 1) for n in args.sizes for op in ("fft", "corr")]

    rows = []
    for mode, op, n, p in cfgs:
        r = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", "--mode", mode, "--op", op, "--n", str(n), "--p", str(p), "--data-path", args.data_path],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            rows.append({"mode": mode, "op": op, "N": n, "p": p, "status": f"err:{r.returncode}", "error": (r.stderr.strip().splitlines() or ["err"])[-1]})
        else:
            d = json.loads(r.stdout.strip().splitlines()[-1])
            d.update({"status": "ok", "error": ""})
            rows.append(d)

    cols = ["mode","op","N","p","status","elapsed_ms","peak_rss_mb","gpu_used_before_mb","gpu_total_before_mb","gpu_used_after_mb","gpu_total_after_mb","gpu_peak_used_mb","gpu_peak_total_mb","error"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"Tersimpan di {out} ({len(rows)} baris)")

if __name__ == "__main__":
    main()
