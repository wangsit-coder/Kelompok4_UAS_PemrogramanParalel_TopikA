"""
Metrik deteksi untuk frame sintetis Topik A (TOR: "uji korelasi dan deteksi").

Konvensi data (diverifikasi empiris, lihat README Bagian 8):
    daya sinyal  = 1
    daya derau   = N0 = 10^(-SNR/10)   (total kompleks, per sampel)

Detektor: energy detector pada M = 128 sampel,  E = (1/M) * sum |x_k|^2.
    H0 (hanya derau): E ~ Gamma(shape=M, scale=N0/M)   (eksak, analitik)
    H1 (sinyal + derau): E memiliki rata-rata 1 + N0

Threshold dipilih agar probabilitas false alarm Pfa = 1 - CDF(thr) = PFA_TARGET
dengan N0 yang sesuai SNR setiap frame.

PENTING: detektor ini adalah ORACLE. Daya derau N0 diasumsikan diketahui
(dari label SNR). Ini batas atas kinerja energy detector, bukan estimasi
untuk sistem nyata, yang harus memperkirakan derau sendiri.

Keluaran:
    results/detection_energy.csv   Pd per (modulasi, SNR) dan threshold
    results/detection_pfa_check.csv  Pfa empiris dari derau murni (verifikasi threshold)

Cara pakai (dari root repositori):
    python bench/detection_metrics.py
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import gamma

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO / "verified" / "topik_a" / "frames_sintetis_N2x128.npz"
M = 128            # sampel per frame
PFA_TARGET = 0.01  # probabilitas false alarm yang ditargetkan
SEED = 2026        # sama dengan benih data dosen


def threshold(n0: float, pfa: float = PFA_TARGET) -> float:
    """Threshold eksak untuk energy detector di bawah H0 (derau murni)."""
    return float(gamma.ppf(1.0 - pfa, a=M, scale=n0 / M))


def pfa_check(snr_values, trials: int, rng) -> list:
    """Verifikasi empiris: derau kompleks murni dengan N0 tiap SNR harus memberi Pfa ~ PFA_TARGET."""
    rows = []
    for snr in snr_values:
        n0 = 10 ** (-snr / 10.0)
        sigma = np.sqrt(n0 / 2.0)  # per dimensi
        thr = threshold(n0)
        false_alarms = 0
        chunk = 2000
        done = 0
        while done < trials:
            t = min(chunk, trials - done)
            noise = rng.normal(0, sigma, (t, M)) + 1j * rng.normal(0, sigma, (t, M))
            energy = (np.abs(noise) ** 2).mean(axis=1)
            false_alarms += int((energy > thr).sum())
            done += t
        rows.append({
            "snr": int(snr),
            "n0": round(n0, 6),
            "threshold": round(thr, 6),
            "pfa_target": PFA_TARGET,
            "pfa_empiris": round(false_alarms / trials, 5),
            "trials": trials,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Metrik deteksi energy detector (oracle) Topik A")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=REPO / "results")
    parser.add_argument("--pfa-trials", type=int, default=200_000)
    args = parser.parse_args()

    d = np.load(args.data)
    X, mod, snr = d["X"], d["mod"], d["snr"]
    power = (X[:, 0, :].astype(np.float64) ** 2 + X[:, 1, :].astype(np.float64) ** 2).mean(axis=1)

    snr_values = sorted(set(int(s) for s in snr.tolist()))
    mods = sorted(set(str(m) for m in mod.tolist()))

    # 1. Pd per (modulasi, SNR), threshold dari N0 untuk SNR tersebut
    det_rows = []
    for m in mods:
        for s in snr_values:
            sel = (mod == m) & (snr == s)
            n = int(sel.sum())
            thr = threshold(10 ** (-s / 10.0))
            pd = float((power[sel] > thr).mean()) if n else float("nan")
            det_rows.append({
                "modulasi": m,
                "snr": s,
                "n_frame": n,
                "threshold": round(thr, 6),
                "pd": round(pd, 5),
                "pfa_target": PFA_TARGET,
            })

    # 2. Pd rata-rata per SNR (semua modulasi)
    avg_rows = []
    for s in snr_values:
        sel = snr == s
        thr = threshold(10 ** (-s / 10.0))
        avg_rows.append({"snr": s, "n_frame": int(sel.sum()),
                         "pd": round(float((power[sel] > thr).mean()), 5)})

    # 3. Verifikasi Pfa dengan derau murni (seed tetap)
    rng = np.random.default_rng(SEED)
    pfa_rows = pfa_check(snr_values, args.pfa_trials, rng)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "detection_energy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(det_rows[0].keys()))
        w.writeheader()
        w.writerows(det_rows)
    with open(args.out_dir / "detection_pfa_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pfa_rows[0].keys()))
        w.writeheader()
        w.writerows(pfa_rows)

    print("Pd rata-rata per SNR (semua modulasi, Pfa target = %.2f, detektor oracle):" % PFA_TARGET)
    for r in avg_rows:
        print(f"  SNR {r['snr']:>4} dB   n={r['n_frame']:>5}   Pd = {r['pd']:.4f}")
    print("\nVerifikasi Pfa empiris (derau murni):")
    for r in pfa_rows:
        print(f"  SNR {r['snr']:>4} dB   Pfa target = {r['pfa_target']:.3f}   empiris = {r['pfa_empiris']:.4f}")
    print(f"\nTersimpan: {args.out_dir / 'detection_energy.csv'} dan {args.out_dir / 'detection_pfa_check.csv'}")


if __name__ == "__main__":
    main()
