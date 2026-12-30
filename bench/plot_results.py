import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

cpu = pd.read_csv("results/cpu_benchmark.csv")
gpu = pd.read_csv("results/gpu_t4_benchmark.csv")

# Samakan label operasi agar cocok antara CPU dan GPU
gpu["operasi"] = gpu["operasi"].replace({"Korelasi": "Correlation"})

cpu_med = cpu.groupby(["platform", "operasi", "N", "p"], as_index=False)["waktu_total_ms"].median()
gpu_med = gpu[gpu["platform"] == "GPU_T4"].groupby(["operasi", "N"], as_index=False)[
    ["waktu_total_ms", "waktu_h2d_ms", "waktu_kernel_ms", "waktu_d2h_ms"]
].median()

print("=== 1. RINGKASAN METRIK CPU (MEDIAN) ===")
for op in ["FFT", "Correlation"]:
    for N in [10_000, 100_000, 1_000_000, 10_000_000]:
        t_seq = cpu_med[(cpu_med["platform"]=="CPU_Sequential") & (cpu_med["operasi"]==op) & (cpu_med["N"]==N)]["waktu_total_ms"].values[0]
        t_p1 = cpu_med[(cpu_med["platform"]=="CPU_Parallel") & (cpu_med["operasi"]==op) & (cpu_med["N"]==N) & (cpu_med["p"]==1)]["waktu_total_ms"].values[0]
        for p in [1, 2, 4, 8]:
            tp = cpu_med[(cpu_med["platform"]=="CPU_Parallel") & (cpu_med["operasi"]==op) & (cpu_med["N"]==N) & (cpu_med["p"]==p)]["waktu_total_ms"].values[0]
            s_abs = t_seq / tp
            s_rel = t_p1 / tp
            eff = s_rel / p
            kf = ((1/s_rel - 1/p) / (1 - 1/p)) if p > 1 else np.nan
            print(f"{op:11s} | N={N:8d} | p={p} | T={tp:8.3f} ms | S_abs={s_abs:5.2f}x | S_rel={s_rel:5.2f}x | E={eff:4.2f} | e_KF={kf:6.4f}")

print("\n=== 2. RINGKASAN GPU T4 vs CPU TERBAIK (MEDIAN) ===")
for op in ["FFT", "Correlation"]:
    for N in [10_000, 100_000, 1_000_000, 10_000_000]:
        t_seq = cpu_med[(cpu_med["platform"]=="CPU_Sequential") & (cpu_med["operasi"]==op) & (cpu_med["N"]==N)]["waktu_total_ms"].values[0]
        t_cpu_best = cpu_med[(cpu_med["platform"]=="CPU_Parallel") & (cpu_med["operasi"]==op) & (cpu_med["N"]==N)]["waktu_total_ms"].min()
        g_row = gpu_med[(gpu_med["operasi"]==op) & (gpu_med["N"]==N)].iloc[0]
        sp_vs_seq = t_seq / g_row["waktu_total_ms"]
        sp_vs_cpu = t_cpu_best / g_row["waktu_total_ms"]
        print(f"{op:11s} | N={N:8d} | CPU_Seq={t_seq:8.3f} | CPU_Best={t_cpu_best:8.3f} | GPU_Tot={g_row['waktu_total_ms']:7.3f} (H2D={g_row['waktu_h2d_ms']:.3f}, Kern={g_row['waktu_kernel_ms']:.3f}, D2H={g_row['waktu_d2h_ms']:.3f}) | vs_CPU_Best={sp_vs_cpu:6.2f}x")


import math as _math
def breakeven_N(sizes, cpu_best, gpu_total):
    """N* = ukuran di mana GPU (total, termasuk PCIe) mulai lebih cepat dari CPU terbaik.
    Interpolasi log-log antara dua titik. Mengembalikan (N_star, status)."""
    ratio = [c / g for c, g in zip(cpu_best, gpu_total)]  # >1: GPU lebih cepat
    for i, r in enumerate(ratio):
        if r >= 1.0:
            if i == 0:
                return sizes[0], "le"          # N* <= sizes[0]
            x0, x1 = _math.log(sizes[i-1]), _math.log(sizes[i])
            y0, y1 = _math.log(ratio[i-1]), _math.log(ratio[i])
            xt = x0 - y0 * (x1 - x0) / (y1 - y0)
            return _math.exp(xt), "interp"
    return None, "none"

# Grafik 1: Log-Log Waktu vs N + Break-Even
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
for idx, op in enumerate(["FFT", "Correlation"]):
    ax = axes[idx]
    sizes = [10_000, 100_000, 1_000_000, 10_000_000]
    t_seq = [cpu_med[(cpu_med["platform"]=="CPU_Sequential") & (cpu_med["operasi"]==op) & (cpu_med["N"]==n)]["waktu_total_ms"].values[0] for n in sizes]
    t_cpu_best = [cpu_med[(cpu_med["platform"]=="CPU_Parallel") & (cpu_med["operasi"]==op) & (cpu_med["N"]==n)]["waktu_total_ms"].min() for n in sizes]
    g_sub = gpu_med[gpu_med["operasi"]==op].sort_values("N")

    ax.loglog(sizes, t_seq, "o--", label="CPU Sekuensial (1 thread)")
    ax.loglog(sizes, t_cpu_best, "s-", label="CPU Paralel Terbaik (i7-1185G7)")
    ax.loglog(g_sub["N"], g_sub["waktu_total_ms"], "^-", label="GPU T4 (Total + PCIe H2D/D2H)")
    ax.loglog(g_sub["N"], g_sub["waktu_kernel_ms"], "v:", label="GPU T4 (Kernel Saja)")
    gpu_tot_at = g_sub.set_index("N")["waktu_total_ms"].reindex(sizes).values
    n_star, status = breakeven_N(sizes, t_cpu_best, gpu_tot_at)
    if status == "le":
        ax.axvline(sizes[0], color="gray", ls=":", lw=1.2)
        ax.text(sizes[0], 0.93, " N* <= 1e4", transform=ax.get_xaxis_transform(), fontsize=8, color="dimgray")
    elif status == "interp":
        ax.axvline(n_star, color="gray", ls=":", lw=1.2)
        ax.text(n_star, 0.93, f" N* ~ {n_star:,.0f}", transform=ax.get_xaxis_transform(), fontsize=8, color="dimgray")
    else:
        ax.text(0.02, 0.93, "GPU tidak pernah lebih cepat", transform=ax.transAxes, fontsize=8, color="dimgray")
    ax.set_title(f"Waktu Eksekusi vs. Ukuran Sampel ({op})")
    ax.set_xlabel("Ukuran Sampel N (log)")
    ax.set_ylabel("Waktu Median (ms, log)")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("results/fig1_loglog_breakeven.png")

# Grafik 2: Strong Scaling Speedup CPU
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)
for idx, op in enumerate(["FFT", "Correlation"]):
    ax = axes[idx]
    ps = [1, 2, 4, 8]
    ax.plot(ps, ps, "k--", label="Speedup Ideal (Linear)")
    for n in [10_000, 100_000, 1_000_000, 10_000_000]:
        t1 = cpu_med[(cpu_med["platform"]=="CPU_Parallel") & (cpu_med["operasi"]==op) & (cpu_med["N"]==n) & (cpu_med["p"]==1)]["waktu_total_ms"].values[0]
        sp = [t1 / cpu_med[(cpu_med["platform"]=="CPU_Parallel") & (cpu_med["operasi"]==op) & (cpu_med["N"]==n) & (cpu_med["p"]==p)]["waktu_total_ms"].values[0] for p in ps]
        ax.plot(ps, sp, "o-", label=f"N = {n:,}")
    ax.set_title(f"Strong Scaling Speedup Relatif CPU ({op})")
    ax.set_xlabel("Jumlah Worker / Thread (p)")
    ax.set_ylabel("Speedup Relatif S_rel(p)")
    ax.set_xticks(ps)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_ylim(0, 114)
plt.tight_layout()
plt.savefig("results/fig2_cpu_speedup.png")

# Grafik 3: Breakdown Waktu GPU (H2D vs Kernel vs D2H)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)
for idx, op in enumerate(["FFT", "Correlation"]):
    ax = axes[idx]
    g_sub = gpu_med[gpu_med["operasi"]==op].sort_values("N")
    x_lbl = [f"{n:.0e}" for n in g_sub["N"]]
    tot = g_sub["waktu_total_ms"].values
    h2d_pct = g_sub["waktu_h2d_ms"].values / tot * 100
    kern_pct = g_sub["waktu_kernel_ms"].values / tot * 100
    d2h_pct = g_sub["waktu_d2h_ms"].values / tot * 100

    ax.bar(x_lbl, h2d_pct, label="H2D Transfer (PCIe)")
    ax.bar(x_lbl, kern_pct, bottom=h2d_pct, label="Eksekusi Kernel GPU")
    ax.bar(x_lbl, d2h_pct, bottom=h2d_pct+kern_pct, label="D2H Transfer (PCIe)")
    ax.set_title(f"Proporsi Waktu Eksekusi GPU T4 ({op})")
    ax.set_xlabel("Ukuran Sampel N")
    ax.set_ylabel("Persentase Waktu Total (%)")
    ax.set_ylim(0, 114)
plt.tight_layout()
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True)
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig("results/fig3_gpu_breakdown.png")
print("\nGrafik selesai disimpan di results/fig1..fig3.png!")


# Otomatis tulis ringkasan lengkap (Median & Mean +- Std) ke results/ringkasan_statistik.txt
lines = []
for name, path in [("CPU", "results/cpu_benchmark.csv"), ("GPU", "results/gpu_t4_benchmark.csv")]:
    df_sub = pd.read_csv(path)
    grp = df_sub.groupby(["platform", "operasi", "N", "p"])["waktu_total_ms"].agg(["median", "mean", "std"]).reset_index()
    lines.append(f"\n=== {name} (MEDIAN & MEAN +- STD) ===")
    for _, r in grp.iterrows():
        pl, op, n, p = r["platform"], r["operasi"], int(r["N"]), int(r["p"])
        med, m, s = r["median"], r["mean"], r["std"]
        lines.append(f"{pl:14s} | {op:11s} | N={n:8d} | p={p} | Med={med:8.3f} | Mean+-Std={m:8.3f} +- {s:6.3f}")

with open("results/ringkasan_statistik.txt", "w", encoding="utf-8") as out_f:
    out_f.write("\n".join(lines).strip() + "\n")
print("Ringkasan statistik otomatis diperbarui di results/ringkasan_statistik.txt!")
