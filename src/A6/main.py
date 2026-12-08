# 0. THƯ VIỆN
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")                      
import matplotlib.pyplot as plt

# 1. ĐƯỜNG DẪN 

SRC_DIR  = Path.cwd()                   

PROC_DIR = SRC_DIR / "processed_data" / "A6_mo_phong"
OUT_DIR  = SRC_DIR / "output"  / "A6"
OUT_DIR.mkdir(parents=True, exist_ok=True)

POP_PATH = PROC_DIR / "paired_centered_population.csv"
SIM_PATH = PROC_DIR / "paired_simulation_samples_R1000.csv"

# 2. ĐỌC DỮ LIỆU QUẦN THỂ (dùng để tính thông số lý thuyết)

pop = pd.read_csv(POP_PATH)
fy_pop = pop["F_Y"].to_numpy()
fx_pop = pop["F_X"].to_numpy()

N_pop       = len(pop)
mean_fy     = fy_pop.mean()
mean_fx     = fx_pop.mean()
var_fy      = np.var(fy_pop, ddof=1)
var_fx      = np.var(fx_pop, ddof=1)
cov_fx_fy   = np.cov(fy_pop, fx_pop, ddof=1)[0, 1]
corr_fx_fy  = cov_fx_fy / np.sqrt(var_fy * var_fx)
var_paired  = var_fy + var_fx - 2.0 * cov_fx_fy   # Var(D)
var_welch   = var_fy + var_fx                       # Var(Y) + Var(X)

#convert to dataframe and save to csv
pop_df = pd.DataFrame({
    "N_pop": [N_pop],
    "mean_fy": [mean_fy],
    "mean_fx": [mean_fx],
    "var_fy": [var_fy],
    "var_fx": [var_fx],
    "cov_fx_fy": [cov_fx_fy],
    "corr_fx_fy": [corr_fx_fy],
    "var_paired": [var_paired],
    "var_welch": [var_welch],
    "ti_so_welch_paired": [var_welch / var_paired]
})

pop_df.to_csv(OUT_DIR / "quy_hoach_thong_so_quan_the.csv", index=False)

# 3. MÔ PHỎNG MONTE CARLO

sim = pd.read_csv(SIM_PATH)
alpha = 0.05

detail_records  = []
summary_records = []

for n_size in sorted(sim["n"].unique()):
    sub = sim[sim["n"] == n_size]
    R = sub["replication"].nunique()

    rej_paired = 0
    rej_welch  = 0
    var_d_list = []
    var_w_list = []

    for r_id in range(1, R + 1):
        block = sub[sub["replication"] == r_id]
        ys = block["F_Y"].to_numpy()
        xs = block["F_X"].to_numpy()
        ds = ys - xs

        #  Paired t-test 
        t_p, p_p = stats.ttest_rel(ys, xs)

        #  Welch t-test (cố ý bỏ ghép, coi như 2 mẫu độc lập) 
        t_w, p_w = stats.ttest_ind(ys, xs, equal_var=False)

        rp = int(p_p < alpha)
        rw = int(p_w < alpha)
        rej_paired += rp
        rej_welch  += rw

        s2_d = np.var(ds, ddof=1)
        s2_w = np.var(ys, ddof=1) + np.var(xs, ddof=1)
        var_d_list.append(s2_d)
        var_w_list.append(s2_w)

        detail_records.append({
            "n":               n_size,
            "replication":     r_id,
            "mean_D":          round(ds.mean(), 6),
            "var_D_paired":    round(s2_d, 4),
            "var_welch":       round(s2_w, 4),
            "t_paired":        round(float(t_p), 4),
            "p_paired":        round(float(p_p), 6),
            "reject_paired":   rp,
            "t_welch":         round(float(t_w), 4),
            "p_welch":         round(float(p_w), 6),
            "reject_welch":    rw,
        })

    #  Tổng hợp theo cỡ mẫu 
    rate_p   = rej_paired / R
    rate_w   = rej_welch  / R
    se_mc_p  = np.sqrt(rate_p * (1 - rate_p) / R)
    se_mc_w  = np.sqrt(rate_w * (1 - rate_w) / R)

    summary_records.append({
        "n":                    n_size,
        "R":                    R,
        "reject_rate_paired":   round(rate_p, 4),
        "SE_MC_paired":         round(se_mc_p, 4),
        "reject_rate_welch":    round(rate_w, 4),
        "SE_MC_welch":          round(se_mc_w, 4),
        "mean_var_D_paired":    round(np.mean(var_d_list), 4),
        "mean_var_welch":       round(np.mean(var_w_list), 4),
        "theo_var_paired":      round(var_paired, 4),
        "theo_var_welch":       round(var_welch, 4),
    })

# 4. XUẤT KẾT QUẢ

detail_df  = pd.DataFrame(detail_records)
summary_df = pd.DataFrame(summary_records)

detail_df.to_csv(OUT_DIR  / "monte_carlo_detail_R1000.csv",  index=False)
summary_df.to_csv(OUT_DIR / "monte_carlo_summary_table.csv", index=False)

# 5. VẼ ĐỒ THỊ

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size":   10,
    "axes.unicode_minus": False,
})
n_vals = summary_df["n"].to_numpy()

#  Hình 1: Tỷ lệ bác bỏ H₀ 
fig1, ax1 = plt.subplots(figsize=(7.5, 5), dpi=300)

ax1.axhline(alpha, color="darkgreen", ls="--", lw=1.8,
            label=f"Mức ý nghĩa α = {alpha}")

ax1.errorbar(n_vals, summary_df["reject_rate_paired"],
             yerr=1.96 * summary_df["SE_MC_paired"],
             fmt="-o", color="#1f77b4", lw=2.2, ms=8, capsize=6,
             label="Paired t-test (kiểm cặp)")

ax1.errorbar(n_vals, summary_df["reject_rate_welch"],
             yerr=1.96 * summary_df["SE_MC_welch"],
             fmt="-s", color="#d62728", lw=2.2, ms=8, capsize=6,
             label="Welch t-test (bỏ ghép)")

for xv, yp, yw in zip(n_vals,
                       summary_df["reject_rate_paired"],
                       summary_df["reject_rate_welch"]):
    offset = 14 if abs(yp - alpha) < 0.01 else 10
    ax1.annotate(f"{yp:.3f}", (xv, yp),
                 textcoords="offset points", xytext=(0, offset),
                 ha="center", fontsize=9.5, color="#1f77b4", fontweight="bold")
    ax1.annotate(f"{yw:.3f}", (xv, yw),
                 textcoords="offset points", xytext=(0, -14),
                 ha="center", fontsize=9.5, color="#d62728", fontweight="bold")

ax1.set_title("Tỷ lệ bác bỏ H₀ và sai số Monte Carlo theo cỡ mẫu",
              fontsize=12, fontweight="bold")
ax1.set_xlabel("Cỡ mẫu (n)", fontsize=11)
ax1.set_ylabel("Tỷ lệ bác bỏ thực nghiệm", fontsize=11)
ax1.set_xticks(n_vals)
ax1.set_ylim(-0.015, 0.10)
ax1.legend(loc="upper right", frameon=True, fontsize=9.5)
fig1.tight_layout()
fig1.savefig(OUT_DIR / "hinh_A6_ty_le_bac_bo.png", bbox_inches="tight")
plt.close(fig1)

#  Hình 2: Phương sai của hiệu 
fig2, ax2 = plt.subplots(figsize=(7.5, 5), dpi=300)

ax2.plot(n_vals, summary_df["mean_var_D_paired"],
         "-o", color="#1f77b4", lw=2.2, ms=8,
         label=f"Paired: Var(Y − X) ≈ {var_paired:.2f}")
ax2.plot(n_vals, summary_df["mean_var_welch"],
         "-s", color="#d62728", lw=2.2, ms=8,
         label=f"Welch bỏ ghép: Var(Y) + Var(X) ≈ {var_welch:.2f}")

ax2.set_title("Phương sai của hiệu theo cỡ mẫu",
              fontsize=12, fontweight="bold")
ax2.set_xlabel("Cỡ mẫu (n)", fontsize=11)
ax2.set_ylabel("Phương sai mẫu trung bình (đơn vị gốc²)", fontsize=11)
ax2.set_xticks(n_vals)
ax2.set_ylim(-40, var_welch * 1.18)
ax2.legend(loc="center right", frameon=True, fontsize=9.5)
fig2.tight_layout()
fig2.savefig(OUT_DIR / "hinh_A6_phuong_sai_hieu.png", bbox_inches="tight")
plt.close(fig2)
