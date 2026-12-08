"""Phân tích mẫu bootstrap A1 và so sánh trung bình A2."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT_DIR = Path.cwd()
A1_INPUT_DIR = ROOT_DIR / "processed_data" / "A1_uoc_luong"
A2_INPUT_DIR = ROOT_DIR / "processed_data" / "A2_so_sanh_thoi_ky"
OUTPUT_DIR = ROOT_DIR / "output" / "A1_A2"
FIGURE_DIR = OUTPUT_DIR / "figures"
ALPHA = 0.05

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 110,
    }
)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm-adjusted p-values in their original order."""
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (len(values) - rank) * values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted.tolist()


def save_figures(
    sample: pd.DataFrame,
    population: pd.DataFrame,
    bootstrap_means: np.ndarray,
    intervals: dict[str, float],
    reference: pd.DataFrame,
    reference_column: str,
) -> None:
    """Save the four analysis plots to the output figures directory."""
    y = sample["Y"].dropna().to_numpy()
    population_y = population["Y"].dropna()
    mean = float(y.mean())
    median = float(np.median(y))
    population_mean = float(population_y.mean())
    sample_color, compare_color, neutral_color = "#0B5C7A", "#E07A1F", "#6B7280"

    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.hist(y, bins=18, density=True, color=sample_color, alpha=0.75, label=f"Mẫu (n={len(y)})")
    kde = stats.gaussian_kde(population_y)
    x_values = np.linspace(population_y.min(), population_y.max(), 300)
    ax.plot(x_values, kde(x_values), color=neutral_color, lw=2, label="Tổng thể 2000–2020 (KDE)")
    ax.axvline(mean, color=compare_color, lw=2.2, label=f"Trung bình mẫu = {mean:.2f}")
    ax.axvline(median, color="#B91C1C", lw=2.2, ls="--", label=f"Trung vị mẫu = {median:.2f}")
    ax.set_xlabel("Y – mực nước trung bình ngày tại Phú An")
    ax.set_ylabel("Mật độ")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig1_phan_phoi.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.hist(bootstrap_means, bins=35, color=sample_color, alpha=0.75, density=True)
    ax.axvspan(intervals["t_lo"], intervals["t_hi"], ymin=0, ymax=0.06, color=compare_color)
    ax.axvspan(intervals["b_lo"], intervals["b_hi"], ymin=0.08, ymax=0.14, color="#15803D")
    ax.axvline(mean, color="k", lw=1.2, ls=":")
    ax.axvline(population_mean, color="#B91C1C", lw=2.2, label=f"μ tổng thể = {population_mean:.2f}")
    ax.plot([], [], color=compare_color, lw=6, label=f"KTC t [{intervals['t_lo']:.2f}; {intervals['t_hi']:.2f}]")
    ax.plot([], [], color="#15803D", lw=6, label=f"KTC Bootstrap [{intervals['b_lo']:.2f}; {intervals['b_hi']:.2f}]")
    ax.set_xlabel("Trung bình của mẫu bootstrap")
    ax.set_ylabel("Mật độ")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig2_bootstrap.png", dpi=200)
    plt.close(fig)

    if "month" in population.columns:
        monthly = population.groupby("month")["Y"]
        fig, ax = plt.subplots(figsize=(7.2, 3.9))
        ax.bar(monthly.mean().index, monthly.mean().values, color=sample_color, alpha=0.8,
               label="Trung bình theo tháng (tổng thể)")
        ax.axhline(population_mean, color=neutral_color, ls="--", lw=1.5,
                   label=f"Trung bình chung = {population_mean:.2f}")
        ax.axhline(population_y.median(), color="#B91C1C", lw=1.5,
                   label=f"Trung vị chung = {population_y.median():.2f}")
        ax.set_xticks(range(1, 13))
        ax.set_xlabel("Tháng")
        ax.set_ylabel("Y trung bình")
        ax.legend(frameon=False, fontsize=8.5, loc="upper center")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "fig3_mua.png", dpi=200)
        plt.close(fig)

    reference_monthly = reference.groupby(reference["date"].dt.month)[reference_column].mean()
    recent_monthly = population.groupby("month")["Y"].mean()
    months = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.bar(months - 0.2, reference_monthly.reindex(months).values, 0.4, color=neutral_color,
           label=f"1985–1999 (TB = {reference[reference_column].mean():.2f})")
    ax.bar(months + 0.2, recent_monthly.reindex(months).values, 0.4, color=sample_color,
           label=f"2000–2020 (TB = {population_mean:.2f})")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(months)
    ax.set_xlabel("Tháng")
    ax.set_ylabel("Y trung bình")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig4_hai_thoi_ky.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """Read prepared inputs and write the A1/A2 tables, JSON, and figures."""
    sample = pd.read_csv(A1_INPUT_DIR / "Y_sample_200_with_replacement.csv", parse_dates=["date"])
    bootstrap = pd.read_csv(A1_INPUT_DIR / "Y_bootstrap_samples_R999.csv")
    population = pd.read_csv(A1_INPUT_DIR / "Y_population_2000_2020.csv", parse_dates=["date"])
    population_summary = pd.read_csv(A1_INPUT_DIR / "Y_population_summary.csv")
    reference = pd.read_csv(A2_INPUT_DIR / "Y_reference_population_1985_1999.csv", parse_dates=["date"])
    reference_summary = pd.read_csv(A2_INPUT_DIR / "Y_reference_summary.csv")

    y = sample["Y"].dropna().to_numpy()
    if len(y) < 2:
        raise ValueError("Mẫu A1 cần có ít nhất hai quan sát hợp lệ.")
    if bootstrap.empty or "bootstrap_id" not in bootstrap or "Y" not in bootstrap:
        raise ValueError("File bootstrap cần có các cột bootstrap_id và Y.")

    reference_column = "Y"
    if reference_column not in reference.columns:
        candidates = [
            column for column in reference.select_dtypes(include="number").columns
            if column.lower() not in {"month", "year", "draw_id"}
        ]
        if not candidates:
            raise ValueError("Không tìm thấy cột số liệu trong dữ liệu tham chiếu A2.")
        reference_column = candidates[0]

    n = len(y)
    bootstrap_groups = bootstrap.groupby("bootstrap_id")["Y"]
    bootstrap_means = bootstrap_groups.mean().to_numpy()
    bootstrap_medians = bootstrap_groups.median().to_numpy()
    sample_mean = float(y.mean())
    sample_median = float(np.median(y))
    sample_sd = float(y.std(ddof=1))
    sample_se = sample_sd / np.sqrt(n)
    population_y = population["Y"].dropna()
    population_mean = float(population_summary["population_mean"].iloc[0])
    population_size = int(population_summary["n"].iloc[0])
    population_sd = float(population_y.std(ddof=0))
    t_critical = float(stats.t.ppf(1 - ALPHA / 2, df=n - 1))
    t_low, t_high = sample_mean - t_critical * sample_se, sample_mean + t_critical * sample_se
    bootstrap_low, bootstrap_high = np.percentile(bootstrap_means, [2.5, 97.5])
    median_low, median_high = np.percentile(bootstrap_medians, [2.5, 97.5])

    reference_values = reference[reference_column].dropna()
    reference_mean = float(reference_values.mean())
    reference_size = len(reference_values)
    t_statistic, p_value = stats.ttest_1samp(y, reference_mean)
    difference = sample_mean - reference_mean
    difference_low = difference - t_critical * sample_se
    difference_high = difference + t_critical * sample_se
    p_bound = min(1.0, 4 * float(p_value))

    error = sample_mean - population_mean
    results = {
        "n": n,
        "ybar": sample_mean,
        "median": sample_median,
        "sd": sample_sd,
        "se": float(sample_se),
        "mu_pop": population_mean,
        "N_pop": population_size,
        "tcrit": t_critical,
        "t_lo": float(t_low),
        "t_hi": float(t_high),
        "b_lo": float(bootstrap_low),
        "b_hi": float(bootstrap_high),
        "boot_se": float(bootstrap_means.std(ddof=1)),
        "boot_mean": float(bootstrap_means.mean()),
        "B": len(bootstrap_means),
        "skew": float(stats.skew(y, bias=False)),
        "kurt": float(stats.kurtosis(y, bias=False)),
        "sw_p": float(stats.shapiro(y).pvalue),
        "med_lo": float(median_low),
        "med_hi": float(median_high),
        "med_se": float(bootstrap_medians.std(ddof=1)),
        "pop_median": float(population_y.median()),
        "pop_skew": float(stats.skew(population_y)),
        "pop_kurt": float(stats.kurtosis(population_y)),
        "pop_sd": population_sd,
        "month_means": [float(value) for value in population.groupby("month")["Y"].mean()],
        "err": error,
        "abs_err": abs(error),
        "err_se": float(abs(error) / sample_se),
        "err_pop_sd": float(abs(error) / population_sd),
        "err_rel": float(100 * abs(error) / abs(population_mean)),
        "A2": {
            "mu0": reference_mean,
            "N0": reference_size,
            "diff_pop": population_mean - reference_mean,
            "ref_sd": float(reference_values.std()),
            "diff": difference,
            "ci_lo": float(difference_low),
            "ci_hi": float(difference_high),
            "t": float(t_statistic),
            "p": float(p_value),
            "p_bound": p_bound,
            "d": float(difference / sample_sd),
        },
    }

    comparison = pd.DataFrame(
        {
            "phuong_phap": [f"t (df={n - 1})", f"Bootstrap percentile (B={len(bootstrap_means)})"],
            "can_duoi": [t_low, bootstrap_low],
            "can_tren": [t_high, bootstrap_high],
        }
    )
    comparison["do_rong"] = comparison["can_tren"] - comparison["can_duoi"]
    comparison["tb_nam_trong_KTC"] = [
        "Co" if low <= population_mean <= high else "Khong"
        for low, high in zip(comparison["can_duoi"], comparison["can_tren"])
    ]
    sample_table = pd.DataFrame(
        {
            "dai_luong": ["co_mau_n", "trung_binh_mau", "trung_vi", "do_lech_chuan_mau_s", "sai_so_chuan_SE"],
            "gia_tri": [n, sample_mean, sample_median, sample_sd, sample_se],
        }
    )
    error_table = pd.DataFrame(
        {
            "chi_tieu": ["trung_binh_tong_the_2000_2020", "trung_binh_mau", "sai_so_lay_mau",
                         "sai_so_theo_SE", "sai_so_theo_do_lech_chuan_tong_the",
                         "sai_so_tuong_doi_%", "mu_nam_trong_KTC_t",
                         "mu_nam_trong_KTC_bootstrap"],
            "gia_tri": [population_mean, sample_mean, abs(error), abs(error) / sample_se,
                        abs(error) / population_sd,
                        100 * abs(error) / abs(population_mean),
                        "Co" if t_low <= population_mean <= t_high else "Khong",
                        "Co" if bootstrap_low <= population_mean <= bootstrap_high else "Khong"],
        }
    )
    a2_table = pd.DataFrame(
        {
            "chi_tieu": ["moc_mu0_trung_binh_1985_1999", "so_ngay_cua_moc", "trung_binh_mau_2000_2020",
                         "chenh_lech_y_tru_mu0", "KTC95_chenh_lech_can_duoi", "KTC95_chenh_lech_can_tren",
                         "thong_ke_t_df199", "gia_tri_p_hai_phia", "can_tren_p_hieu_chinh_Holm",
                         "he_so_d_Cohen", "chenh_lech_tuong_doi_so_voi_mu0_%",
                         "chenh_lech_that_giua_hai_tong_the", "SE_cua_moc_mu0", "ket_luan_alpha_5%"],
            "gia_tri": [reference_mean, reference_size, sample_mean, difference, difference_low, difference_high,
                        t_statistic, p_value, f"<= {p_bound:.3e}",
                        difference / sample_sd, 100 * difference / abs(reference_mean),
                        population_mean - reference_mean, reference_values.std() / np.sqrt(reference_size),
                        "Bac bo H0" if p_bound < ALPHA else "Khong bac bo H0"],
        }
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    tables = {
        "A1_thong_ke_mau.csv": sample_table,
        "A1_so_sanh_KTC.csv": comparison,
        "A1_sai_so_lay_mau.csv": error_table,
        "A2_kiem_dinh_t.csv": a2_table,
    }
    for filename, table in tables.items():
        table.to_csv(OUTPUT_DIR / filename, index=False, encoding="utf-8-sig")

    save_figures(
        sample,
        population,
        bootstrap_means,
        {"t_lo": float(t_low), "t_hi": float(t_high), "b_lo": float(bootstrap_low), "b_hi": float(bootstrap_high)},
        reference,
        reference_column,
    )


if __name__ == "__main__":
    main()
