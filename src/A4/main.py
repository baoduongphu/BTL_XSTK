from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT_DIR = Path.cwd()
INPUT_FILE = (
    ROOT_DIR
    / "processed_data"
    / "A4_nhom_thang"
    / "Y_sample_80_per_month_group_with_replacement.csv"
)
OUTPUT_DIR = ROOT_DIR / "output" / "A4"
FIGURE_DIR = OUTPUT_DIR / "figures"
GROUP_ORDER = ["month_1_4", "month_5_8", "month_9_12"]

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm adjustment, returning adjusted p-values in input order."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


def welch_anova(groups: list[np.ndarray]) -> tuple[float, float, float, float]:
    """Return Welch F, numerator df, denominator df, and p-value."""
    group_count = len(groups)
    sample_sizes = np.asarray([len(group) for group in groups], dtype=float)
    means = np.asarray([np.mean(group) for group in groups], dtype=float)
    variances = np.asarray([np.var(group, ddof=1) for group in groups], dtype=float)
    if np.any(variances <= 0):
        raise ValueError("Welch ANOVA can not be computed for a zero-variance group.")

    weights = sample_sizes / variances
    weight_sum = weights.sum()
    weighted_mean = np.sum(weights * means) / weight_sum
    correction_sum = np.sum((1 - weights / weight_sum) ** 2 / (sample_sizes - 1))
    numerator_df = group_count - 1
    correction = 1 + (2 * (group_count - 2) / (group_count**2 - 1)) * correction_sum
    statistic = np.sum(weights * (means - weighted_mean) ** 2) / numerator_df / correction
    denominator_df = (group_count**2 - 1) / (3 * correction_sum)
    p_value = stats.f.sf(statistic, numerator_df, denominator_df)
    return float(statistic), float(numerator_df), float(denominator_df), float(p_value)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    required = {"month_group", "Y"}
    if not required.issubset(data.columns):
        raise ValueError(f"Input must contain columns {sorted(required)}: {INPUT_FILE}")
    data = data.dropna(subset=["month_group", "Y"]).copy()
    groups = {
        name: data.loc[data["month_group"] == name, "Y"].to_numpy(dtype=float)
        for name in GROUP_ORDER
    }
    if any(len(values) < 2 for values in groups.values()):
        raise ValueError("Each month group must contain at least two valid observations.")
    group_values = [groups[name] for name in GROUP_ORDER]

    # Descriptive statistics for each month group.
    desc = (
        data.groupby("month_group")["Y"]
        .agg(n="count", mean="mean", sd="std", median="median", min="min", max="max")
        .reindex(GROUP_ORDER)
        .reset_index()
    )

    # Classical one-way ANOVA table.
    all_values = data["Y"].to_numpy(dtype=float)
    total_n = len(all_values)
    group_count = len(GROUP_ORDER)
    grand_mean = all_values.mean()
    ss_between = sum(len(values) * (values.mean() - grand_mean) ** 2 for values in group_values)
    ss_within = sum(np.sum((values - values.mean()) ** 2) for values in group_values)
    ss_total = ss_between + ss_within
    df_between = group_count - 1
    df_within = total_n - group_count
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    f_classic = ms_between / ms_within
    p_classic = stats.f.sf(f_classic, df_between, df_within)
    classic_table = pd.DataFrame(
        [
            {"Nguon bien thien": "Giua cac nhom", "SS": ss_between, "df": df_between, "MS": ms_between, "F": f_classic, "p": p_classic},
            {"Nguon bien thien": "Trong cac nhom", "SS": ss_within, "df": df_within, "MS": ms_within, "F": np.nan, "p": np.nan},
            {"Nguon bien thien": "Tong", "SS": ss_total, "df": total_n - 1, "MS": np.nan, "F": np.nan, "p": np.nan},
        ]
    )

    # Welch ANOVA is the primary test when variances may differ.
    f_welch, df1_welch, df2_welch, p_welch = welch_anova(group_values)
    welch_table = pd.DataFrame(
        [{"F_Welch": f_welch, "df1": df1_welch, "df2": df2_welch, "p": p_welch}]
    )

    # Pairwise Welch tests with Holm adjustment within this family of three tests.
    pairwise_rows = []
    for first, second in combinations(GROUP_ORDER, 2):
        x1, x2 = groups[first], groups[second]
        test = stats.ttest_ind(x1, x2, equal_var=False)
        variance_1, variance_2 = np.var(x1, ddof=1), np.var(x2, ddof=1)
        se_difference = np.sqrt(variance_1 / len(x1) + variance_2 / len(x2))
        welch_df = (variance_1 / len(x1) + variance_2 / len(x2)) ** 2 / (
            (variance_1 / len(x1)) ** 2 / (len(x1) - 1)
            + (variance_2 / len(x2)) ** 2 / (len(x2) - 1)
        )
        critical = stats.t.ppf(0.975, welch_df)
        difference = x1.mean() - x2.mean()
        pairwise_rows.append(
            {
                "Cap nhom": f"{first} vs {second}",
                "Chenh lech trung binh": difference,
                "SE": se_difference,
                "t_Welch": test.statistic,
                "df_Welch": welch_df,
                "p_tho": test.pvalue,
                "KTC95_can_duoi": difference - critical * se_difference,
                "KTC95_can_tren": difference + critical * se_difference,
            }
        )
    pairwise_table = pd.DataFrame(pairwise_rows)
    pairwise_table["p_Holm"] = holm_adjust(pairwise_table["p_tho"].to_numpy())

    # Assumption check: Brown-Forsythe test for homogeneity of variances.
    brown_forsythe = stats.levene(*group_values, center="median")
    assumptions_table = pd.DataFrame(
        [
            {
                "Kiem tra": "Brown-Forsythe (center=median)",
                "Thong ke": brown_forsythe.statistic,
                "p": brown_forsythe.pvalue,
            }
        ]
    )

    # Boxplot by month group.
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.boxplot(group_values, tick_labels=GROUP_ORDER, showmeans=True, showfliers=True)
    ax.set_xlabel("Nhom thang")
    ax.set_ylabel("Muc nuoc trung binh ngay tai Phu An (Y)")
    ax.set_title("Phan bo muc nuoc theo ba nhom thang")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "A4_1_boxplot_nhom_thang.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # Residual diagnostics: residual-vs-fitted, normal Q-Q, and histogram.
    residuals = np.concatenate([values - values.mean() for values in group_values])
    fitted = np.concatenate([np.full(len(values), values.mean()) for values in group_values])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].scatter(fitted, residuals, s=18, alpha=0.65)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_xlabel("Gia tri khop theo nhom")
    axes[0].set_ylabel("Phan du")
    axes[0].set_title("Phan du va gia tri khop")

    theoretical, ordered = stats.probplot(residuals / np.sqrt(ms_within), dist="norm", fit=False)
    slope, intercept, _ = stats.probplot(residuals / np.sqrt(ms_within), dist="norm")[1]
    axes[1].scatter(theoretical, ordered, s=18, alpha=0.65)
    line = np.array([theoretical.min(), theoretical.max()])
    axes[1].plot(line, intercept + slope * line, color="#D97706", linewidth=1.5)
    axes[1].set_xlabel("Phan vi ly thuyet")
    axes[1].set_ylabel("Phan vi phan du chuan hoa")
    axes[1].set_title("Q-Q plot phan du")

    axes[2].hist(residuals, bins=20, edgecolor="white", alpha=0.8)
    axes[2].set_xlabel("Phan du")
    axes[2].set_ylabel("So lan")
    axes[2].set_title("Phan bo phan du")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "A4_2_kiem_tra_gia_thiet.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # Save all result tables as CSV.
    tables = {
        "A4_thong_ke_mo_ta.csv": desc,
        "A4_anova_co_dien.csv": classic_table,
        "A4_welch_anova.csv": welch_table,
        "A4_so_sanh_cap_welch_holm.csv": pairwise_table,
        "A4_kiem_tra_gia_thiet.csv": assumptions_table,
    }
    for filename, table in tables.items():
        table.to_csv(OUTPUT_DIR / filename, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
