"""So sanh ghep cap Phu An - Nha Be (A3)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT_DIR = Path.cwd()
INPUT_PATH = (
    ROOT_DIR
    / "processed_data"
    / "A3_so_sanh_ghep_cap"
    / "PhuAn_NhaBe_paired_sample_200_with_replacement.csv"
)
OUTPUT_DIR = ROOT_DIR / "output" / "A3"


def format_scientific(value: float, digits: int = 4) -> str:
    """Format a value as mantissa times 10 with a Unicode superscript exponent."""
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    superscript = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mantissa} × 10{superscript}"



def main() -> None:
    data = pd.read_csv(INPUT_PATH, encoding="utf-8-sig")
    data = data.dropna(subset=["X", "Y"]).copy()
    x = data["X"].to_numpy(dtype=float)
    y = data["Y"].to_numpy(dtype=float)
    differences = y - x
    sample_size = len(differences)

    mean_difference = differences.mean()
    std_difference = differences.std(ddof=1)
    se_paired = std_difference / np.sqrt(sample_size)
    t_critical = stats.t.ppf(0.975, df=sample_size - 1)
    ci_low = mean_difference - t_critical * se_paired
    ci_high = mean_difference + t_critical * se_paired
    t_stat, p_value = stats.ttest_rel(y, x, alternative="two-sided")

    variance_x = x.var(ddof=1)
    variance_y = y.var(ddof=1)
    mean_x, mean_y = x.mean(), y.mean()
    std_x, std_y = x.std(ddof=1), y.std(ddof=1)
    covariance_xy = np.cov(x, y, ddof=1)[0, 1]
    se_independent = np.sqrt((variance_x + variance_y) / sample_size)
    se_ratio = se_independent / se_paired
    t_independent = mean_difference / se_independent
    df_independent = (variance_x / sample_size + variance_y / sample_size) ** 2 / (
        (variance_x / sample_size) ** 2 / (sample_size - 1)
        + (variance_y / sample_size) ** 2 / (sample_size - 1)
    )
    t_critical_independent = stats.t.ppf(0.975, df_independent)
    ci_independent_low = mean_difference - t_critical_independent * se_independent
    ci_independent_high = mean_difference + t_critical_independent * se_independent
    p_independent = 2 * stats.t.sf(abs(t_independent), df_independent)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Estimate and paired t-test for the 200 same-day pairs.
    estimate_test = pd.DataFrame(
        [
            ["Số cặp cùng ngày", str(sample_size)],
            ["Trung bình chênh lệch D̄", f"{mean_difference:.4f}"],
            ["Độ lệch chuẩn mẫu s(D)", f"{std_difference:.4f}"],
            ["Sai số chuẩn ghép cặp", f"{se_paired:.4f}"],
            ["Khoảng tin cậy 95% của μ_D", f"[{ci_low:.4f}, {ci_high:.4f}]"],
            [f"Thống kê t ({sample_size - 1} bậc tự do)", f"{t_stat:.4f}"],
            ["p-value gốc, hai phía", format_scientific(float(p_value))],
            ["p-value Holm (cận trên)", f"Cận trên ≈ {format_scientific(min(1.0, 4 * float(p_value)))}"],
        ],
        columns=["Chỉ tiêu", "Giá trị"],
    )

    # 2) Station-wise summaries and paired correlation.
    station_correlation = pd.DataFrame(
        [
            ["Số cặp quan sát", str(sample_size)],
            ["Trung bình Phú An (Y)", f"{mean_y:.4f}"],
            ["Độ lệch chuẩn Phú An (Y)", f"{std_y:.4f}"],
            ["Phương sai Phú An (Y)", f"{variance_y:.4f}"],
            ["Trung bình Nhà Bè (X)", f"{mean_x:.4f}"],
            ["Độ lệch chuẩn Nhà Bè (X)", f"{std_x:.4f}"],
            ["Phương sai Nhà Bè (X)", f"{variance_x:.4f}"],
            ["Hiệp phương sai X, Y", f"{covariance_xy:.4f}"],
        ],
        columns=["Chỉ tiêu", "Giá trị"],
    )

    # 3) Paired and independent Welch calculations, including every value in table A3.2.
    se_comparison = pd.DataFrame(
        [
            ["Chênh lệch trung bình", f"{mean_difference:.4f}", f"{mean_difference:.4f}"],
            ["Sai số chuẩn", f"{se_paired:.4f}", f"{se_independent:.4f}"],
            ["Thống kê t", f"{t_stat:.4f}", f"{t_independent:.4f}"],
            ["Bậc tự do", str(sample_size - 1), f"{df_independent:.4f}"],
            ["KTC 95%", f"[{ci_low:.4f}, {ci_high:.4f}]", f"[{ci_independent_low:.4f}, {ci_independent_high:.4f}]"],
            ["p-value gốc, hai phía", format_scientific(float(p_value)), format_scientific(float(p_independent))],
        ],
        columns=["Chỉ tiêu", "t ghép cặp", "t Welch (giả định độc lập)"],
    )

    csv_outputs = {
        "A3_01_uoc_luong_kiem_dinh_200_cap.csv": estimate_test,
        "A3_02_thong_ke_tram_va_tuong_quan.csv": station_correlation,
        "A3_03_so_sanh_ghep_cap_doc_lap.csv": se_comparison,
    }
    for filename, table in csv_outputs.items():
        table.to_csv(OUTPUT_DIR / filename, index=False, encoding="utf-8-sig")

    # Compare standard errors under the two assumptions.
    values = [se_paired, se_independent]
    labels = ["Ghep cap cung ngay", "Gia dinh doc lap"]
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    bars = ax.bar(labels, values, color=["#2563EB", "#D97706"], width=0.52)
    ax.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=5)
    ax.set_ylim(0, max(values) * 1.2)
    ax.set_ylabel("Sai so chuan (SE)")
    ax.set_title("SE cua chenh lech Phu An - Nha Be")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.savefig(OUTPUT_DIR / "A3_03_so_sanh_sai_so_chuan.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Remove superseded artifacts so only the new split outputs remain current.
    for obsolete in (OUTPUT_DIR / "ket_qua_A3.csv", OUTPUT_DIR / "so_sanh_SE.png"):
        if obsolete.exists():
            obsolete.unlink()


if __name__ == "__main__":
    main()
