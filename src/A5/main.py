from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT_DIR = Path.cwd()
INPUT_DIR = ROOT_DIR / "processed_data" / "A5_tuong_quan_hoi_quy"
OUTPUT_DIR = ROOT_DIR / "output" / "A5"
FIGURE_DIR = OUTPUT_DIR / "figures"

SAMPLE_FILE = INPUT_DIR / "PhuAn_NhaBe_paired_sample_200_with_replacement.csv"
BOOTSTRAP_FILE = INPUT_DIR / "PhuAn_NhaBe_paired_bootstrap_samples_R999.csv"
POPULATION_FILE = INPUT_DIR / "PhuAn_NhaBe_pair_population_2000_2020.csv"

def hc3_covariance(design: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    """Tinh ma tran phuong sai HC3 cho uoc luong OLS."""
    bread = np.linalg.inv(design.T @ design)
    leverage = np.sum((design @ bread) * design, axis=1)
    adjusted_residuals = residuals / (1.0 - leverage)
    weighted_design = design * adjusted_residuals[:, None]
    meat = weighted_design.T @ weighted_design
    return bread @ meat @ bread


def bootstrap_statistics(group: pd.DataFrame) -> dict[str, float | int]:
    """Tinh r, he so hoi quy va R2 cho mot mau bootstrap theo cap."""
    x = group["X"].to_numpy(dtype=float)
    y = group["Y"].to_numpy(dtype=float)
    design = np.column_stack((np.ones(len(x)), x))
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    prediction = design @ beta
    total_ss = np.sum((y - y.mean()) ** 2)
    residual_ss = np.sum((y - prediction) ** 2)
    return {
        "bootstrap_id": int(group["bootstrap_id"].iloc[0]),
        "he_so_chan": beta[0],
        "he_so_goc": beta[1],
        "R2": 1 - residual_ss / total_ss if total_ss > 0 else np.nan,
        "tuong_quan_Pearson": np.corrcoef(x, y)[0, 1]
        if np.std(x) > 0 and np.std(y) > 0
        else np.nan,
    }


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    sample = pd.read_csv(SAMPLE_FILE, encoding="utf-8-sig")
    bootstrap = pd.read_csv(BOOTSTRAP_FILE, encoding="utf-8-sig")
    population = pd.read_csv(POPULATION_FILE, encoding="utf-8-sig")

    required = {"X", "Y"}
    if not required.issubset(sample.columns):
        raise ValueError(f"Sample phai co cac cot {sorted(required)}: {SAMPLE_FILE}")
    if not {"bootstrap_id", "X", "Y"}.issubset(bootstrap.columns):
        raise ValueError(f"Bootstrap thieu cot bootstrap_id, X hoac Y: {BOOTSTRAP_FILE}")
    sample = sample.dropna(subset=["X", "Y"]).copy()
    bootstrap = bootstrap.dropna(subset=["bootstrap_id", "X", "Y"])

    # Uoc luong OLS bang QR va doi chieu voi least squares.
    x = sample["X"].to_numpy(dtype=float)
    y = sample["Y"].to_numpy(dtype=float)
    design = np.column_stack((np.ones(len(sample)), x))
    q_matrix, r_matrix = np.linalg.qr(design, mode="reduced")
    beta_qr = np.linalg.solve(r_matrix, q_matrix.T @ y)
    beta_lstsq = np.linalg.lstsq(design, y, rcond=None)[0]
    prediction = design @ beta_qr
    residuals = y - prediction
    total_ss = np.sum((y - y.mean()) ** 2)
    residual_ss = np.sum(residuals**2)
    r_squared = 1 - residual_ss / total_ss
    adjusted_r_squared = 1 - (1 - r_squared) * (len(y) - 1) / (len(y) - design.shape[1])

    qr_table = pd.DataFrame(
        {
            "He so": ["He so chan", "He so goc"],
            "OLS_lstsq": beta_lstsq,
            "OLS_QR": beta_qr,
            "Sai lech tuyet doi": np.abs(beta_lstsq - beta_qr),
        }
    )

    # Bootstrap lay lai ca cap (X, Y), theo dung bootstrap da phat.
    bootstrap_rows = [bootstrap_statistics(group) for _, group in bootstrap.groupby("bootstrap_id", sort=True)]
    bootstrap_table = pd.DataFrame(bootstrap_rows)
    bootstrap_measures = {
        "he_so_chan": beta_qr[0],
        "he_so_goc": beta_qr[1],
        "R2": r_squared,
        "tuong_quan_Pearson": np.corrcoef(x, y)[0, 1],
    }
    ci_rows = []
    for measure, estimate in bootstrap_measures.items():
        values = bootstrap_table[measure].dropna()
        lower, upper = values.quantile([0.025, 0.975])
        ci_rows.append(
            {
                "Dai luong": measure,
                "Uoc luong_mau": estimate,
                "Trung binh_bootstrap": values.mean(),
                "Can duoi_95%": lower,
                "Can tren_95%": upper,
                "So mau_bootstrap": len(values),
            }
        )
    ci_table = pd.DataFrame(ci_rows)

    # Sai so chuan HC3, kiem dinh xap xi z va khoang tin cay 95%.
    hc3_cov = hc3_covariance(design, residuals)
    hc3_se = np.sqrt(np.diag(hc3_cov))
    hc3_z = beta_qr / hc3_se
    hc3_log_p = np.log(2) + stats.norm.logsf(np.abs(hc3_z))
    hc3_p_text = [
        "<1e-300" if value < np.log(1e-300) else f"{np.exp(value):.6g}"
        for value in hc3_log_p
    ]
    z_critical = stats.norm.ppf(0.975)
    hc3_table = pd.DataFrame(
        {
            "He so": ["He so chan", "He so goc"],
            "Uoc luong": beta_qr,
            "Sai so chuan_HC3": hc3_se,
            "Thong ke_z": hc3_z,
            "Gia tri_p": hc3_p_text,
            "log10_p": hc3_log_p / np.log(10),
            "KTC95_can_duoi": beta_qr - z_critical * hc3_se,
            "KTC95_can_tren": beta_qr + z_critical * hc3_se,
        }
    )

    fitted_table = sample.copy()
    fitted_table["Y_du_bao"] = prediction
    fitted_table["Phan_du"] = residuals

    summary_table = pd.DataFrame(
        [
            {"Chi tieu": "So cap trong mau", "Gia tri": len(sample)},
            {"Chi tieu": "So cap trong tong the", "Gia tri": len(population)},
            {"Chi tieu": "So mau bootstrap", "Gia tri": bootstrap_table["bootstrap_id"].nunique()},
            {"Chi tieu": "Tuong quan Pearson", "Gia tri": bootstrap_measures["tuong_quan_Pearson"]},
            {"Chi tieu": "He so chan OLS", "Gia tri": beta_qr[0]},
            {"Chi tieu": "He so goc OLS", "Gia tri": beta_qr[1]},
            {"Chi tieu": "R2", "Gia tri": r_squared},
            {"Chi tieu": "R2 hieu chinh", "Gia tri": adjusted_r_squared},
            {"Chi tieu": "RMSE tren mau", "Gia tri": np.sqrt(np.mean(residuals**2))},
            {"Chi tieu": "Sai lech trung binh phan du", "Gia tri": residuals.mean()},
        ]
    )

    # Luu cac bang CSV de tien su dung trong bao cao.
    tables = {
        "A5_tom_tat_ket_qua.csv": summary_table,
        "A5_so_sanh_OLS_QR.csv": qr_table,
        "A5_khoang_tin_cay_bootstrap.csv": ci_table,
        "A5_kiem_dinh_HC3.csv": hc3_table,
        "A5_bootstrap_999_mau.csv": bootstrap_table,
        "A5_du_doan_va_phan_du.csv": fitted_table,
    }
    for filename, table in tables.items():
        table.to_csv(OUTPUT_DIR / filename, index=False, encoding="utf-8-sig")

    # Tong hop cac bang vao mot workbook Excel.
    with pd.ExcelWriter(OUTPUT_DIR / "A5_bang_ket_qua.xlsx", engine="openpyxl") as writer:
        summary_table.to_excel(writer, sheet_name="Tom_tat", index=False)
        qr_table.to_excel(writer, sheet_name="OLS_QR", index=False)
        ci_table.to_excel(writer, sheet_name="Bootstrap_CI", index=False)
        hc3_table.to_excel(writer, sheet_name="HC3", index=False)
        bootstrap_table.to_excel(writer, sheet_name="Bootstrap_999", index=False)
        fitted_table.to_excel(writer, sheet_name="Du_doan_phan_du", index=False)

    # Hinh 1: phan tan va duong hoi quy.
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(x, y, alpha=0.65, label="Cap quan sat")
    x_line = np.linspace(x.min(), x.max(), 200)
    ax.plot(x_line, beta_qr[0] + beta_qr[1] * x_line, color="#D97706", linewidth=2, label="OLS (QR)")
    ax.set_xlabel("Nha Be (X)")
    ax.set_ylabel("Phu An (Y)")
    ax.set_title("Tuong quan va hoi quy Phu An - Nha Be")
    ax.legend()
    ax.grid(alpha=0.25)
    save_figure(fig, FIGURE_DIR / "A5_1_phan_tan_hoi_quy.png")

    # Hinh 2: phan du theo gia tri du bao.
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(prediction, residuals, alpha=0.65)
    ax.axhline(0, color="#D97706", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Gia tri Phu An du bao")
    ax.set_ylabel("Phan du")
    ax.set_title("Phan du theo gia tri du bao")
    ax.grid(alpha=0.25)
    save_figure(fig, FIGURE_DIR / "A5_2_phan_du.png")

    # Hinh 3: Q-Q plot phan du, khong can statsmodels.
    fig, ax = plt.subplots(figsize=(8, 6))
    (theoretical, ordered), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
    ax.scatter(theoretical, ordered, alpha=0.65)
    line_x = np.array([theoretical.min(), theoretical.max()])
    ax.plot(line_x, intercept + slope * line_x, color="#D97706", linewidth=1.5)
    ax.set_xlabel("Phan vi ly thuyet")
    ax.set_ylabel("Phan vi phan du quan sat")
    ax.set_title("Q-Q plot phan du")
    ax.grid(alpha=0.25)
    save_figure(fig, FIGURE_DIR / "A5_3_QQ_phan_du.png")

    # Hinh 4: phan bo bootstrap cua he so goc.
    fig, ax = plt.subplots(figsize=(9, 6))
    slope_values = bootstrap_table["he_so_goc"].dropna()
    ax.hist(slope_values, bins=30, edgecolor="white", alpha=0.8, color="#2563EB")
    slope_ci = ci_table.loc[ci_table["Dai luong"] == "he_so_goc"].iloc[0]
    ax.axvline(slope_ci["Can duoi_95%"], color="#D97706", linestyle="--", label="Phan vi 2.5% / 97.5%")
    ax.axvline(slope_ci["Can tren_95%"], color="#D97706", linestyle="--")
    ax.axvline(beta_qr[1], color="black", linestyle=":", label="He so goc tren mau")
    ax.set_xlabel("He so goc bootstrap")
    ax.set_ylabel("So lan")
    ax.set_title("Phan bo bootstrap cua he so goc")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, FIGURE_DIR / "A5_4_bootstrap_he_so_goc.png")


if __name__ == "__main__":
    main()
