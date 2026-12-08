"""Phan tich OLS va Ridge cho mo hinh mo rong (B)."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "processed_data" / "B_mo_hinh_mo_rong" / "preprocessed"
OUTPUT_DIR = ROOT_DIR / "output" / "B"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

Y = "PhuAn_mean"
X_COLS = [
    "BenLuc_mean",
    "BienHoa_mean",
    "VungTau_mean",
    "ThuDau1_mean",
    "NhaBe_mean",
    "TanAn_mean",
]

train = pd.read_csv(DATA_DIR / "train.csv", encoding="utf-8-sig")
val = pd.read_csv(DATA_DIR / "val.csv", encoding="utf-8-sig")
test = pd.read_csv(DATA_DIR / "test.csv", encoding="utf-8-sig")

X_train = train[X_COLS].to_numpy(dtype=float)
X_val = val[X_COLS].to_numpy(dtype=float)
y_train = train[Y].to_numpy(dtype=float)
y_val = val[Y].to_numpy(dtype=float)
y_test = test[Y].to_numpy(dtype=float)
X_test = test[X_COLS].to_numpy(dtype=float)
n, p = X_train.shape
y_bar = y_train.mean()
yc = y_train - y_bar


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


# OLS, voi he so chan khong bi phat.
beta_ols = np.linalg.lstsq(X_train, yc, rcond=None)[0]
pred_train_ols = y_bar + X_train @ beta_ols
pred_val_ols = y_bar + X_val @ beta_ols

# SVD va cac chi so danh gia OLS.
_, singular_values, _ = np.linalg.svd(X_train, full_matrices=False)
kappa = singular_values.max() / singular_values.min()
bang1 = pd.DataFrame(
    {
        "Ten bien": ["He so chan (beta0)"] + [f"{name} (beta{i})" for i, name in enumerate(X_COLS, 1)],
        "Gia tri uoc luong": [y_bar, *beta_ols],
    }
).round(4)
bang2 = pd.DataFrame(
    {
        "Chi so": [
            "Do lech chuan goc (cua Y)",
            "RMSE_train (OLS)",
            "RMSE_val (OLS)",
            "Cac gia tri ky di (sigma1..sigma6)",
            "Chi so dieu kien (kappa)",
        ],
        "Gia tri": [
            round(y_train.std(ddof=1), 4),
            round(rmse(y_train, pred_train_ols), 4),
            round(rmse(y_val, pred_val_ols), 4),
            " ; ".join(f"{value:.2f}" for value in singular_values),
            round(kappa, 4),
        ],
    }
)

# Ridge va so sanh OLS/Ridge.
LAMBDAS = [0.001, 0.01, 0.1, 1, 10, 100]
LAM_SO_SANH = 1  # Da chon bang RMSE tren validation; giu co dinh trong bootstrap.
ridge_rows = []
beta_ridge = None
for lam in LAMBDAS:
    beta = np.linalg.solve(X_train.T @ X_train + n * lam * np.eye(p), X_train.T @ yc)
    ridge_rows.append(
        [lam, rmse(y_train, y_bar + X_train @ beta), rmse(y_val, y_bar + X_val @ beta)]
    )
    if lam == LAM_SO_SANH:
        beta_ridge = beta

bang3a = pd.DataFrame(ridge_rows, columns=["lambda", "RMSE_train", "RMSE_validation"]).round(4)
bang3b = pd.DataFrame(
    {
        "Ten bien": [f"{name} (beta{i})" for i, name in enumerate(X_COLS, 1)],
        "beta OLS": beta_ols,
        f"beta Ridge (lambda = {LAM_SO_SANH})": beta_ridge,
    }
).round(4)
min_val = bang3a["RMSE_validation"].min()
lam_chon = bang3a.loc[bang3a["RMSE_validation"] == min_val, "lambda"].max()

# Danh gia cuoi cung tren test sau khi khoa lambda theo validation.
pred_test_ols = y_bar + X_test @ beta_ols
pred_test_ridge = y_bar + X_test @ beta_ridge
bang6 = pd.DataFrame(
    [
        {
            "Mo hinh": "OLS",
            "lambda": 0,
            "So ngay test": len(y_test),
            "MAE": np.mean(np.abs(y_test - pred_test_ols)),
            "RMSE": rmse(y_test, pred_test_ols),
            "Sai lech trung binh (thuc - du doan)": np.mean(y_test - pred_test_ols),
        },
        {
            "Mo hinh": "Ridge",
            "lambda": LAM_SO_SANH,
            "So ngay test": len(y_test),
            "MAE": np.mean(np.abs(y_test - pred_test_ridge)),
            "RMSE": rmse(y_test, pred_test_ridge),
            "Sai lech trung binh (thuc - du doan)": np.mean(y_test - pred_test_ridge),
        },
    ]
).round(4)

# Ridge lambda tien dan ve 0, va doi chieu voi nghiem OLS.
LAMBDAS_GAN_0 = [100, 10, 1, 0.1, 0.01, 0.001, 1e-4, 1e-5, 1e-6, 1e-8]
near_zero_rows = []
for lam in LAMBDAS_GAN_0:
    beta = np.linalg.solve(X_train.T @ X_train + n * lam * np.eye(p), X_train.T @ yc)
    near_zero_rows.append([f"{lam:.8f}".rstrip("0").rstrip("."), *beta])
near_zero_rows.append(["0 (OLS)", *beta_ols])
bang4 = pd.DataFrame(
    near_zero_rows,
    columns=["lambda", *[f"{name}_beta{i}" for i, name in enumerate(X_COLS, 1)]],
)
bang4.iloc[:, 1:] = bang4.iloc[:, 1:].round(4)

# Bootstrap theo hang: cung mot mau duoc dung cho ca OLS va Ridge.
# X_train da duoc chuan hoa bang thong ke train; giu nguyen phep chuan hoa nay
# de do do nhay cua he so tren cung thang do.
N_BOOTSTRAP = 399
BOOTSTRAP_SEED = 2026
rng = np.random.default_rng(BOOTSTRAP_SEED)
bootstrap_rows = []
bootstrap_coefs = {"OLS": [], "Ridge": []}

for bootstrap_id in range(1, N_BOOTSTRAP + 1):
    indices = rng.integers(0, n, size=n)
    X_boot = X_train[indices]
    y_boot = y_train[indices]
    y_boot_bar = y_boot.mean()
    yc_boot = y_boot - y_boot_bar

    beta_ols_boot = np.linalg.lstsq(X_boot, yc_boot, rcond=None)[0]
    beta_ridge_boot = np.linalg.solve(
        X_boot.T @ X_boot + n * LAM_SO_SANH * np.eye(p),
        X_boot.T @ yc_boot,
    )
    bootstrap_coefs["OLS"].append(beta_ols_boot)
    bootstrap_coefs["Ridge"].append(beta_ridge_boot)

    row = {"bootstrap_id": bootstrap_id}
    for i, feature in enumerate(X_COLS):
        row[f"OLS_{feature}"] = beta_ols_boot[i]
        row[f"Ridge_{feature}"] = beta_ridge_boot[i]
    bootstrap_rows.append(row)

bang5a = pd.DataFrame(bootstrap_rows)

# Tom tat do on dinh he so, khong dien giai phan vi bootstrap thanh KTC chuoi thoi gian.
summary_rows = []
for model, samples, reference in (
    ("OLS", np.asarray(bootstrap_coefs["OLS"]), beta_ols),
    ("Ridge", np.asarray(bootstrap_coefs["Ridge"]), beta_ridge),
):
    for i, feature in enumerate(X_COLS):
        values = samples[:, i]
        reference_sign = np.sign(reference[i])
        sign_consistency = (
            np.mean(np.sign(values) == reference_sign) * 100
            if reference_sign != 0
            else np.nan
        )
        q_low, q_high = np.quantile(values, [0.025, 0.975])
        summary_rows.append(
            {
                "Mo hinh": model,
                "Bien": feature,
                "He so tren train": reference[i],
                "Trung binh bootstrap": values.mean(),
                "Do lech chuan bootstrap": values.std(ddof=1),
                "Phan vi bootstrap 2.5%": q_low,
                "Phan vi bootstrap 97.5%": q_high,
                "Ty le cung dau voi he so train (%)": sign_consistency,
            }
        )
bang5b = pd.DataFrame(summary_rows).round(6)

# Facet boxplot: moi bien mot o; OLS/Ridge cung mot thang trong tung o.
# Ve do lech co dau beta_bootstrap - beta_train de thay ro do phan tan quanh 0.
ols_deviations = np.asarray(bootstrap_coefs["OLS"]) - beta_ols
ridge_deviations = np.asarray(bootstrap_coefs["Ridge"]) - beta_ridge
fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=False)
for i, ax in enumerate(axes.flat):
    boxes = ax.boxplot(
        [ols_deviations[:, i], ridge_deviations[:, i]],
        tick_labels=["OLS", f"Ridge (lambda={LAM_SO_SANH})"],
        widths=0.58,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.3},
    )
    boxes["boxes"][0].set_facecolor("#4C78A8")
    boxes["boxes"][1].set_facecolor("#F58518")
    for patch in boxes["boxes"]:
        patch.set_alpha(0.78)
    max_deviation = max(
        np.max(np.abs(ols_deviations[:, i])),
        np.max(np.abs(ridge_deviations[:, i])),
    )
    ax.set_ylim(-max_deviation * 1.1, max_deviation * 1.1)
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.65)
    ax.set_title(X_COLS[i])
    ax.grid(axis="y", alpha=0.25)
    if i % 3 == 0:
        ax.set_ylabel("Sai lech he so so voi train")

fig.suptitle(f"Do on dinh he so qua bootstrap theo hang (B = {N_BOOTSTRAP})")
fig.text(
    0.5,
    0.015,
    "Moi o tu co thang y rieng; trong cung mot o, OLS va Ridge dung chung thang. SD chinh xac xem Bang5b.",
    ha="center",
    fontsize=9,
)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
bootstrap_plot = OUTPUT_DIR / "Hinh_bootstrap_do_on_dinh_he_so.png"
fig.savefig(bootstrap_plot, dpi=180)
plt.close(fig)

tables = {
    "Bang1_he_so_OLS.csv": bang1,
    "Bang2_chi_so_danh_gia.csv": bang2,
    "Bang3a_lambda_RMSE.csv": bang3a,
    "Bang3b_beta_OLS_vs_Ridge.csv": bang3b,
    "Bang4_ridge_lambda_tien_ve_0.csv": bang4,
    "Bang6_danh_gia_test_OLS_vs_Ridge.csv": bang6,
    "Bang5a_bootstrap_he_so_OLS_vs_Ridge.csv": bang5a,
    "Bang5b_tom_tat_do_on_dinh_he_so.csv": bang5b,
}

for filename, table in tables.items():
    table.to_csv(OUTPUT_DIR / filename, index=False, encoding="utf-8-sig")

