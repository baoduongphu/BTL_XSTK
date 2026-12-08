from pathlib import Path
import csv
import math

ROOT = Path.cwd()
SOURCE = ROOT / "raw_data" / "daily_7stations_1985_2025.csv"
OUT = ROOT / "processed_data" / "B_mo_hinh_mo_rong"
RAW_OUT = OUT / "raw"
PREPROCESSED_OUT = OUT / "preprocessed"
LOG_OUT = ROOT / "output" / "A0"
TARGET = "PhuAn_mean"
FEATURES = ["BenLuc_mean", "BienHoa_mean", "VungTau_mean", "ThuDau1_mean", "NhaBe_mean", "TanAn_mean"]
SPLITS = {
    "train": ("1985-01-01", "2015-12-31"),
    "val": ("2016-01-01", "2020-12-31"),
    "test": ("2021-01-01", "2025-12-31"),
}

# Đọc dữ liệu ngày và chia tập theo mốc thời gian cố định.
with SOURCE.open(encoding="utf-8-sig", newline="") as f:
    source_rows = list(csv.DictReader(f))
RAW_OUT.mkdir(parents=True, exist_ok=True)
PREPROCESSED_OUT.mkdir(parents=True, exist_ok=True)

split_rows = {
    name: [r for r in source_rows if start <= r["date"] <= end]
    for name, (start, end) in SPLITS.items()
}
columns = ["date", TARGET, *FEATURES]

# Lưu các tập raw, giữ nguyên NA từ nguồn.
for name, rows in split_rows.items():
    with (RAW_OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

# Tính thống kê tiền xử lý chỉ từ các biến đầu vào trong giai đoạn train.
def to_number(value):
    return None if value in (None, "", "NA", "NaN") else float(value)

train_rows = [r for r in split_rows["train"] if to_number(r[TARGET]) is not None]
imputation = {}
for feature in FEATURES:
    values = [to_number(r[feature]) for r in train_rows]
    observed = [v for v in values if v is not None]
    if not observed:
        raise ValueError(f"Không có giá trị train hợp lệ cho {feature}")
    imputation[feature] = sum(observed) / len(observed)

scaled_train = {feature: [] for feature in FEATURES}
for row in train_rows:
    for feature in FEATURES:
        value = to_number(row[feature])
        scaled_train[feature].append(imputation[feature] if value is None else value)
means = {feature: sum(values) / len(values) for feature, values in scaled_train.items()}
scales = {}
for feature, values in scaled_train.items():
    variance = sum((value - means[feature]) ** 2 for value in values) / len(values)
    scale = math.sqrt(variance)
    scales[feature] = scale if scale > 0 else 1.0

# Áp dụng cùng phép điền thiếu và chuẩn hóa train cho cả ba tập.
split_stats = {}
imputed_counts = {name: {feature: 0 for feature in FEATURES} for name in SPLITS}
for name, rows in split_rows.items():
    processed = []
    dropped_target = 0
    for row in rows:
        target = to_number(row[TARGET])
        if target is None:
            dropped_target += 1
            continue
        item = {"date": row["date"], TARGET: target}
        for feature in FEATURES:
            value = to_number(row[feature])
            if value is None:
                imputed_counts[name][feature] += 1
                value = imputation[feature]
            item[feature] = (value - means[feature]) / scales[feature]
        processed.append(item)
    split_stats[name] = {
        "tap": name,
        "tu_ngay": SPLITS[name][0],
        "den_ngay": SPLITS[name][1],
        "so_dong_goc": len(rows),
        "loai_do_thieu_Y": dropped_target,
        "so_dong_sau_xu_ly": len(processed),
        "tong_o_dien_thieu_X": sum(imputed_counts[name].values()),
    }
    with (PREPROCESSED_OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(processed)

# Ghi nhật ký chia tập và tham số tiền xử lý phần B.
LOG_OUT.mkdir(parents=True, exist_ok=True)
split_fields = ["tap", "tu_ngay", "den_ngay", "so_dong_goc", "loai_do_thieu_Y", "so_dong_sau_xu_ly", "tong_o_dien_thieu_X"]
with (LOG_OUT / "B0_thong_ke_chia_tap.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=split_fields)
    writer.writeheader()
    writer.writerows(split_stats[name] for name in SPLITS)

param_fields = [
    "bien_dau_vao",
    "thieu_train",
    "thieu_val",
    "thieu_test",
    "gia_tri_dien_thieu_train",
    "trung_binh_train",
    "do_lech_chuan_train",
]
param_rows = [
    {
        "bien_dau_vao": feature,
        "thieu_train": imputed_counts["train"][feature],
        "thieu_val": imputed_counts["val"][feature],
        "thieu_test": imputed_counts["test"][feature],
        "gia_tri_dien_thieu_train": f"{imputation[feature]:.6f}",
        "trung_binh_train": f"{means[feature]:.6f}",
        "do_lech_chuan_train": f"{scales[feature]:.6f}",
    }
    for feature in FEATURES
]
with (LOG_OUT / "B0_tham_so_tien_xu_ly_train.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=param_fields)
    writer.writeheader()
    writer.writerows(param_rows)

log_lines = [
    "# Nhật ký xử lý dữ liệu phần B (`src/A0/prepare_B_data.py`)",
    "",
    "## 1. Nguồn dữ liệu và chia tập theo thời gian",
    f"- Tệp nguồn: `raw_data/daily_7stations_1985_2025.csv` ({len(source_rows)} dòng).",
    f"- Biến mục tiêu: `{TARGET}` (loại bỏ các ngày thiếu `{TARGET}` trước khi đưa vào tập `preprocessed`).",
    f"- Các biến đầu vào: {', '.join(f'`{f}`' for f in FEATURES)}.",
    "",
    "| Tập | Từ ngày | Đến ngày | Số dòng gốc | Loại do thiếu Y | Số dòng sau xử lý | Tổng ô điền thiếu X |",
    "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
]
for name in SPLITS:
    s = split_stats[name]
    log_lines.append(
        f"| `{s['tap']}` | {s['tu_ngay']} | {s['den_ngay']} | {s['so_dong_goc']} | {s['loai_do_thieu_Y']} | {s['so_dong_sau_xu_ly']} | {s['tong_o_dien_thieu_X']} |"
    )

log_lines.extend(
    [
        "",
        "## 2. Tham số điền thiếu và chuẩn hóa Z-score (học hoàn toàn từ tập `train`)",
        "- Giá trị thiếu ở mỗi biến đầu vào được điền bằng trung bình quan sát trên `train` (`imputation`), sau đó chuẩn hóa Z-score `(x - mean_train) / sd_train` cho cả `train`, `val`, `test` nhằm tránh rò rỉ dữ liệu.",
        "",
        "| Biến đầu vào | Thiếu (train) | Thiếu (val) | Thiếu (test) | Giá trị điền thiếu (train) | Trung bình (train) | Độ lệch chuẩn (train) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
)
for p in param_rows:
    log_lines.append(
        f"| `{p['bien_dau_vao']}` | {p['thieu_train']} | {p['thieu_val']} | {p['thieu_test']} | {p['gia_tri_dien_thieu_train']} | {p['trung_binh_train']} | {p['do_lech_chuan_train']} |"
    )
log_lines.append("")
(LOG_OUT / "nhat_ky_xu_ly_du_lieu_B.md").write_text("\n".join(log_lines), encoding="utf-8")
