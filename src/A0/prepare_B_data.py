from pathlib import Path
import csv
import math

ROOT = Path.cwd()
SOURCE = ROOT / "raw_data" / "daily_7stations_1985_2025.csv"
OUT = ROOT / "processed_data" / "B_mo_hinh_mo_rong"
RAW_OUT = OUT / "raw"
PREPROCESSED_OUT = OUT / "preprocessed"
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
for name, rows in split_rows.items():
    processed = []
    for row in rows:
        target = to_number(row[TARGET])
        if target is None:
            continue
        item = {"date": row["date"], TARGET: target}
        for feature in FEATURES:
            value = to_number(row[feature])
            value = imputation[feature] if value is None else value
            item[feature] = (value - means[feature]) / scales[feature]
        processed.append(item)
    with (PREPROCESSED_OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(processed)
