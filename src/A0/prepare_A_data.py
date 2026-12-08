from collections import Counter
from pathlib import Path
import csv

ROOT = Path.cwd()
SOURCE = ROOT / "raw_data" / "daily_7stations_1985_2025.csv"
OUT = ROOT / "processed_data"
LOG_OUT = ROOT / "output" / "A0"
Y_STATION = "PhuAn"
X_STATION = "NhaBe"

# Đọc bảng tổng hợp ngày và giữ các ngày có số liệu hợp lệ.
with SOURCE.open(encoding="utf-8-sig", newline="") as f:
    daily = list(csv.DictReader(f))

def valid(row, station):
    value = row[f"{station}_mean"]
    return value not in ("", "NA", "NaN")

def lcg_sample(population, count, seed):
    state = seed
    result = []
    for _ in range(count):
        state = (1103515245 * state + 12345) % 2147483648
        result.append(population[state % len(population)])
    return result

def save(folder, filename, fields, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / filename).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

y_field = f"{Y_STATION}_mean"
x_field = f"{X_STATION}_mean"
recent = [r for r in daily if "2000-01-01" <= r["date"] <= "2020-12-31"]
reference = [r for r in daily if "1985-01-01" <= r["date"] <= "1999-12-31"]
y_population = [{"date": r["date"], "month": int(r["date"][5:7]), "Y": float(r[y_field])} for r in recent if valid(r, Y_STATION)]
ref_population = [{"date": r["date"], "Y": float(r[y_field])} for r in reference if valid(r, Y_STATION)]
pair_population = [{"date": r["date"], "Y": float(r[y_field]), "X": float(r[x_field]), "D_Y_minus_X": float(r[y_field]) - float(r[x_field])} for r in recent if valid(r, Y_STATION) and valid(r, X_STATION)]

# Lưu quần thể hợp lệ và mẫu có hoàn lại cho từng nhiệm vụ.
a1 = OUT / "A1_uoc_luong"
save(a1, "Y_population_2000_2020.csv", ["date", "month", "Y"], y_population)
save(a1, "Y_population_summary.csv", ["station", "variable", "n", "population_mean"], [{"station": Y_STATION, "variable": "daily_mean", "n": len(y_population), "population_mean": sum(r["Y"] for r in y_population) / len(y_population)}])
save(a1, "Y_sample_200_with_replacement.csv", ["draw_id", "date", "month", "Y"], [{"draw_id": i, **r} for i, r in enumerate(lcg_sample(y_population, 200, 101), 1)])

a2 = OUT / "A2_so_sanh_thoi_ky"
save(a2, "Y_reference_population_1985_1999.csv", ["date", "Y"], ref_population)
save(a2, "Y_reference_summary.csv", ["station", "variable", "n", "reference_mean"], [{"station": Y_STATION, "variable": "daily_mean", "n": len(ref_population), "reference_mean": sum(r["Y"] for r in ref_population) / len(ref_population)}])
sample_a1 = [{"draw_id": i, **r} for i, r in enumerate(lcg_sample(y_population, 200, 101), 1)]
save(a2, "Y_sample_200_with_replacement.csv", ["draw_id", "date", "month", "Y"], sample_a1)

bootstrap_y = []
for bootstrap_id in range(1, 1000):
    bootstrap_y.extend({"bootstrap_id": bootstrap_id, "draw_id": i, **r} for i, r in enumerate(lcg_sample(sample_a1, 200, 2000 + bootstrap_id), 1))
save(a1, "Y_bootstrap_samples_R999.csv", ["bootstrap_id", "draw_id", "date", "month", "Y"], bootstrap_y)

# Tạo mẫu cặp cùng ngày cho so sánh ghép cặp và hồi quy hai trạm.
a3 = OUT / "A3_so_sanh_ghep_cap"
save(a3, "PhuAn_NhaBe_pair_population_2000_2020.csv", ["date", "Y", "X", "D_Y_minus_X"], pair_population)
sample_a3 = [{"draw_id": i, **r} for i, r in enumerate(lcg_sample(pair_population, 200, 103), 1)]
save(a3, "PhuAn_NhaBe_paired_sample_200_with_replacement.csv", ["draw_id", "date", "Y", "X", "D_Y_minus_X"], sample_a3)

a4 = OUT / "A4_nhom_thang"
groups = {"month_1_4": [], "month_5_8": [], "month_9_12": []}
for r in y_population:
    group = "month_1_4" if r["month"] <= 4 else "month_5_8" if r["month"] <= 8 else "month_9_12"
    groups[group].append(r)
all_groups = [{"month_group": group, **r} for group, values in groups.items() for r in values]
save(a4, "Y_population_by_month_group_2000_2020.csv", ["month_group", "date", "month", "Y"], all_groups)
monthly_sample = []
for seed, (group, population) in enumerate(groups.items(), 104):
    monthly_sample.extend({"draw_id": i, "month_group": group, **r} for i, r in enumerate(lcg_sample(population, 80, seed), 1))
save(a4, "Y_sample_80_per_month_group_with_replacement.csv", ["draw_id", "month_group", "date", "month", "Y"], monthly_sample)

a5 = OUT / "A5_tuong_quan_hoi_quy"
save(a5, "PhuAn_NhaBe_pair_population_2000_2020.csv", ["date", "Y", "X", "D_Y_minus_X"], pair_population)
sample_a5 = [{"draw_id": i, **r} for i, r in enumerate(lcg_sample(pair_population, 200, 105), 1)]
save(a5, "PhuAn_NhaBe_paired_sample_200_with_replacement.csv", ["draw_id", "date", "Y", "X", "D_Y_minus_X"], sample_a5)
bootstrap_pairs = []
for bootstrap_id in range(1, 1000):
    bootstrap_pairs.extend({"bootstrap_id": bootstrap_id, "draw_id": i, **r} for i, r in enumerate(lcg_sample(sample_a5, 200, 5000 + bootstrap_id), 1))
save(a5, "PhuAn_NhaBe_paired_bootstrap_samples_R999.csv", ["bootstrap_id", "draw_id", "date", "Y", "X", "D_Y_minus_X"], bootstrap_pairs)

# Căn giữa hai biến về cùng trung bình để tạo quần thể mô phỏng giữ nguyên cấu trúc cặp.
a6 = OUT / "A6_mo_phong"
y_bar = sum(r["Y"] for r in pair_population) / len(pair_population)
x_bar = sum(r["X"] for r in pair_population) / len(pair_population)
centered = [{"source_date": r["date"], "F_Y": r["Y"] - y_bar, "F_X": r["X"] - x_bar} for r in pair_population]
save(a6, "paired_centered_population.csv", ["source_date", "F_Y", "F_X"], centered)
simulated = []
for size, seed in ((30, 106), (100, 107), (200, 108)):
    for repetition in range(1, 1001):
        draw = lcg_sample(centered, size, seed * 1000 + repetition)
        simulated.extend({"n": size, "replication": repetition, "observation": j, "F_Y": r["F_Y"], "F_X": r["F_X"]} for j, r in enumerate(draw, 1))
save(a6, "paired_simulation_samples_R1000.csv", ["n", "replication", "observation", "F_Y", "F_X"], simulated)

# Ghi nhật ký xử lý dữ liệu và thống kê số lần rút trùng cho phần A.
def summarize_draws(task, filename, seed_desc, pop_size, rows):
    counts = Counter(r["date"] for r in rows)
    repeated = {d: c for d, c in counts.items() if c > 1}
    return {
        "nhiem_vu": task,
        "tep_mau": filename,
        "thuat_toan": "LCG",
        "hat_giong": seed_desc,
        "co_quan_the": pop_size,
        "so_luot_rut": len(rows),
        "so_ngay_duy_nhat": len(counts),
        "so_luot_rut_trung": len(rows) - len(counts),
        "so_ngay_bi_lap": len(repeated),
        "tan_suat_toi_da": max(counts.values()) if counts else 0,
    }, sorted(repeated.items())


processing_rows = [
    {
        "buoc_xu_ly": "Nguon du lieu goc",
        "pham_vi_thoi_gian": f"{daily[0]['date']} -> {daily[-1]['date']}",
        "so_dong_goc": len(daily),
        "so_dong_hop_le": len(daily),
        "so_dong_loai_na": 0,
        "ghi_chu": "raw_data/daily_7stations_1985_2025.csv",
    },
    {
        "buoc_xu_ly": "A1/A4: Quan the Y (PhuAn_mean)",
        "pham_vi_thoi_gian": "2000-01-01 -> 2020-12-31",
        "so_dong_goc": len(recent),
        "so_dong_hop_le": len(y_population),
        "so_dong_loai_na": len(recent) - len(y_population),
        "ghi_chu": "Loc gia tri rong/NA/NaN o PhuAn_mean",
    },
    {
        "buoc_xu_ly": "A3/A5/A6: Quan the ghep cap (PhuAn_mean, NhaBe_mean)",
        "pham_vi_thoi_gian": "2000-01-01 -> 2020-12-31",
        "so_dong_goc": len(recent),
        "so_dong_hop_le": len(pair_population),
        "so_dong_loai_na": len(recent) - len(pair_population),
        "ghi_chu": "Giu cac ngay hop le dong thoi ca PhuAn va NhaBe",
    },
    {
        "buoc_xu_ly": "A2: Quan the tham chieu Y (PhuAn_mean)",
        "pham_vi_thoi_gian": "1985-01-01 -> 1999-12-31",
        "so_dong_goc": len(reference),
        "so_dong_hop_le": len(ref_population),
        "so_dong_loai_na": len(reference) - len(ref_population),
        "ghi_chu": "Loc gia tri rong/NA/NaN o PhuAn_mean",
    },
    {
        "buoc_xu_ly": "A4: Nhom thang month_1_4",
        "pham_vi_thoi_gian": "2000-01-01 -> 2020-12-31 (thang 1-4)",
        "so_dong_goc": len(groups["month_1_4"]),
        "so_dong_hop_le": len(groups["month_1_4"]),
        "so_dong_loai_na": 0,
        "ghi_chu": "Chia tu quan the Y (A1/A4)",
    },
    {
        "buoc_xu_ly": "A4: Nhom thang month_5_8",
        "pham_vi_thoi_gian": "2000-01-01 -> 2020-12-31 (thang 5-8)",
        "so_dong_goc": len(groups["month_5_8"]),
        "so_dong_hop_le": len(groups["month_5_8"]),
        "so_dong_loai_na": 0,
        "ghi_chu": "Chia tu quan the Y (A1/A4)",
    },
    {
        "buoc_xu_ly": "A4: Nhom thang month_9_12",
        "pham_vi_thoi_gian": "2000-01-01 -> 2020-12-31 (thang 9-12)",
        "so_dong_goc": len(groups["month_9_12"]),
        "so_dong_hop_le": len(groups["month_9_12"]),
        "so_dong_loai_na": 0,
        "ghi_chu": "Chia tu quan the Y (A1/A4)",
    },
]
save(
    LOG_OUT,
    "A0_thong_ke_xu_ly_A.csv",
    ["buoc_xu_ly", "pham_vi_thoi_gian", "so_dong_goc", "so_dong_hop_le", "so_dong_loai_na", "ghi_chu"],
    processing_rows,
)

draw_specs = [
    ("A1 & A2", "A1_uoc_luong/Y_sample_200_with_replacement.csv", "101", len(y_population), sample_a1),
    ("A3", "A3_so_sanh_ghep_cap/PhuAn_NhaBe_paired_sample_200_with_replacement.csv", "103", len(pair_population), sample_a3),
    ("A4 (month_1_4)", "A4_nhom_thang/Y_sample_80_per_month_group_with_replacement.csv", "104", len(groups["month_1_4"]), [r for r in monthly_sample if r["month_group"] == "month_1_4"]),
    ("A4 (month_5_8)", "A4_nhom_thang/Y_sample_80_per_month_group_with_replacement.csv", "105", len(groups["month_5_8"]), [r for r in monthly_sample if r["month_group"] == "month_5_8"]),
    ("A4 (month_9_12)", "A4_nhom_thang/Y_sample_80_per_month_group_with_replacement.csv", "106", len(groups["month_9_12"]), [r for r in monthly_sample if r["month_group"] == "month_9_12"]),
    ("A4 (tong 3 nhom)", "A4_nhom_thang/Y_sample_80_per_month_group_with_replacement.csv", "104, 105, 106", len(y_population), monthly_sample),
    ("A5", "A5_tuong_quan_hoi_quy/PhuAn_NhaBe_paired_sample_200_with_replacement.csv", "105", len(pair_population), sample_a5),
]
draw_rows = []
repeated_details = []
for task, filename, seed_desc, pop_size, rows in draw_specs:
    row, repeated = summarize_draws(task, filename, seed_desc, pop_size, rows)
    draw_rows.append(row)
    if repeated and task != "A4 (tong 3 nhom)":
        repeated_details.append((task, repeated))

save(
    LOG_OUT,
    "A0_thong_ke_rut_trung_mau.csv",
    [
        "nhiem_vu",
        "tep_mau",
        "thuat_toan",
        "hat_giong",
        "co_quan_the",
        "so_luot_rut",
        "so_ngay_duy_nhat",
        "so_luot_rut_trung",
        "so_ngay_bi_lap",
        "tan_suat_toi_da",
    ],
    draw_rows,
)

log_lines = [
    "# Nhật ký xử lý dữ liệu phần A (`src/A0/prepare_A_data.py`)",
    "",
    "## 1. Nguồn dữ liệu và quy tắc lọc",
    f"- Tệp nguồn: `raw_data/daily_7stations_1985_2025.csv` ({len(daily)} dòng, từ `{daily[0]['date']}` đến `{daily[-1]['date']}`).",
    "- Quy tắc lọc giá trị thiếu: loại bỏ các dòng có giá trị thuộc `{\"\", \"NA\", \"NaN\"}` tại các biến mục tiêu (`PhuAn_mean` cho A1/A2/A4; đồng thời `PhuAn_mean` và `NhaBe_mean` cho A3/A5/A6).",
    "",
    "| Bước xử lý | Phạm vi thời gian | Số dòng gốc | Số dòng hợp lệ | Số dòng loại (NA) | Ghi chú |",
    "| :--- | :--- | ---: | ---: | ---: | :--- |",
]
for r in processing_rows:
    log_lines.append(
        f"| {r['buoc_xu_ly']} | {r['pham_vi_thoi_gian']} | {r['so_dong_goc']} | {r['so_dong_hop_le']} | {r['so_dong_loai_na']} | {r['ghi_chu']} |"
    )

log_lines.extend(
    [
        "",
        "## 2. Thuật toán lấy mẫu có hoàn lại và thống kê số lần rút trùng",
        "- Bộ sinh giả ngẫu nhiên LCG: `state = (1103515245 * state + 12345) % 2147483648`, lấy chỉ số `state % N` (giữ nguyên toàn bộ lượt rút trùng trong cột `draw_id`).",
        "",
        "| Nhiệm vụ | Tệp mẫu | Seed | Cỡ quần thể | Số lượt rút | Số ngày duy nhất | Số lượt rút trùng | Số ngày bị lặp | Tần suất tối đa |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
)
for r in draw_rows:
    log_lines.append(
        f"| {r['nhiem_vu']} | `{r['tep_mau']}` | `{r['hat_giong']}` | {r['co_quan_the']} | {r['so_luot_rut']} | {r['so_ngay_duy_nhat']} | {r['so_luot_rut_trung']} | {r['so_ngay_bi_lap']} | {r['tan_suat_toi_da']} |"
    )

if repeated_details:
    log_lines.extend(["", "### Chi tiết các ngày được rút lặp"])
    for task, repeated in repeated_details:
        items = ", ".join(f"`{d}` ({c} lần)" for d, c in repeated)
        log_lines.append(f"- **{task}**: {items}")

log_lines.extend(
    [
        "",
        "## 3. Dữ liệu Bootstrap và Mô phỏng Monte Carlo",
        f"- **A1 Bootstrap (`R = 999`)**: rút có hoàn lại `n = 200` từ mẫu A1 (`seed = 2000 + bootstrap_id`, từ `2001` đến `2999`) → `processed_data/A1_uoc_luong/Y_bootstrap_samples_R999.csv` ({len(bootstrap_y)} dòng).",
        f"- **A5 Bootstrap cặp (`R = 999`)**: rút có hoàn lại `n = 200` cặp từ mẫu A5 (`seed = 5000 + bootstrap_id`, từ `5001` đến `5999`) → `processed_data/A5_tuong_quan_hoi_quy/PhuAn_NhaBe_paired_bootstrap_samples_R999.csv` ({len(bootstrap_pairs)} dòng).",
        f"- **A6 Mô phỏng Monte Carlo (`R = 1000` mỗi cỡ mẫu)**: căn giữa quần thể cặp (`y_bar = {y_bar:.6f}`, `x_bar = {x_bar:.6f}`), sau đó rút có hoàn lại với `n ∈ {{30, 100, 200}}` và `seed = 106001..107000`, `107001..108000`, `108001..109000` → `processed_data/A6_mo_phong/paired_simulation_samples_R1000.csv` ({len(simulated)} dòng).",
        "",
    ]
)

LOG_OUT.mkdir(parents=True, exist_ok=True)
(LOG_OUT / "nhat_ky_xu_ly_du_lieu_A.md").write_text("\n".join(log_lines), encoding="utf-8")
