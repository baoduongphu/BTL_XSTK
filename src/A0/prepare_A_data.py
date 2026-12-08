from pathlib import Path
import csv

ROOT = Path.cwd()
SOURCE = ROOT / "raw_data" / "daily_7stations_1985_2025.csv"
OUT = ROOT / "processed_data"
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
save(a3, "PhuAn_NhaBe_paired_sample_200_with_replacement.csv", ["draw_id", "date", "Y", "X", "D_Y_minus_X"], [{"draw_id": i, **r} for i, r in enumerate(lcg_sample(pair_population, 200, 103), 1)])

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
