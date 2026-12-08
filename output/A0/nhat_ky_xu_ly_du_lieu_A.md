# Nhật ký xử lý dữ liệu phần A (`src/A0/prepare_A_data.py`)

## 1. Nguồn dữ liệu và quy tắc lọc
- Tệp nguồn: `raw_data/daily_7stations_1985_2025.csv` (14975 dòng, từ `1985-01-01` đến `2025-12-31`).
- Quy tắc lọc giá trị thiếu: loại bỏ các dòng có giá trị thuộc `{"", "NA", "NaN"}` tại các biến mục tiêu (`PhuAn_mean` cho A1/A2/A4; đồng thời `PhuAn_mean` và `NhaBe_mean` cho A3/A5/A6).

| Bước xử lý | Phạm vi thời gian | Số dòng gốc | Số dòng hợp lệ | Số dòng loại (NA) | Ghi chú |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Nguon du lieu goc | 1985-01-01 -> 2025-12-31 | 14975 | 14975 | 0 | raw_data/daily_7stations_1985_2025.csv |
| A1/A4: Quan the Y (PhuAn_mean) | 2000-01-01 -> 2020-12-31 | 7671 | 7608 | 63 | Loc gia tri rong/NA/NaN o PhuAn_mean |
| A3/A5/A6: Quan the ghep cap (PhuAn_mean, NhaBe_mean) | 2000-01-01 -> 2020-12-31 | 7671 | 7424 | 247 | Giu cac ngay hop le dong thoi ca PhuAn va NhaBe |
| A2: Quan the tham chieu Y (PhuAn_mean) | 1985-01-01 -> 1999-12-31 | 5478 | 5478 | 0 | Loc gia tri rong/NA/NaN o PhuAn_mean |
| A4: Nhom thang month_1_4 | 2000-01-01 -> 2020-12-31 (thang 1-4) | 2525 | 2525 | 0 | Chia tu quan the Y (A1/A4) |
| A4: Nhom thang month_5_8 | 2000-01-01 -> 2020-12-31 (thang 5-8) | 2521 | 2521 | 0 | Chia tu quan the Y (A1/A4) |
| A4: Nhom thang month_9_12 | 2000-01-01 -> 2020-12-31 (thang 9-12) | 2562 | 2562 | 0 | Chia tu quan the Y (A1/A4) |

## 2. Thuật toán lấy mẫu có hoàn lại và thống kê số lần rút trùng
- Bộ sinh giả ngẫu nhiên LCG: `state = (1103515245 * state + 12345) % 2147483648`, lấy chỉ số `state % N` (giữ nguyên toàn bộ lượt rút trùng trong cột `draw_id`).

| Nhiệm vụ | Tệp mẫu | Seed | Cỡ quần thể | Số lượt rút | Số ngày duy nhất | Số lượt rút trùng | Số ngày bị lặp | Tần suất tối đa |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 & A2 | `A1_uoc_luong/Y_sample_200_with_replacement.csv` | `101` | 7608 | 200 | 198 | 2 | 2 | 2 |
| A3 | `A3_so_sanh_ghep_cap/PhuAn_NhaBe_paired_sample_200_with_replacement.csv` | `103` | 7424 | 200 | 200 | 0 | 0 | 1 |
| A4 (month_1_4) | `A4_nhom_thang/Y_sample_80_per_month_group_with_replacement.csv` | `104` | 2525 | 80 | 77 | 3 | 3 | 2 |
| A4 (month_5_8) | `A4_nhom_thang/Y_sample_80_per_month_group_with_replacement.csv` | `105` | 2521 | 80 | 80 | 0 | 0 | 1 |
| A4 (month_9_12) | `A4_nhom_thang/Y_sample_80_per_month_group_with_replacement.csv` | `106` | 2562 | 80 | 79 | 1 | 1 | 2 |
| A4 (tong 3 nhom) | `A4_nhom_thang/Y_sample_80_per_month_group_with_replacement.csv` | `104, 105, 106` | 7608 | 240 | 236 | 4 | 4 | 2 |
| A5 | `A5_tuong_quan_hoi_quy/PhuAn_NhaBe_paired_sample_200_with_replacement.csv` | `105` | 7424 | 200 | 200 | 0 | 0 | 1 |

### Chi tiết các ngày được rút lặp
- **A1 & A2**: `2013-02-28` (2 lần), `2014-09-28` (2 lần)
- **A4 (month_1_4)**: `2003-03-22` (2 lần), `2005-04-16` (2 lần), `2020-02-28` (2 lần)
- **A4 (month_9_12)**: `2011-12-13` (2 lần)

## 3. Dữ liệu Bootstrap và Mô phỏng Monte Carlo
- **A1 Bootstrap (`R = 999`)**: rút có hoàn lại `n = 200` từ mẫu A1 (`seed = 2000 + bootstrap_id`, từ `2001` đến `2999`) → `processed_data/A1_uoc_luong/Y_bootstrap_samples_R999.csv` (199800 dòng).
- **A5 Bootstrap cặp (`R = 999`)**: rút có hoàn lại `n = 200` cặp từ mẫu A5 (`seed = 5000 + bootstrap_id`, từ `5001` đến `5999`) → `processed_data/A5_tuong_quan_hoi_quy/PhuAn_NhaBe_paired_bootstrap_samples_R999.csv` (199800 dòng).
- **A6 Mô phỏng Monte Carlo (`R = 1000` mỗi cỡ mẫu)**: căn giữa quần thể cặp (`y_bar = 15.736917`, `x_bar = 8.130191`), sau đó rút có hoàn lại với `n ∈ {30, 100, 200}` và `seed = 106001..107000`, `107001..108000`, `108001..109000` → `processed_data/A6_mo_phong/paired_simulation_samples_R1000.csv` (330000 dòng).
