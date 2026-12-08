# Bài tập lớn Xác suất Thống kê (BTL)

Dự án phân tích dữ liệu mực nước trung bình ngày giai đoạn 1985–2025 tại 7 trạm thủy văn (trọng tâm hai trạm Phú An và Nhà Bè), gồm khâu chuẩn bị dữ liệu (`A0`), các bài toán suy diễn thống kê (`A1`–`A6`) và mô hình hồi quy tuyến tính/Ridge mở rộng (`B`).

---

## 1. Yêu cầu hệ thống

- **Python**: `>= 3.11` (dự án sử dụng Python `3.11` theo `.python-version`).
- **Công cụ quản lý môi trường**: [`uv`](https://docs.astral.sh/uv/) (dự án đã khóa phiên bản thư viện trong `uv.lock`).
- **Các thư viện chính** (khai báo trong `pyproject.toml`):
  - `matplotlib >= 3.11.2`
  - `openpyxl >= 3.1.5`
  - `pandas >= 3.1.1`
  - `scipy >= 1.17.1`
  - (cùng `numpy` được cài đặt theo phụ thuộc)
- **Dữ liệu gốc**: đặt 2 tệp dữ liệu gốc đã phát vào thư mục `raw_data/` trước khi chạy `run_all.py` (do gói phụ lục ZIP không kèm dữ liệu gốc):
  - `raw_data/daily_7stations_1985_2025.csv`
  - `raw_data/hourly_cleaned_wide.csv`

---

## 2. Cấu trúc thư mục

```text
.
├── raw_data/
│   ├── daily_7stations_1985_2025.csv   # Dữ liệu mực nước ngày 7 trạm (1985–2025)
│   └── hourly_cleaned_wide.csv
├── processed_data/                     # Dữ liệu đã tiền xử lý & mẫu trích do A0 sinh ra
│   ├── A1_uoc_luong/
│   ├── A2_so_sanh_thoi_ky/
│   ├── A3_so_sanh_ghep_cap/
│   ├── A4_nhom_thang/
│   ├── A5_tuong_quan_hoi_quy/
│   ├── A6_mo_phong/
│   └── B_mo_hinh_mo_rong/
├── output/                             # Bảng CSV/Excel, biểu đồ kết quả và nhật ký xử lý
│   ├── A0/                             # Nhật ký xử lý dữ liệu & thống kê rút trùng mẫu
│   ├── A1_A2/
│   ├── A3/
│   ├── A4/
│   ├── A5/
│   ├── A6/
│   └── B/
├── src/
│   ├── A0/
│   │   ├── prepare_A_data.py           # Chuẩn bị quần thể, mẫu và bootstrap cho A1–A6
│   │   └── prepare_B_data.py           # Chia train/val/test và chuẩn hóa cho phần B
│   ├── A1_A2/main.py                   # Ước lượng khoảng tin cậy (A1) & kiểm định so sánh hai thời kỳ (A2)
│   ├── A3/main.py                      # So sánh ghép cặp Phú An – Nhà Bè
│   ├── A4/main.py                      # Phân tích phương sai theo nhóm tháng (ANOVA / Welch / Brown-Forsythe)
│   ├── A5/main.py                      # Tương quan & hồi quy tuyến tính đơn (OLS/QR, HC3, bootstrap)
│   ├── A6/main.py                      # Thí nghiệm mô phỏng Monte Carlo (R = 1000)
│   └── B/main.py                       # Mô hình mở rộng OLS & Ridge, đánh giá trên tập test & bootstrap
├── run_all.py                          # Script chạy tuần tự toàn bộ 8 module
├── pyproject.toml
├── uv.lock
└── .python-version
```

---

## 3. Cài đặt môi trường

Thực hiện lần lượt 4 bước sau (từ máy chưa cài đặt gì):

1. **Cài đặt Python `3.11`**:
   - Tải và cài đặt Python `3.11` từ [python.org/downloads](https://www.python.org/downloads/) (trên Windows, nhớ tích chọn **Add python.exe to PATH** khi cài đặt).
   - Kiểm tra cài đặt thành công:
     ```powershell
     python --version
     ```

2. **Cài đặt `uv`**:
   ```powershell
   pip install uv
   ```
   Kiểm tra bằng lệnh (nếu chưa nhận lệnh, hãy đóng và mở lại terminal):
   ```powershell
   uv --version
   ```

3. **Giải nén gói ZIP và thêm dữ liệu gốc**:
   - Tải và giải nén gói phụ lục `BTL_XSTK_phu_luc_tai_lap.zip` về máy.
   - Tạo thư mục `raw_data/` ngay tại thư mục gốc dự án (cùng cấp với `run_all.py`) và sao chép 2 tệp dữ liệu gốc đã phát vào đó:
     - `raw_data/daily_7stations_1985_2025.csv`
     - `raw_data/hourly_cleaned_wide.csv`
   - Mở terminal và di chuyển vào thư mục gốc dự án vừa giải nén.

4. **Cài đặt thư viện cho dự án**:
   Tại thư mục gốc dự án (nơi chứa `pyproject.toml` và `uv.lock`), chạy:
   ```powershell
   uv sync
   ```
   Lệnh này tự động tạo môi trường ảo `.venv` và cài đúng các phiên bản thư viện trong `uv.lock`.

---

## 4. Hướng dẫn chạy dự án

Chạy toàn bộ dự án chỉ với 1 lệnh từ thư mục gốc:

```powershell
uv run python run_all.py
```

## 5. Tổng quan các module và đầu ra

| Thứ tự | Script | Nhiệm vụ chính | Đầu ra chính |
| :---: | :--- | :--- | :--- |
| 1 | `src/A0/prepare_A_data.py` | Tạo quần thể, mẫu lặp có hoàn lại (LCG), mẫu bootstrap/mô phỏng cho A1–A6 và ghi nhật ký xử lý | `processed_data/A1_uoc_luong/` … `A6_mo_phong/`, `output/A0/` |
| 2 | `src/A0/prepare_B_data.py` | Chia dữ liệu theo mốc thời gian `train` (1985–2015), `val` (2016–2020), `test` (2021–2025), điền thiếu, chuẩn hóa theo thống kê `train` và ghi nhật ký xử lý | `processed_data/B_mo_hinh_mo_rong/`, `output/A0/` |
| 3 | `src/A1_A2/main.py` | Ước lượng khoảng tin cậy (KTC t & bootstrap) cho A1; kiểm định t so sánh hai thời kỳ cho A2 và vẽ biểu đồ | `output/A1_A2/` |
| 4 | `src/A3/main.py` | So sánh ghép cặp cùng ngày giữa Phú An và Nhà Bè, đối chiếu sai số chuẩn ghép cặp và độc lập | `output/A3/` |
| 5 | `src/A4/main.py` | So sánh mực nước theo 3 nhóm tháng (`month_1_4`, `month_5_8`, `month_9_12`) bằng ANOVA cổ điển, Welch ANOVA, so sánh cặp Welch–Holm và kiểm tra giả thuyết Brown-Forsythe | `output/A4/` |
| 6 | `src/A5/main.py` | Tương quan Pearson/Spearman và hồi quy tuyến tính đơn (OLS/QR, sai số chuẩn HC3, bootstrap 999 mẫu) | `output/A5/` |
| 7 | `src/A6/main.py` | Thí nghiệm Monte Carlo (`R = 1000`) so sánh tỷ lệ bác bỏ và phương sai của hiệu giữa paired t-test và Welch t-test | `output/A6/` |
| 8 | `src/B/main.py` | Hồi quy đa biến OLS và Ridge (`lambda = 1` chọn qua tập `val`), đánh giá trên tập `test` và kiểm tra độ ổn định hệ số bằng bootstrap (`B = 399`) | `output/B/` |

---

## 6. Hạt giống ngẫu nhiên (Random Seeds)

Tất cả các bước lấy mẫu ngẫu nhiên, bootstrap và mô phỏng đều cố định hạt giống để đảm bảo tái lập hoàn toàn:

- **Phần A (`src/A0/prepare_A_data.py`)**: dùng bộ sinh giả ngẫu nhiên LCG `state = (1103515245 * state + 12345) % 2147483648` và lấy chỉ số `state % N` (lấy mẫu có hoàn lại, giữ nguyên các lượt rút trùng).
- **Phần B (`src/B/main.py`)**: dùng `numpy.random.default_rng(BOOTSTRAP_SEED)`.

| Nhiệm vụ | Thuật toán / Hàm RNG | Hạt giống (`seed`) | Ghi chú |
| :--- | :--- | :--- | :--- |
| `A1 & A2` (mẫu `n = 200`) | LCG | `101` | Rút có hoàn lại từ quần thể 2000–2020 |
| `A1` (bootstrap `R = 999`, `n = 200`) | LCG | `2000 + bootstrap_id` (`2001..2999`) | Rút có hoàn lại từ mẫu A1 |
| `A3` (mẫu cặp `n = 200`) | LCG | `103` | Rút có hoàn lại từ quần thể cặp Phú An – Nhà Bè |
| `A4` (mẫu 3 nhóm tháng, `n = 80`/nhóm) | LCG | `104` (`month_1_4`), `105` (`month_5_8`), `106` (`month_9_12`) | Tổng 240 lượt rút cho 3 nhóm |
| `A5` (mẫu cặp `n = 200`) | LCG | `105` | Rút có hoàn lại từ quần thể cặp Phú An – Nhà Bè |
| `A5` (bootstrap cặp `R = 999`, `n = 200`) | LCG | `5000 + bootstrap_id` (`5001..5999`) | Rút có hoàn lại từ mẫu A5 |
| `A6` (Monte Carlo `R = 1000`/cỡ mẫu) | LCG | `n=30`: `106001..107000`; `n=100`: `107001..108000`; `n=200`: `108001..109000` | Công thức `seed_base * 1000 + replication` |
| `B` (bootstrap theo hàng `B = 399`) | `np.random.default_rng` | `2026` | Cùng mẫu bootstrap cho cả OLS và Ridge |


