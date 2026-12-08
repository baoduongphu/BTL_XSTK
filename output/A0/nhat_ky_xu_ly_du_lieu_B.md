# Nhật ký xử lý dữ liệu phần B (`src/A0/prepare_B_data.py`)

## 1. Nguồn dữ liệu và chia tập theo thời gian
- Tệp nguồn: `raw_data/daily_7stations_1985_2025.csv` (14975 dòng).
- Biến mục tiêu: `PhuAn_mean` (loại bỏ các ngày thiếu `PhuAn_mean` trước khi đưa vào tập `preprocessed`).
- Các biến đầu vào: `BenLuc_mean`, `BienHoa_mean`, `VungTau_mean`, `ThuDau1_mean`, `NhaBe_mean`, `TanAn_mean`.

| Tập | Từ ngày | Đến ngày | Số dòng gốc | Loại do thiếu Y | Số dòng sau xử lý | Tổng ô điền thiếu X |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `train` | 1985-01-01 | 2015-12-31 | 11322 | 63 | 11259 | 185 |
| `val` | 2016-01-01 | 2020-12-31 | 1827 | 0 | 1827 | 0 |
| `test` | 2021-01-01 | 2025-12-31 | 1826 | 33 | 1793 | 698 |

## 2. Tham số điền thiếu và chuẩn hóa Z-score (học hoàn toàn từ tập `train`)
- Giá trị thiếu ở mỗi biến đầu vào được điền bằng trung bình quan sát trên `train` (`imputation`), sau đó chuẩn hóa Z-score `(x - mean_train) / sd_train` cho cả `train`, `val`, `test` nhằm tránh rò rỉ dữ liệu.

| Biến đầu vào | Thiếu (train) | Thiếu (val) | Thiếu (test) | Giá trị điền thiếu (train) | Trung bình (train) | Độ lệch chuẩn (train) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BenLuc_mean` | 0 | 0 | 0 | 14.498257 | 14.498257 | 23.406081 |
| `BienHoa_mean` | 0 | 0 | 0 | 33.001632 | 33.001632 | 29.475040 |
| `VungTau_mean` | 0 | 0 | 0 | -23.286262 | -23.286262 | 18.777931 |
| `ThuDau1_mean` | 1 | 0 | 0 | 19.387543 | 19.387543 | 24.104084 |
| `NhaBe_mean` | 184 | 0 | 0 | 3.374402 | 3.374402 | 21.262034 |
| `TanAn_mean` | 0 | 0 | 698 | 19.060918 | 19.060918 | 27.851762 |
