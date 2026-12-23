# Traffic Flow Prediction for Urban Transportation

Đồ án chuyên ngành (**Major-Project-Group6**) — Dự đoán **Level of Service (LOS)** cho từng đoạn đường tại TP.HCM theo thời gian dựa trên dữ liệu vận tốc thực tế (GPS probe data).

---

## 1. Bài toán

- **Đầu vào:** đặc trưng tĩnh của đoạn đường (chiều dài, cấp đường, loại đường, vận tốc tối đa) + đặc trưng thời gian (giờ, thứ trong tuần, cuối tuần, giờ cao điểm theo giờ Việt Nam UTC+7) + đặc trưng vận tốc lịch sử (cho RF/GB) hoặc **chuỗi các lần đo vận tốc gần nhất** (cho LSTM).
- **Đầu ra:** nhãn **LOS** gồm 6 lớp `A → F` (`A` = lưu thông tốt nhất, `F` = tắc nghẽn nghiêm trọng) — bài toán **phân loại đa lớp, mất cân bằng** (lớp `A` chiếm ~38%).
- **Nguồn dữ liệu (`data/raw/`):** `train.csv` (nhãn LOS), `segment_status.csv` (lịch sử vận tốc), `segments.csv`, `streets.csv` (thông tin hạ tầng đường).

---

## 2. Cấu trúc thư mục

```text
Major-Project-Group6/
├── README.md                  # Tổng quan, kiến trúc, cách chạy nhanh (1 nguồn chính)
├── requirements.txt
├── .gitignore
├── configs/
│   └── config.json            # Cấu hình model, split, seed, paths
├── docs/
│   └── Bao_cao_do_an.docx     # Báo cáo kỹ thuật
├── data/
│   ├── raw/                   # segments.csv, streets.csv, segment_status.csv, train.csv
│   ├── processed/             # dataset_processed.csv, dataset_meta.csv
│   └── splits/                # test_idx.npy, y_test.npy
├── src/
│   ├── config.py              # Đọc configs/config.json và quản lý đường dẫn chung
│   ├── data/                  # fullclean.py, check_pipeline.py
│   ├── models/                # model.py, lstm_model.py, lstm_date_split.py, lstm_multiseed.py
│   ├── evaluation/            # error_analysis.py, analysis_experiments.py, extra_experiments.py
│   ├── visualization/         # analysis_figures.py, diagram.py, make_final_tables.py
│   └── inference/             # predict_demo.py
├── scripts/
│   └── run_all.py             # Điều phối chạy các module trong src/
├── artifacts/                 # Output sinh ra từ pipeline
│   ├── checkpoints/           # lstm_best.pt (và rf.joblib nếu chạy --save)
│   ├── predictions/           # y_pred_Random_Forest.npy, y_pred_Gradient_Boosting.npy, y_pred_LSTM.npy
│   ├── tables/                # Các CSV tổng hợp, err_by_*.csv, best_params.json, class_names.json, model_results.json
│   └── figures/               # Các file biểu đồ .png
└── experiments_archive/       # Lưu trữ kết quả cũ để đối chiếu (baseline gốc, bản thành viên)
```

---

## 3. Cài đặt & chạy nhanh

```bash
pip install -r requirements.txt

# Pipeline chính: fullclean -> model -> lstm_model -> error_analysis -> diagram -> check_pipeline
python scripts/run_all.py

# Thực nghiệm bổ sung: nhiều seed, chia theo segment/ngày, ablation, permutation, bảng cuối, hình
python scripts/run_all.py extras

# Chạy toàn bộ (chính + bổ sung)
python scripts/run_all.py all

# Chỉ chạy một số bước cụ thể
python scripts/run_all.py fullclean model

# Chạy thử nhanh (ghi vào thư mục tạm qua PROJECT_ROOT, không ghi đè kết quả thật)
# PowerShell:
$env:FAST="1"; python scripts/run_all.py all
# Bash:
FAST=1 python scripts/run_all.py all

# Kiểm tra tự động pipeline (múi giờ, không rò rỉ dữ liệu, cùng tập test, nhất quán)
python src/data/check_pipeline.py

# Demo dự đoán trên mẫu tập test (thêm --save để lưu artifacts/checkpoints/rf.joblib)
python src/inference/predict_demo.py
python src/inference/predict_demo.py 20 7 --save
```

> **Lưu ý:**
> - Các bước LSTM (`lstm_model`, `lstm_multiseed`, `lstm_date_split`) cần `torch>=2.0`.
> - Trên 1 CPU: pipeline chính mất ~30 phút (chủ yếu tuning `model.py`); `extras` mất ~1 giờ.
> - Cấu hình seed, chế độ chia (`random` / `group`), số fold CV và siêu tham số LSTM nằm tại `configs/config.json`.

---

## 4. Phương pháp & các lỗi đã khắc phục

| Hạng mục | Nội dung |
|---|---|
| **Xử lý múi giờ** | `period` trong `train.csv` là giờ UTC (đỉnh ùn tắc 23–0h và 9–11h UTC = 6–8h và 16–18h giờ VN). `fullclean.py` quy đổi `utc_ts -> vn_ts = utc_ts + 7h` để tự động xử lý rollover ngày/thứ (13,2% dòng có giờ UTC ≥ 17h). `hour`, `weekday`, `is_weekend`, `is_peak_hour` đều tính theo giờ VN. |
| **Chống rò rỉ nhãn (data leakage)** | `hist_vel_*` chỉ dùng các bản ghi trong `segment_status.csv` có `updated_at < utc_ts` của chính dòng đó (nhân quả từng phút). Dòng không có lịch sử trước đó (~30%) được đánh dấu bằng `no_history_flag` và điền trung vị. |
| **RF / GB** | Tuning bằng `RandomizedSearchCV` (tối ưu `f1_macro`, 3-fold CV trên tập train, `random_state=40`). RF dùng `class_weight='balanced'`; GB dùng `sample_weight='balanced'`. |
| **LSTM (PyTorch)** | Với mỗi dòng, lấy tối đa `SEQ_LEN=10` lần đo vận tốc **trước** `utc_ts` (`causal_only=true`), mỗi bước `[vận tốc chuẩn hóa, log-dt, mask]`; LSTM 2 tầng kết hợp nhánh đặc trưng tĩnh (loại bỏ `hist_vel_*`) → MLP → 6 lớp, early stopping theo `F1-macro` trên validation. |
| **Phân tích & trực quan hóa** | `error_analysis.py` đánh giá theo khung giờ, thứ, cấp/loại đường, tuyến đường và vị trí địa lý (Accuracy, MAE theo bậc LOS, tỉ lệ lỗi nặng ≥ 2 bậc, bias). `diagram.py` che các ô có < 30 mẫu trong heatmap `traffic_by_time.png` để tránh nhiễu cỡ mẫu nhỏ. |

---

## 5. Kết quả chính

### 5.1. Chạy chính — seed 40 (`artifacts/tables/model_results.json`, chia random)

| Mô hình | Accuracy | Precision (macro) | Recall (macro) | F1-macro | F1-weighted |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | **0.6116** | 0.5264 | 0.5295 | **0.5190** | 0.6164 |
| Gradient Boosting | 0.6024 | 0.5104 | 0.5151 | 0.5094 | 0.6101 |
| LSTM | 0.5784 | 0.4843 | 0.5002 | 0.4815 | 0.5791 |

### 5.2. Tổng hợp 3 seed (40, 41, 42) — chia theo dòng (`artifacts/tables/final_results_3seeds_random.csv`)

| Mô hình | Accuracy (mean ± std) | F1-macro (mean ± std) |
|---|---:|---:|
| Baseline: lớp đa số | 0.3829 ± 0.0000 | 0.0923 ± 0.0000 |
| Baseline: lớp phổ biến theo giờ | 0.4575 ± 0.0045 | 0.2831 ± 0.0040 |
| Baseline: lớp phổ biến theo segment | 0.5335 ± 0.0026 | 0.3902 ± 0.0062 |
| LSTM | 0.5717 ± 0.0089 | 0.4732 ± 0.0099 |
| Gradient Boosting | 0.5932 ± 0.0080 | 0.5014 ± 0.0069 |
| **Random Forest** | **0.5983 ± 0.0116** | **0.5070 ± 0.0104** |

### 5.3. So sánh theo cách chia dữ liệu (`artifacts/tables/final_results_all_splits.csv`)

| Cách chia | Random Forest (Acc / F1-macro) | Gradient Boosting (Acc / F1-macro) | LSTM (Acc / F1-macro) | Baseline theo segment (Acc / F1-macro) |
|---|---:|---:|---:|---:|
| Theo dòng (`random`, 3 seed) | 0.5983 / 0.5070 | 0.5932 / 0.5014 | 0.5717 / 0.4732 | 0.5335 / 0.3902 |
| Theo đoạn đường (`segment`, 3 seed) | 0.6013 / 0.5066 | 0.5926 / 0.4987 | — | 0.3770 / 0.0912 |
| **Theo ngày (`date`, 5 fold)** | **0.4731 / 0.3061** | **0.4438 / 0.2880** | **0.4889 / 0.2965** | **0.5264 / 0.3311** |

### 5.4. Nhận xét ngắn gọn

- **Random Forest** dẫn đầu khi chia theo dòng/đoạn đường, nhưng chênh lệch với Gradient Boosting rất nhỏ (~0.5–1 điểm %).
- **Chia theo dòng là cận trên:** khi kiểm tra tổng quát hóa sang **ngày chưa từng thấy** (5-fold `StratifiedGroupKFold` theo ngày VN), cả 3 mô hình đều không vượt baseline theo segment — cho thấy giới hạn chính nằm ở đặc trưng và độ thưa dữ liệu.
- Kết quả cũ chưa sửa leakage/tuning (`baseline_goc_chua_tuning`, `lstm_ban_thanh_vien`, bản rerun seed 41/42 môi trường khác) được lưu trong `experiments_archive/` để tham khảo đối chiếu.

---

## 6. Ghi chú môi trường & tái lập

- Đã thử nghiệm với Python 3.10+ (danh sách phiên bản thư viện cố định trong `requirements.txt`).
- LSTM có thể lệch nhẹ chữ số cuối giữa các máy/môi trường PyTorch khác nhau (xem `experiments_archive/lstm_seed41_42_rerun_other_env.csv`).
- Mọi bảng tổng hợp cuối cùng trong `artifacts/tables/` đều được sinh tự động từ `src/visualization/make_final_tables.py` (không gộp tay).
