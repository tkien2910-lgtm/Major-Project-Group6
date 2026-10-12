# Hướng dẫn cho Người B

## File BẠN viết (cần hiểu rõ, sẽ bị hỏi khi bảo vệ)
| File | Việc làm |
|---|---|
| `02_clean_velocity.py` | Xử lý `segment_status.csv`: tính vận tốc lịch sử theo từng đoạn đường — **có sửa lỗi data leakage** (chỉ dùng bản ghi có `updated_at < date` cần dự đoán, không dùng dữ liệu tương lai) |
| `model_gb.py` | Huấn luyện + đánh giá Gradient Boosting |
| `diagram_evaluation.py` | Vẽ confusion matrix + biểu đồ so sánh Random Forest vs Gradient Boosting |

## File có sẵn trong gói này (KHÔNG phải bạn viết, chỉ để chạy thử được)
- `train_clean.csv` — **do Người A tạo ra**, chỉ cần cột `segment_id`, `date` để `02_clean_velocity.py` biết cần tính lịch sử vận tốc cho cặp nào
- `segment_status.csv` — dữ liệu gốc, input cho `02_clean_velocity.py`
- `dataset_processed.csv` — dữ liệu đã qua đủ 3 bước tiền xử lý, dùng để `model_gb.py` chạy thử ngay
- `data_split.py` — **do Người C viết**, `model_gb.py` PHẢI import file này (không tự viết lại cách chia train/test) để đảm bảo dùng đúng tập test giống Random Forest của A
- `y_test.npy`, `y_pred_Random_Forest.npy`, `y_pred_Gradient_Boosting.npy`, `class_names.json`, `model_results.json` — kết quả mẫu (từ lần chạy thử trước) để `diagram_evaluation.py` có dữ liệu vẽ ngay, không phải chờ A và C chạy xong thật

## Cách chạy thử
```bash
pip install -r requirements.txt

python3 02_clean_velocity.py    # tạo ra velocity_features.csv (chỉ để bạn kiểm tra kết quả của mình)
python3 model_gb.py             # dùng dataset_processed.csv có sẵn để chạy thử, sẽ ghi đè y_pred_Gradient_Boosting.npy
python3 diagram_evaluation.py   # ra confusion_matrices.png, model_comparison.png
```

## Lưu ý khi ghép lại với nhóm thật
Khi làm việc thật, `train_clean.csv` sẽ là file thật do A tạo (không phải
file mẫu đính kèm), và `y_pred_Random_Forest.npy` / `model_results.json`
dùng cho `diagram_evaluation.py` phải lấy từ kết quả thật của A và C, không
dùng file mẫu này.
