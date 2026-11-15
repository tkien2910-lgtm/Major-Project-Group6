# Dashboard dự đoán LOS giao thông TP.HCM

```
traffic_dashboard/
├── index.html          # khung trang
├── css/style.css       # giao diện (sáng/tối)
├── js/app.js           # logic + biểu đồ (Chart.js)
├── js/data.js          # dữ liệu (tự sinh)
└── tools/build_data.py # sinh lại data.js từ kết quả project
```

## Mở trang
Bấm đúp `index.html`, hoặc chạy server: `python -m http.server 8000` rồi vào http://localhost:8000
(cần Internet để tải Chart.js từ cdnjs).

## Cập nhật dữ liệu sau khi chạy lại mô hình
```
pip install pandas numpy
python tools/build_data.py /duong/dan/traffic_project_final_v2
```
