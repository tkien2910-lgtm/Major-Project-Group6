# Traffic Flow Prediction for Urban Transportation

Du an mon Do an chuyen nganh — Du doan **Level of Service (LOS)** cho tung doan
duong tai TP.HCM theo thoi gian, dua tren du lieu van toc thuc te (GPS probe data).

## 1. Bai toan

- **Dau vao:** dac trung tinh cua doan duong (chieu dai, cap duong, loai duong,
  van toc toi da) + dac trung thoi gian (gio, thu trong tuan, gio cao diem) +
  dac trung thong ke van toc lich su cua doan duong do.
- **Dau ra:** nhan phan loai **LOS (Level of Service)** gom 6 lop A → F
  (A = luu thong tot nhat, F = tac nghen nghiem trong) — day la **bai toan
  phan loai da lop (multi-class classification)**, khac voi du an truoc
  (hoi quy du doan luong).
- **Nguon du lieu:** 4 file CSV do nhom thu thap — `train.csv` (nhan LOS),
  `segment_status.csv` (lich su van toc do duoc), `segments.csv`, `streets.csv`
  (thong tin ha tang duong).

## 2. Cau truc thu muc

```
traffic_project/
├── train.csv                    # du lieu goc: nhan LOS + thuoc tinh doan duong
├── segment_status.csv           # du lieu goc: lich su van toc (GPS probe)
├── segments.csv                 # du lieu goc: topology mang luoi duong (khong dung truc tiep)
├── streets.csv                  # du lieu goc: tham chieu cap duong (khong dung truc tiep)
│
│  --- MODULE 1: TIEN XU LY (chia 3 giai doan tuan tu) ---
├── 01_clean_train.py            # Nguoi A: xu ly train.csv → train_clean.csv
├── train_clean.csv
├── 02_clean_velocity.py         # Nguoi B: xu ly segment_status.csv → velocity_features.csv
├── velocity_features.csv
├── 03_merge_and_encode.py       # Nguoi C: ghep + encode → dataset_processed.csv
├── dataset_processed.csv
├── data_dictionary.txt
│
│  --- MODULE 2: MO HINH (chia theo thuat toan + 1 phan dung chung) ---
├── data_split.py                # DUNG CHUNG: dam bao RF va GB dung CUNG 1 tap test
├── model_rf.py                  # Nguoi A: huan luyen + danh gia Random Forest
├── rf_results.json / y_pred_Random_Forest.npy / feature_importance.csv
├── model_gb.py                  # Nguoi B: huan luyen + danh gia Gradient Boosting
├── gb_results.json / y_pred_Gradient_Boosting.npy
├── compare_models.py            # Nguoi C: gop ket qua 2 mo hinh → model_results.json
├── model_results.json / class_names.json / y_test.npy
│
│  --- MODULE 3: BIEU DO (chia theo nhom bieu do, doc lap hoan toan) ---
├── diagram_eda.py                # Nguoi A: los_distribution.png, traffic_by_time.png
├── diagram_evaluation.py         # Nguoi B: confusion_matrices.png, model_comparison.png
├── diagram_features.py           # Nguoi C: feature_importance.png, error_by_road_type.png
│
├── requirements.txt
└── README.md
```

**Thu tu chay bat buoc** (vi co phu thuoc giua cac buoc):
```
01_clean_train.py → 02_clean_velocity.py → 03_merge_and_encode.py
        → model_rf.py → model_gb.py → compare_models.py
        → diagram_eda.py / diagram_evaluation.py / diagram_features.py (3 file nay chay thu tu nao cung duoc)
```

## 2b. Nguyen tac chia viec cho 3 thanh vien (A, B, C)

| Module | Nguoi A | Nguoi B | Nguoi C | Phan dung chung bat buoc |
|---|---|---|---|---|
| Tien xu ly | Xu ly `train.csv` | Xu ly `segment_status.csv` (co xu ly leakage) | Ghep + encode + kiem tra chat luong | Thong nhat ten cot (`segment_id`, `date`) truoc khi code |
| Mo hinh | Random Forest | Gradient Boosting | So sanh + tong hop ket qua | `data_split.py` — CA HAI PHAI dung chung file nay, khong tu viet lai train_test_split |
| Bieu do | EDA (`diagram_eda.py`) | Danh gia mo hinh (`diagram_evaluation.py`) | Dac trung + phan tich loi (`diagram_features.py`) | Khong co — 3 file doc lap hoan toan |

**Vi sao khong the chia deu tuyet doi ve so dong code:** module Bieu do de chia deu nhat (moi nguoi so huu 2 bieu do doc lap); module Mo hinh can 1 phan dung chung nho (`data_split.py`) de dam bao cong bang khi so sanh; module Tien xu ly kho chia deu nhat vi cac buoc phu thuoc du lieu chat che. Nguoi C duoc giao it bieu do hon (2 thay vi tuong duong) nhung bu lai bang vai tro tich hop (`03_merge_and_encode.py`, `compare_models.py`) — tong khoi luong cong viec giua 3 nguoi tuong doi can bang.

## 2c. Vi sao chia 3 giai doan cho tien xu ly thay vi chia theo cot/theo file

Tien xu ly KHONG chia deu theo cot duoc vi cac phep bien doi phu thuoc lan
nhau (loai outlier lam thay doi so dong, one-hot phai chay tren toan bo cot
cung luc...). Thay vao do, du lieu duoc chia theo **giai doan pipeline**,
moi giai doan co "hop dong giao dien" (interface contract) ro rang ve cot
dau vao/dau ra, cho phep 3 nguoi code song song ma khong xung dot:

| Giai doan | Nguoi phu trach | Input | Output |
|---|---|---|---|
| 1. Xu ly train.csv | A | `train.csv` | `train_clean.csv` (co segment_id, date de GD2 join) |
| 2. Xu ly segment_status.csv | B | `train_clean.csv` (chi lay segment_id, date) + `segment_status.csv` | `velocity_features.csv` |
| 3. Ghep + encode | C | `train_clean.csv` + `velocity_features.csv` | `dataset_processed.csv` |

## 2d. Sua loi Data Leakage (quan trong)

Phien ban dau tien (fullclean.py cu, da bo) tinh trung binh/min/max van toc
lich su bang **toan bo** lich su cua segment, bao gom ca cac ban ghi o
**tuong lai** so voi ngay can du doan → gay leakage. Kiem tra thuc te: 100%
cac cap (segment, ngay) bi anh huong.

`02_clean_velocity.py` da sua: chi dung cac ban ghi van toc co
`updated_at < date can du doan`. Ket qua: khoang 40% cac cap (segment, ngay)
khong co lich su nao truoc do (cold-start), duoc danh dau bang cot
`no_history_flag` va dien trung vi.

**Anh huong toi ket qua:** sau khi sua loi, Accuracy giam tu ~0.72 xuong con
**~0.61**. Day la con so dang tin cay hon, nen dung con so nay trong bao cao,
kem giai thich ro trong phan "Han che" rang phien ban truoc bi leakage.

## 3. Phuong phap

| Buoc | Noi dung |
|---|---|
| Tien xu ly | Quy doi `period` → gio trong ngay; tinh thong ke van toc lich su (mean/std/min/max) tu `segment_status.csv` theo tung `segment_id`; dien gia tri thieu `max_velocity` theo trung vi cap duong; loai outlier `length` bang IQR; one-hot encode loai duong. |
| Mo hinh | **Random Forest**, **Gradient Boosting** (theo goi y de tai). Su dung `class_weight='balanced'` cho RF de giam anh huong mat can bang du lieu (lop A chiem ~38%). |
| Danh gia | Accuracy, Precision/Recall/F1 (macro & weighted), Confusion Matrix — phu hop vi day la bai toan da lop, khong can bang. |

## 4. Ket qua hien tai (baseline, DA SUA LEAKAGE)

| Mo hinh | Accuracy | F1-macro |
|---|---|---|
| Random Forest | ~0.61 | ~0.51 |
| Gradient Boosting | ~0.62 | ~0.50 |

So sanh voi ket qua truoc khi sua leakage (~0.72-0.73) de thay ro muc do
anh huong cua loi phuong phap luan — nen dua ca 2 con so vao bao cao kem
giai thich, the hien tu duy phan bien tot.

Ca hai mo hinh van du doan tot lop **A** (luu thong tot, chiem da so) nhung
kho hon ro ret o cac lop giua **C/D/E** sau khi khong con "gian lan" bang
thong tin tuong lai — day la ket qua thuc te hon, phan anh dung do kho cua
bai toan.

## 5. Doi chieu voi yeu cau cua giao vien (rubric)

| Tieu chi (rubric) | Trang thai | Ghi chu |
|---|---|---|
| Problem definition (15%) | Da co | Xem muc 1 — can nhom viet lai thanh van de + muc tieu do luong ro rang trong bao cao |
| Methodology (20%) | Dat baseline | Da co RF + GB; **con thieu LSTM** theo de xuat cua giao vien |
| Implementation (20%) | Chay duoc, co ket qua | Pipeline chay end-to-end, tai tao duoc |
| Results & analysis (20%) | Mot phan | Da co metric + confusion matrix; **can them so sanh/ban luan sau hon** (vi du: anh huong tung nhom dac trung, phan tich loi theo khung gio/loai duong) |
| Report & documentation (10%) | Chua lam | Can viet bao cao ky thuat rieng (khong phai file README nay) |
| Presentation (10%) | Chua lam | Can lam slide |
| Individual contribution (5%) | Chua lam | Can phan cong & ghi nhan dong gop tung thanh vien |

## 6. Yeu cau moi truong

Xem `requirements.txt`.
