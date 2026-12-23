# Traffic Flow Prediction for Urban Transportation

Do an mon Do an chuyen nganh — Du doan **Level of Service (LOS)** cho tung doan
duong tai TP.HCM theo thoi gian, dua tren du lieu van toc thuc te (GPS probe data).

## 1. Bai toan

- **Dau vao:** dac trung tinh cua doan duong (chieu dai, cap duong, loai duong,
  van toc toi da) + dac trung thoi gian (gio, thu trong tuan) + dac trung van toc
  lich su (RF/GB) hoac **chuoi cac lan do van toc gan nhat** (LSTM).
- **Dau ra:** nhan **LOS** gom 6 lop A → F (A = luu thong tot nhat, F = tac nghen
  nghiem trong) — **phan loai da lop, mat can bang** (lop A ~38%).
- **Nguon du lieu:** `train.csv` (nhan LOS), `segment_status.csv` (lich su van toc),
  `segments.csv`, `streets.csv` (ha tang duong).

## 2. Cau truc thu muc

```
traffic_project_final/
├── train.csv, segment_status.csv, segments.csv, streets.csv   # du lieu goc
│
├── fullclean.py            # B1: tien xu ly + feature engineering
│   ├── dataset_processed.csv   # feature + nhan LOS (dau vao cua model)
│   └── dataset_meta.csv        # segment_id, ten duong, date, period, toa do (KHONG phai feature)
│
├── model.py                # B2a: tuning (RandomizedSearchCV) + danh gia Random Forest / Gradient Boosting
│   └── model_results.json, best_params.json, cv_results_*.csv, feature_importance.csv,
│       y_test.npy, test_idx.npy, y_pred_Random_Forest.npy, y_pred_Gradient_Boosting.npy
├── lstm_model.py           # B2b: LSTM (PyTorch) tren chuoi van toc  — can `pip install torch`
│   └── lstm_best.pt, lstm_history.csv, y_pred_LSTM.npy, (them muc "LSTM" vao model_results.json)
├── error_analysis.py       # B3: phan tich loi sau theo khung gio / loai duong / tuyen duong / vi tri dia ly
│   └── error_by_time.png, error_by_area.png, error_by_geo.png, err_by_*.csv
├── diagram.py              # B4: bieu do tong hop (3 mo hinh)
│   └── los_distribution.png, confusion_matrices.png, feature_importance.png,
│       model_comparison.png, traffic_by_time.png, lstm_training_curve.png
│
├── run_all.py              # chay tuan tu toan bo pipeline
├── extra_experiments.py    # B5: baseline + RF/GB nhieu seed + chia theo segment (group split)
│   └── extra_results_runs.csv, extra_results_summary.csv
├── lstm_multiseed.py       # B5: chay lai LSTM nhieu seed (khong ghi de ket qua goc) -> lstm_multiseed_runs.csv
├── analysis_experiments.py # B6: ablation nhom dac trung, permutation importance, chia theo NGAY (5 fold), phan tich theo ngay,
│                           #     tham do "lich su nhan doan duong"  (chay tiep duoc neu bi ngat; FAST=1 de chay thu)
│   └── ablation_runs.csv, permutation_runs.csv, date_cv_runs.csv, date_cv_folds.csv, date_ablation_runs.csv,
│       date_segprior_runs.csv, per_date_accuracy.csv
├── lstm_date_split.py      # B6: LSTM chia theo ngay (5 fold, cung fold voi analysis_experiments.py) -> lstm_date_runs.csv
├── analysis_figures.py     # B6: ve ablation_f1.png, permutation_importance.png, split_comparison.png, per_date_accuracy.png
├── make_final_tables.py    # B6: SINH bang cuoi tu cac file chay (khong gop tay)
│   └── final_results_3seeds_random.csv (bang 1 bao cao), final_results_all_splits.csv (bang 2: dong / doan duong / ngay)
├── check_pipeline.py       # 13 kiem tra tu dong: mui gio, KHONG ro ri (tinh lai doc lap), cung tap test, nhat quan 2 duong chay
├── predict_demo.py         # demo du doan tren mau tap test (ten duong, gio VN, nhan that/du doan)
├── Bao_cao_do_an.docx      # bao cao ky thuat
├── reference_results/      # ket qua CU de tham khao (xem muc 5) — khong phai ket qua cuoi
├── requirements.txt
└── README.md
```

## 3. Cach chay

```bash
pip install -r requirements.txt
python run_all.py                  # PIPELINE CHINH: fullclean -> model -> lstm_model -> error_analysis -> diagram -> check_pipeline
python run_all.py extras           # THUC NGHIEM BO SUNG: nhieu seed, chia theo segment/ngay, ablation, permutation, bang cuoi
python run_all.py all              # ca hai  => tai tao TOAN BO ket qua trong bao cao
python run_all.py fullclean model  # hoac chi chay mot so buoc
FAST=1 python run_all.py all       # CHAY THU rut gon trong thu muc tam (khong ghi de ket qua that)
python predict_demo.py             # demo du doan (RF huan luyen ~10 giay)
```

- Thoi gian tren 1 CPU: pipeline chinh ~30 phut (chu yeu `model.py`); `extras` ~1 gio (LSTM nhieu seed + chia theo ngay).
- Chay thu `FAST=1 python run_all.py` (pipeline chinh) hoan tat khoang 1,5 phut.

- `model.py` chay lau (tuning RF 25 to hop + GB 8 to hop (N_ITER_GB=8), 3-fold CV); co the giam `N_ITER_RF`/`N_ITER_GB` de chay thu.
- `model.py` va `lstm_model.py` chay truoc/sau deu duoc (model.py chi cap nhat muc RF/GB trong
  `model_results.json`, giu nguyen muc LSTM).
- `SPLIT_MODE` trong `model.py`: `'random'` (mac dinh, chia theo dong, **cung tap test voi LSTM**) hoac
  `'group'` (chia theo `segment_id`). LSTM chi so sanh cong bang voi RF/GB o che do `'random'`.

## 4. Phuong phap (BAN CUOI — da sua 2 loi leakage/mui gio o muc 6)

| Buoc | Noi dung |
|---|---|
| Tien xu ly | Quy doi `period` (UTC) + `date` → `utc_ts` (thoi diem UTC chinh xac tung phut) → `vn_ts` = `utc_ts` + 7h (gio dia phuong, tu dong xu ly rollover ngay/thu). `hour`/`weekday`/`is_weekend`/`is_peak_hour` dua vao MODEL deu tinh tu `vn_ts` (gio VN that). `hist_vel_*` chi dung ban ghi van toc co `updated_at < utc_ts` cua chinh dong do (nhan qua, khong leakage). Dien `max_velocity` thieu theo trung vi cap duong; loai outlier `length` bang IQR; one-hot loai duong; co `no_history_flag` danh dau dong khong co lich su van toc (cold-start, ~30%). |
| RF / GB | Tuning bang `RandomizedSearchCV` (toi uu F1-macro, 3-fold CV tren tap train, tap test giu rieng, random_state=40). RF dung `class_weight='balanced'`, GB dung `sample_weight` can bang tuong ung (GB khong co tham so `class_weight`). |
| LSTM | Voi moi dong (segment, ngay, period) lay toi da 10 lan do van toc **truoc** `utc_ts` cua chinh dong do (`CAUSAL_ONLY=True`, dung cot `utc_ts` moi — khong con suy ngược tu `hour` nhu ban cu vi `hour` gio la gio VN), moi buoc = [van toc, khoang cach thoi gian, mask]; LSTM 2 tang noi voi nhanh dac trung tinh (khong gom `hist_vel_*`) → MLP → 6 lop. Loss co trong so lop, early stopping theo F1-macro tren validation (dung tai epoch 33/80). |
| Phan tich loi | `error_analysis.py` dung lai `hour`/`weekday` (da la gio VN tu fullclean.py, khong +7h lan nua). Ngoai accuracy con dung **MAE theo bac LOS**, **ti le loi nang (≥2 bac)** va **bias**, phan tich theo gio/thu/loai duong/khoang cach toi trung tam. |
| Danh gia | Accuracy, Precision/Recall/F1 (macro & weighted), Confusion Matrix — **ca 3 mo hinh cung mot tap test** (`SPLIT_MODE='random'`, cung `random_state=40`). |

## 5. Ket qua cuoi cung (sau khi sua leakage + mui gio, 3 mo hinh cung dieu kien)

Ket qua seed 40 (chay chinh, `model_results.json`):

| Mo hinh | Accuracy | Precision (macro) | Recall (macro) | F1-macro | F1-weighted |
|---|---|---|---|---|---|
| **Random Forest** | **0.6116** | 0.5264 | 0.5295 | **0.5190** | 0.6164 |
| Gradient Boosting | 0.6024 | 0.5104 | 0.5151 | 0.5094 | 0.6101 |
| LSTM | 0.5784 | 0.4843 | 0.5002 | 0.4815 | 0.5791 |

**Ket qua tong hop 3 seed (40, 41, 42; chia random, trung binh +/- std)** - nen dung bang nay trong bao cao:

| Mo hinh | Accuracy | F1-macro |
|---|---|---|
| Baseline: lop da so | 0.383 | 0.092 |
| Baseline: lop pho bien theo gio | 0.458 +/- 0.005 | 0.283 +/- 0.004 |
| Baseline: lop pho bien theo segment | 0.534 +/- 0.003 | 0.390 +/- 0.006 |
| LSTM | 0.572 +/- 0.009 | 0.473 +/- 0.010 |
| Gradient Boosting | 0.593 +/- 0.008 | 0.501 +/- 0.007 |
| Random Forest | 0.598 +/- 0.012 | 0.507 +/- 0.010 |

Chia theo `segment_id` (doan duong chua tung thay, 3 seed): RF 0.601 +/- 0.010, GB 0.593 +/- 0.014 -> gan nhu khong giam so voi chia random.
(Tham so RF/GB lay tu `best_params.json`, khong tuning lai; LSTM chua chay group split.)

**Nhan xet:**
- Random Forest tot nhat o moi chi so, nhung chenh lech voi 2 mo hinh con lai **khong lon** (RF vs GB: ~1 diem %; RF vs LSTM: ~3-4 diem %) — gioi han hien tai nam o **chat luong/do day dac trung** chu khong phai o lua chon thuat toan.
- Ca 3 mo hinh deu manh o lop **A** (pho bien) va yeu o lop **C** (F1 ~0.15-0.28) — ranh gioi LOS giua cac muc trung binh von kho phan biet.
- LSTM khong vuot troi RF/GB — hop ly vi du lieu chuoi van toc thua (~30% dong khong co lan do nao truoc moc du doan, trung binh chi ~9 lan do/segment tren gan 10 thang).
- So voi ket qua cu trong `reference_results/` (RF 0.720, GB 0.726 — bi leakage; LSTM 0.594 — so sanh khong cong bang vi RF/GB khi do dung du lieu leak): **ket qua moi thap hon nhung dang tin cay hon nhieu**, va day moi la con so nen dung trong bao cao.

## 6. Cac loi da phat hien VA DA SUA (nen trinh bay trong bao cao nhu mot qua trinh dieu tra)

### 6.1 Ro ri nhan qua `hist_vel_*` — DA SUA
Phat hien: moi dong `train.csv` co it nhat 1 ban ghi van toc nam **dung trong period cua chinh no**
(kiem chung: 100% dong), nhieu kha nang day la nguon tao ra nhan LOS — tuc leakage o muc nhan, khong chi
leakage thoi gian thong thuong. **Da sua**: `hist_vel_*` gio chi tinh tu ban ghi co `updated_at < utc_ts`
cua dong do (chinh xac tung phut, khong chi loai theo ngay nhu ban truoc). Ket qua: Accuracy RF giam tu
0.720 (leak) xuong 0.612 (sach) — dung nhu du doan trong qua trinh dieu tra ban dau (uoc luong 0.623 khi
chi loai period, 0.563 khi bo han `hist_vel_*`).

### 6.2 `period` la gio UTC, khong phai gio Viet Nam — DA SUA
Xac nhan: dinh un tac cua du lieu roi vao 23–0h va 9–11h (UTC) = **6–8h va 16–18h gio VN**. Da sua ca 3 hau
qua: (a) `hour`/`weekday` dua vao model gio tinh tu `vn_ts` (gio VN that); (b) `is_peak_hour` gio dung
dung khung gio VN → importance tang tu 0.009 (sai mui gio) len **0.051** (dung mui gio) trong Random Forest —
bang chung truc tiep cho thay fix nay co hieu qua that; (c) 13.2% dong co gio UTC ≥ 17h duoc tu dong gan
dung ve ngay hom sau theo gio VN (qua `vn_ts`), khong con lech `weekday`.

### 6.3 Han che con lai cua LSTM (khong phai loi, la dac diem du lieu)
- ~30% dong khong co lan do van toc nao truoc moc du doan → chuoi toan gia tri 0 (padding), mo hinh chi
  dua vao nhanh dac trung tinh cho nhung dong nay.
- Trung binh ~9 lan do/segment (trung vi 5) tren gan 10 thang, thua va khong deu → khong phai chuoi thoi
  gian day du nhu cac bai toan LSTM dien hinh.
- Chua tuning sieu tham so he thong (RF/GB da tuning bang RandomizedSearchCV, LSTM moi chay 1 cau hinh/1 seed).


### 6.4 Luu y khi doc `traffic_by_time.png` (heatmap gio x thu) — DA SUA hien thi
Sau khi doi sang gio VN, khung 0–4h VN chi co 1–20 mau/gio (sinh ra tu rollover cua UTC 17–23h, phan thua nhat
cua `train.csv`), nen cac o do dam o day la **nhieu do co mau nho**, khong phai quy luat giao thong. `diagram.py`
gio che cac o co < 30 mau (hien thi xam). Bang chung dang tin la so lieu gop ca tuan: 6h/7h/8h VN co 4.174/5.390/1.582
mau, LOS TB ~2.75; 18h VN co 1.430 mau, LOS TB 2.39. Van con nhieu o 30–100 mau nen heatmap chi nen dien giai
o muc **xu huong**; dung `error_by_time.png` (gop theo gio) cho ket luan ve khung gio.

## 7. Doi chieu voi yeu cau cua giao vien (rubric)

| Tieu chi | Trang thai | Ghi chu |
|---|---|---|
| Problem definition (15%) | Da co | Muc 1 — viet lai thanh van de + muc tieu do luong trong bao cao |
| Methodology (20%) | **Hoan thanh**: RF + GB + LSTM, sua leakage + mui gio, 3 cach chia (dong / doan duong / **ngay**), baseline, 3 seed | Giao thuc danh gia day du; uoc luong anh huong cua viec tuning (tham so tuning khong cai thien so voi mac dinh: +0,002 F1) |
| Implementation (20%) | **Hoan thanh**: `run_all.py` / `extras` / `all` / `FAST=1`; bang cuoi sinh tu file chay; `check_pipeline.py` (13 kiem tra tu dong) | Co checkpoint khi tuning; `predict_demo.py` de trinh dien |
| Results & analysis (20%) | **Hoan thanh**: so sanh 3 mo hinh, phan tich loi, **bien anh huong** (ablation + permutation), chia theo ngay, phan tich theo ngay | Phat hien chinh o muc 9 — ket qua theo dong la can tren; chia theo ngay mo hinh khong vuot baseline theo segment |
| Report & documentation (10%) | Da cap nhat `Bao_cao_do_an.docx` (18 trang) | Con phai dien thong tin nhom/GVHD/lop, bang dong gop ca nhan, tra lai tai lieu tham khao roi xoa dong "Luu y" |
| Presentation (10%) | Chua lam (co slide tien do, can lam slide bao ve cuoi ky) | Lam slide, co the ke lai qua trinh dieu tra leakage nhu mot "phat hien" an tuong |
| Individual contribution (5%) | Chua lam (co bang mau trong bao cao) | Phan cong & ghi nhan tung thanh vien (xem lich su chinh sua code) |

**Viec con lai quan trong nhat:** viet bao cao chinh thuc + slide — phan ky thuat (Methodology, Implementation,
Results) co the coi la **hoan thanh voi chat luong tot**, vuot yeu cau toi thieu nho qua trinh dieu tra va sua
loi leakage/mui gio duoc thuc hien nghiem tuc va co kiem chung so lieu ro rang.

## 8. Thuc nghiem bo sung (B5)

- `extra_experiments.py`: 3 baseline + RF/GB (tham so co dinh tu `best_params.json`) x 3 seed x 2 cach chia (random / group). ~8 phut tren 1 CPU.
- `lstm_multiseed.py`: chay `lstm_model.py` trong thu muc tam cho tung seed (mac dinh 41, 42), khong ghi de file goc. Can PyTorch.
  Ket qua LSTM 3 seed nam trong `lstm_multiseed_runs.csv` (seed 41, 42 chay tren may nhom; seed 40 lay tu `model_results.json`).
- Ket luan chinh: thu tu RF >= GB > LSTM on dinh tren ca 3 seed; RF va GB khong phan biet duoc (chenh ~0.5 diem % < std); ca 3 deu hon baseline manh nhat (lop pho bien theo segment) khoang 4-6 diem % accuracy.

## 9. Thuc nghiem bo sung lan 2 (B6): phat hien chinh

Tat ca so lieu nam trong cac file CSV tuong ung (xem muc 2); bang tong hop: `final_results_all_splits.csv`.

| Cach chia | Random Forest (Acc / F1-macro) | Baseline theo segment (Acc / F1-macro) |
|---|---|---|
| Theo dong (3 seed) | 0,598 / 0,507 | 0,534 / 0,390 |
| Theo doan duong (3 seed) | 0,601 / 0,507 | 0,377 / 0,091 |
| **Theo ngay (5 fold, 118 ngay VN)** | **0,473 / 0,306** | **0,526 / 0,331** |

1. **Chia theo dong la can tren.** Chia theo ngay, ca 3 mo hinh (RF/GB/LSTM, F1-macro 0,29–0,31) khong con vuot baseline theo segment (thang o 1/5 fold). Them dac trung "lich su nhan doan duong" (target encoding chong ro ri) chi cai thien +0,008 F1-macro, van thua baseline o 4/5 fold. Nguyen nhan chua lam ro.
2. **Bien anh huong phu thuoc cach chia.** Chia theo dong: nhom *thoi gian* (hour, weekday) va *lich su van toc* quan trong ngang nhau (permutation: giam F1 0,204 / 0,203), ha tang chi 0,028. Chia theo ngay: bo nhom thoi gian lam F1 **tang** (0,306 → 0,352, ca 5/5 fold), bo lich su van toc lam F1 giam manh (→ 0,177).
3. **Permutation vs impurity:** Spearman 0,89, nhung impurity danh gia cao `hist_vel_max/min` (dư thua voi `hist_vel_mean`) va thap `weekday`.
4. **Tuning gan nhu khong giup:** RF tham so mac dinh 0,505 vs da tuning 0,507 F1-macro (3 seed).
5. **"Thu 5/Thu 6 kho" khong phai ket luan vung:** accuracy theo tung ngay dao dong 0,17–0,99; chi Chu nhat (de) va Thu 6 (kho) nhat quan.

### Luu y khi chay lai
- `check_pipeline.py` can `model_results.json`, `extra_results_runs.csv` de chay du 13 kiem tra (thieu thi ghi SKIP).
- `lstm_multiseed.py` ghi them `epochs_run`, `best_epoch`, `best_val_f1` vao `lstm_multiseed_runs.csv`.
- LSTM **khong tai lap tung chu so giua cac may**: chay lai seed 41/42 tren moi truong khac cho accuracy 0,566 / 0,564 (bao cao: 0,562 / 0,575), 35 / 42 epoch; trung binh 3 seed 0,569 / 0,472. Xem `reference_results/lstm_seed41_42_rerun_other_env.csv`.
- `FAST=1` da chay thu: pipeline chinh (~1,5 phut) va cac buoc `extras`; `predict_demo.py` da chay thu (accuracy tap test 0,6116).
