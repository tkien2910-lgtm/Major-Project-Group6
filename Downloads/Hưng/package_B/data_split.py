"""
DATA_SPLIT.PY  —  PHAN DUNG CHUNG (Nguoi C phu trach)
=======================================================
Day KHONG phai mot buoc chay doc lap, ma la 1 MODULE DUNG CHUNG duoc
model_rf.py va model_gb.py import vao. Ly do bat buoc phai co file nay:

  Neu Nguoi A (RF) va Nguoi B (GB) MOI NGUOI TU VIET train_test_split() rieng,
  du dung cung random_state=40, chi can khac thu tu doc cot / khac phien ban
  sklearn cung co rui ro ra 2 tap test KHAC NHAU -> so sanh Accuracy giua
  RF va GB se KHONG CONG BANG (vi 2 mo hinh khong duoc test tren cung 1 de).

  -> Ca hai PHAI import ham get_train_test_split() TU FILE NAY, khong duoc
     tu viet lai logic split.

INTERFACE CONTRACT:
  get_train_test_split() tra ve dung 5 gia tri theo thu tu:
    X_train, X_test, y_train, y_test, class_names
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

RANDOM_STATE = 40
TEST_SIZE = 0.2
DATA_PATH = 'dataset_processed.csv'


def get_train_test_split():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns='LOS')
    y_raw = df['LOS']

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test, le.classes_


if __name__ == '__main__':
    # Chay thu de kiem tra file nay hoat dong doc lap truoc khi nguoi khac dung
    X_train, X_test, y_train, y_test, class_names = get_train_test_split()
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"Cac lop: {list(class_names)}")
