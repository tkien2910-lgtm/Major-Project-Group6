"""
ANALYSIS_FIGURES.PY - ve 4 bieu do cho phan "Results & analysis" tu ket qua cua analysis_experiments.py:
  ablation_f1.png            F1-macro khi bo / chi giu tung nhom dac trung (RF, trung binh +/- std qua seed)
  permutation_importance.png Do giam F1-macro khi xao tron dac trung / nhom dac trung + doi chieu voi impurity importance
  split_comparison.png       Accuracy & F1-macro theo cach chia: dong / doan duong / ngay
  per_date_accuracy.png      Accuracy cua tung ngay (>=30 mau test) theo thu trong tuan
Doc duoc ca khi ket qua moi chi co mot phan (chay thu FAST=1): bieu do nao thieu du lieu thi bo qua.
(Nhan bieu do khong dau, cung phong cach cac bieu do khac cua du an.)
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import TABLES_DIR, FIGURES_DIR, FEATURE_IMPORTANCE_CSV, ensure_dirs

ensure_dirs()
plt.style.use('seaborn-v0_8-darkgrid')
made = []

# ---------------------------------------------------------------- 1. ablation
ablation_path = TABLES_DIR / 'ablation_runs.csv'
date_ablation_path = TABLES_DIR / 'date_ablation_runs.csv'
if ablation_path.exists():
    a = pd.read_csv(ablation_path)
    g = a.groupby('config').agg(f1=('f1_macro', 'mean'), sd=('f1_macro', 'std'), n=('seed', 'size')).fillna(0)
    order = ['Day du (25 dac trung)', '- ha tang', '- thoi gian', '- lich su van toc',
             'Chi ha tang', 'Chi thoi gian', 'Chi lich su van toc', 'RF tham so mac dinh (chua tuning)']
    g = g.reindex([o for o in order if o in g.index])
    has_date = date_ablation_path.exists()
    fig, axes = plt.subplots(1, 2 if has_date else 1, figsize=(17 if has_date else 10, 5.5), gridspec_kw={'width_ratios': [1.5, 1]} if has_date else None)
    axes = np.atleast_1d(axes)
    ax = axes[0]
    colors = ['seagreen'] + ['indianred'] * 3 + ['steelblue'] * 3 + ['grey']
    y = np.arange(len(g))[::-1]
    ax.barh(y, g['f1'], xerr=g['sd'], color=colors[:len(g)], edgecolor='black', capsize=3)
    for yi, v, s_ in zip(y, g['f1'], g['sd']):
        ax.text(v + s_ + 0.006, yi, f'{v:.3f}', va='center', fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(g.index)
    ax.axvline(0.390, color='black', ls='--', lw=1.2); ax.text(0.392, len(g) - 0.45, 'baseline theo segment (0.390)', fontsize=8)
    ax.set_xlim(0, 0.62); ax.set_xlabel('F1-macro (RF, trung binh +/- std qua 3 seed)')
    ax.set_title('(a) Chia theo dong: do = bo nhom, xanh duong = chi giu nhom', fontsize=11, fontweight='bold')
    if has_date:
        dd = pd.read_csv(date_ablation_path)
        gd = dd.groupby('config').agg(f1=('f1_macro', 'mean'), sd=('f1_macro', 'std')).fillna(0)
        gd = gd.reindex([o for o in ['Day du (25 dac trung)', '- weekday, is_weekend', '- thoi gian (4)', '- lich su van toc'] if o in gd.index])
        y2 = np.arange(len(gd))[::-1]
        axes[1].barh(y2, gd['f1'], xerr=gd['sd'], color=['seagreen'] + ['indianred'] * (len(gd) - 1), edgecolor='black', capsize=3)
        for yi, v, s_ in zip(y2, gd['f1'], gd['sd']):
            axes[1].text(v + s_ + 0.006, yi, f'{v:.3f}', va='center', fontsize=9)
        axes[1].set_yticks(y2); axes[1].set_yticklabels(gd.index)
        axes[1].set_xlim(0, 0.62); axes[1].set_xlabel(f'F1-macro (RF, trung binh +/- std qua {int(dd.fold.nunique())} fold)')
        axes[1].set_title('(b) Chia theo NGAY (ngay chua thay)', fontsize=11, fontweight='bold')
    plt.suptitle('Ablation theo nhom dac trung', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95]); plt.savefig(FIGURES_DIR / 'ablation_f1.png', dpi=300); plt.close(); made.append('ablation_f1.png')

# ---------------------------------------------------------------- 2. permutation importance
perm_path = TABLES_DIR / 'permutation_runs.csv'
if perm_path.exists():
    p = pd.read_csv(perm_path)
    rf = p[p.model == 'Random Forest']
    gb = p[p.model == 'Gradient Boosting']
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    # (a) nhom
    grp = rf[rf.kind == 'group'].groupby('name')['drop_f1'].agg(['mean', 'std']).fillna(0).sort_values('mean')
    ax = axes[0]
    ax.barh(grp.index, grp['mean'], xerr=grp['std'], color='seagreen', edgecolor='black', capsize=3, label='Random Forest')
    gbg = gb[gb.kind == 'group'].set_index('name')['drop_f1'] if len(gb) else None
    if gbg is not None:
        ax.scatter([gbg.get(n, np.nan) for n in grp.index], range(len(grp)), color='darkorange', zorder=5, s=60, label='Gradient Boosting (seed 40)')
    ax.set_title('(a) Xao tron ca NHOM dac trung', fontweight='bold'); ax.set_xlabel('Giam F1-macro'); ax.legend(fontsize=8)
    # (b) top dac trung
    ft = rf[rf.kind == 'feature'].groupby('name')['drop_f1'].agg(['mean', 'std']).fillna(0).sort_values('mean')
    top = ft.tail(12)
    axes[1].barh(top.index, top['mean'], xerr=top['std'], color='steelblue', edgecolor='black', capsize=3)
    axes[1].set_title('(b) Top 12 dac trung (xao tron tung cot, RF)', fontweight='bold'); axes[1].set_xlabel('Giam F1-macro')
    # (c) doi chieu impurity vs permutation
    imp = pd.read_csv(FEATURE_IMPORTANCE_CSV, index_col=0).iloc[:, 0]
    comp = pd.DataFrame({'perm': ft['mean'], 'impurity': imp}).dropna()
    rho = spearmanr(comp['perm'], comp['impurity'])[0]
    axes[2].scatter(comp['impurity'], comp['perm'], color='purple', s=45)
    for n, r in comp.sort_values('perm').tail(6).iterrows():
        axes[2].annotate(n, (r['impurity'], r['perm']), fontsize=8, xytext=(4, 3), textcoords='offset points')
    axes[2].set_xlabel('Impurity importance (RF)'); axes[2].set_ylabel('Permutation importance (giam F1-macro)')
    axes[2].set_title(f'(c) Hai cach do co dong thuan? Spearman rho = {rho:.2f}', fontweight='bold')
    plt.suptitle('Permutation importance tren tap test (3 lan hoan vi moi dac trung)', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95]); plt.savefig(FIGURES_DIR / 'permutation_importance.png', dpi=300); plt.close(); made.append('permutation_importance.png')
    comp.assign(spearman=rho).to_csv(TABLES_DIR / 'permutation_vs_impurity.csv')

# ---------------------------------------------------------------- 3. so sanh cach chia
all_splits_path = TABLES_DIR / 'final_results_all_splits.csv'
if all_splits_path.exists():
    s = pd.read_csv(all_splits_path)
    models = [m for m in ['Random Forest', 'Gradient Boosting', 'LSTM', 'Baseline: lop pho bien theo segment'] if m in set(s.model)]
    splits = [x for x in ['random (theo dong)', 'segment (doan duong chua thay)', 'date (ngay chua thay, 5 fold)'] if x in set(s.split)]
    short = {'random (theo dong)': 'Theo dong', 'segment (doan duong chua thay)': 'Theo doan duong', 'date (ngay chua thay, 5 fold)': 'Theo ngay'}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, (col, sd, title) in zip(axes, [('acc_mean', 'acc_std', 'Accuracy'), ('f1_mean', 'f1_std', 'F1-macro')]):
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            vals, errs = [], []
            for sp in splits:
                r = s[(s.split == sp) & (s.model == m)]
                vals.append(r[col].iloc[0] if len(r) else np.nan); errs.append(r[sd].iloc[0] if len(r) else 0)
            ax.bar(np.arange(len(splits)) + (i - (len(models) - 1) / 2) * w, vals, w, yerr=errs, capsize=3, label=m.replace('Baseline: lop pho bien theo segment', 'Baseline (theo segment)'))
        ax.set_xticks(range(len(splits))); ax.set_xticklabels([short[x] for x in splits]); ax.set_ylabel(title); ax.set_title(title, fontweight='bold')
    axes[0].legend(fontsize=8)
    plt.suptitle('Ket qua theo cach chia du lieu (thanh sai so = std qua seed hoac fold)', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95]); plt.savefig(FIGURES_DIR / 'split_comparison.png', dpi=300); plt.close(); made.append('split_comparison.png')

# ---------------------------------------------------------------- 4. do chenh lech giua cac ngay
per_date_path = TABLES_DIR / 'per_date_accuracy.csv'
if per_date_path.exists():
    d = pd.read_csv(per_date_path); d = d[d['n'] >= 30]
    lab = ['T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'CN']
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.scatter(d['weekday'] + rng.uniform(-0.15, 0.15, len(d)), d['accuracy'], s=d['n'] * 0.6, alpha=0.65, color='steelblue', edgecolor='navy')
    m = d.groupby('weekday')['accuracy'].agg(['mean', 'std', 'count'])
    ax.errorbar(m.index, m['mean'], yerr=m['std'].fillna(0), fmt='D', color='red', capsize=6, label='trung binh +/- std giua cac ngay')
    for wd, r in m.iterrows():
        ax.text(wd + 0.2, r['mean'], f"{r['mean']:.2f}\n(n={int(r['count'])} ngay)", fontsize=8, va='center')
    ax.set_xticks(range(7)); ax.set_xticklabels(lab); ax.set_ylim(0, 1.05); ax.set_xlim(-0.5, 6.9)
    ax.set_ylabel('Accuracy cua tung ngay (RF, seed 40)'); ax.legend(loc='lower right')
    ax.set_title('Accuracy theo tung NGAY (cham tron, kich thuoc ~ so mau test; chi ngay >= 30 mau)', fontsize=12, fontweight='bold')
    plt.tight_layout(); plt.savefig(FIGURES_DIR / 'per_date_accuracy.png', dpi=300); plt.close(); made.append('per_date_accuracy.png')

print("Da ve:", made if made else "khong co bieu do nao (chua co ket qua thuc nghiem)")
