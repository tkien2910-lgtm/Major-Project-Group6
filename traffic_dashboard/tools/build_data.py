import json,sys,os,numpy as np,pandas as pd
# Dùng: python build_data.py <thu_muc_project> [duong_dan_data.js]
PROJ=sys.argv[1] if len(sys.argv)>1 else '.'
OUT=sys.argv[2] if len(sys.argv)>2 else os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','js','data.js')
os.chdir(PROJ)
r=lambda x:round(float(x),4)
res=json.load(open('model_results.json'))
dp=pd.read_csv('dataset_processed.csv');dm=pd.read_csv('dataset_meta.csv')
L=list('ABCDEF');dp['y']=dp.LOS.map({l:i for i,l in enumerate(L)})
y=np.load('y_test.npy');idx=np.load('test_idx.npy')
P=[np.load(f'y_pred_{n}.npy') for n in ['Random_Forest','Gradient_Boosting','LSTM']]
cm=[];cls=[]
for p in P:
    C=np.zeros((6,6),int)
    for a,b in zip(y,p):C[a,b]+=1
    cm.append(C.tolist())
    rows=[]
    for k in range(6):
        tp=C[k,k];pr=tp/max(C[:,k].sum(),1);rc=tp/max(C[k,:].sum(),1);f=2*pr*rc/max(pr+rc,1e-9)
        rows.append(dict(p=r(pr),r=r(rc),f=r(f)))
    cls.append(rows)
def E(f,key,lab=None):
    d=pd.read_csv(f);o=[]
    for _,x in d.iterrows():
        z={k:(r(v) if isinstance(v,(float,np.floating)) else v) for k,v in x.items()}
        z['k']=str(lab(x) if lab else x[key]);z['n']=int(x['n']);o.append(z)
    return o
WD=['T2','T3','T4','T5','T6','T7','CN']
err=dict(hour=E('err_by_hour.csv','hour_bin',lambda x:f"{int(x.hour_bin)}h"),
 wd=E('err_by_weekday.csv','weekday_lbl'),blk=E('err_by_block.csv','time_block',lambda x:x.time_block.split('. ',1)[1]),
 type=E('err_by_street_type.csv','street_type'),ring=E('err_by_ring.csv','ring'))
# fix weekday order
err['wd']=sorted(err['wd'],key=lambda x:['T2','T3','T4','T5','T6','T7','CN'].index(x['k']))
# heatmap hour x weekday (weekday 0=Mon)
dp['hh']=np.floor(dp.hour).astype(int)
heat=[]
for h in range(5,23):
    row=[]
    for w in range(7):
        s=dp[(dp.hh==h)&(dp.weekday==w)]
        row.append(None if len(s)<30 else [r(s.y.mean()),len(s)])
    heat.append(dict(h=h,v=row))
pd_=pd.read_csv('per_date_accuracy.csv');pd_=pd_[pd_.n>=3]
date=[dict(d=x.day,a=r(x.accuracy),n=int(x.n)) for x in pd_.itertuples()]
sp=pd.read_csv('final_results_all_splits.csv')
name={'random (theo dong)':'Chia theo dòng'}
def sn(s): return 'Theo ngày (5 fold)' if s.startswith('date') else ('Theo đoạn đường' if s.startswith('group') or 'doan' in s else 'Theo dòng (ngẫu nhiên)')
splits=[dict(split=sn(x.split),model=x.model,acc_mean=r(x.acc_mean),acc_std=r(x.acc_std),f1_mean=r(x.f1_mean),f1_std=r(x.f1_std)) for x in sp.itertuples()]
lh=pd.read_csv('lstm_history.csv');lstm=[{k:r(v) if k!='epoch' else int(v) for k,v in x.items()} for _,x in lh.iterrows()]
pv=pd.read_csv('permutation_vs_impurity.csv',index_col=0).sort_values('perm',ascending=False).head(14)
fi=[dict(f=i,perm=r(x.perm),imp=r(x.impurity)) for i,x in pv.iterrows()]
ab=pd.read_csv('ablation_runs.csv').groupby('config')[['accuracy','f1_macro']].mean().sort_values('f1_macro',ascending=False)
ab=[dict(c=i,f1=r(x.f1_macro),acc=r(x.accuracy)) for i,x in ab.iterrows()]
# points
m=dm.iloc[idx].reset_index(drop=True)
streets=sorted(m.street_name.fillna('?').unique());si={s:i for i,s in enumerate(streets)}
rng=np.random.default_rng(1);sel=rng.choice(len(idx),1800,replace=False)
pts=[dict(la=round((m.lat_snode[i]+m.lat_enode[i])/2,5),lo=round((m.long_snode[i]+m.long_enode[i])/2,5),y=int(y[i]),r=int(P[0][i]),
 s=si[m.street_name.fillna('?')[i]],h=int(np.floor(dp.hour.iloc[idx[i]])),w=int(dp.weekday.iloc[idx[i]])) for i in sel]
sg=pd.read_csv('err_by_street.csv');sg=sg[sg.n>=30]
st=[dict(s=x.street_name,n=int(x.n),a=r(x.accuracy_Random_Forest),g=r(x.accuracy_Gradient_Boosting),l=r(x.accuracy_LSTM)) for x in sg.itertuples()]
D=dict(res=res,n_rows=len(dp),n_seg=int(dm.segment_id.nunique()),los=np.bincount(dp.y,minlength=6).tolist(),y=[0]*len(y),cm=cm,cls=cls,err=err,heat=heat,wd=WD,date=date,splits=splits,lstm=lstm,fi=fi,ab=ab,pts=pts,streets=streets,st=st)
js=json.dumps(D,ensure_ascii=False,separators=(',',':'))
open(OUT,'w',encoding='utf-8').write('// Tự sinh bởi tools/build_data.py — không sửa tay\nconst D='+js+';\n')
print(len(js)//1024,'KB',[s['split'] for s in splits][:6],set(s['split'] for s in splits),len(st),len(streets))
