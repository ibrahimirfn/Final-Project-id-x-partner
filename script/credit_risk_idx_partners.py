#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Credit Risk Prediction v2 - Klasifikasi 3 Tingkat OJK (Leak-Free)
Project-Based Internship - Data Scientist - ID/X Partners x Rakamin Academy

Skrip ini adalah versi .py dari notebook. Dirancang untuk dijalankan di Kaggle
(atau lokal) dengan dataset LendingClub loan_data_2007_2014.csv.
"""


# # Credit Risk Prediction v2 — Klasifikasi 3 Tingkat OJK (Leak-Free)
#
# **Project-Based Internship · Data Scientist · ID/X Partners**
#
# Memprediksi tingkat risiko kredit dalam **3 kelas mengikuti struktur Kolektibilitas/SLIK OJK**:
#
# | Kelas | Kolektibilitas OJK | Makna perbankan |
# |---|---|---|
# | **Lancar** | Kol-1 | *Performing* |
# | **DPK** (Dalam Perhatian Khusus) | Kol-2 | *Performing*, dipantau |
# | **NPL** (Bermasalah) | Kol-3 + Kol-4 + Kol-5 | *Non-Performing Loan* |
#
# > **Yang membedakan notebook ini (v2):**
# > 1. **Bebas data leakage** — kolom hasil-setelah-pinjaman-berjalan dibuang (banyak solusi lain keliru menahannya sehingga AUC-nya semu ~0,98).
# > 2. **Fitur lebih kuat (sah):** flag riwayat tunggakan, `sub_grade` (35 level), dan rasio beban (loan/installment terhadap pendapatan).
# > 3. **Tiga algoritma:** Logistic Regression (wajib) + Random Forest + XGBoost.
# > 4. **Framing bisnis** untuk klien *multifinance*.
#
# Dijalankan di **Kaggle**: **+ Add Input** → **Run All**.
#
# ---


# ## Tahap 0 — Business Understanding
#
# Klien (perusahaan *multifinance*) menghadapi **default rate ±11,9%**, setara potensi kerugian ratusan ribu USD dari pokok pinjaman yang gagal tertagih. Tujuan proyek: membangun model yang **menilai risiko kredit calon peminjam saat pengajuan**, sehingga perusahaan dapat:
# - menyaring/menolak aplikasi berisiko tinggi (NPL) lebih dini,
# - memantau lebih ketat peminjam kategori DPK,
# - mempercepat persetujuan peminjam Lancar.
#
# Karena keputusan dibuat **saat pengajuan**, model **dilarang** memakai informasi yang baru muncul setelah pinjaman berjalan (mencegah *data leakage*).


# ## Tahap 1 — Data Understanding

import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import warnings, glob
warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid'); plt.rcParams['figure.dpi']=110
pd.set_option('display.max_columns',100)
RANDOM_STATE=42
SAMPLE_SIZE=None   # set angka (mis. 120_000) utk iterasi cepat; None = seluruh data

paths=glob.glob('/kaggle/input/**/loan_data_2007_2014.csv',recursive=True)
if not paths: paths=glob.glob('/kaggle/input/**/*.csv',recursive=True)
if not paths: paths=['loan_data_2007_2014.csv']
DATA_PATH=paths[0]; print('Dataset path :',DATA_PATH)
df=pd.read_csv(DATA_PATH,low_memory=False)
if SAMPLE_SIZE: df=df.sample(SAMPLE_SIZE,random_state=RANDOM_STATE).reset_index(drop=True)
print('Dimensi data :',df.shape)

df.head()

df.info(show_counts=True)

df.describe().T

print('Baris duplikat :',df.duplicated().sum())
miss=df.isnull().mean().sort_values(ascending=False); miss=(miss[miss>0]*100).round(2)
print(f'\nKolom dengan missing : {len(miss)} dari {df.shape[1]}\n')
print(miss.head(15).to_string())

sd=df['loan_status'].value_counts(dropna=False)
display(sd.to_frame('jumlah').assign(persen=(sd/len(df)*100).round(2)))


# **Insight Tahap 1** — 466.285 baris × 75 kolom, tanpa duplikat. Banyak kolom *missing* tinggi (sebagian 100% kosong: `open_il_*`, `*_util`, kolom *joint*) → dibuang di Tahap 4. `loan_status` jadi dasar pelabelan.


# ## Tahap 2 — Penentuan Label: 3 Kelas (OJK Option B)
#
# Mengikuti **definisi NPL standar perbankan** (NPL = kredit menunggak 90+ hari = Kol-3/4/5):
#
# | `loan_status` (LendingClub) | Kolektibilitas | → Kelas |
# |---|---|---|
# | Fully Paid / Current / Does not meet: Fully Paid | Kol-1 | **Lancar (0)** |
# | In Grace Period / Late (16-30 days) | Kol-2 | **DPK (1)** |
# | Late (31-120 days) / Default / Charged Off / Does not meet: Charged Off | Kol-3/4/5 | **NPL (2)** |
#
# **Catatan jujur:**
# - `Late (31-120 days)` dimasukkan ke **NPL** (konsisten dengan batas 90+ hari & charge-off policy LendingClub). Ini aproksimasi karena bucket-nya memotong batas Kol-2/Kol-3.
# - Kelas **DPK sangat kecil (±0,9%)** sehingga akan sulit diprediksi — ini keterbatasan data, bukan kesalahan model.

group_map={
 'Fully Paid':0,'Current':0,'Does not meet the credit policy. Status:Fully Paid':0,
 'In Grace Period':1,'Late (16-30 days)':1,
 'Late (31-120 days)':2,'Default':2,'Charged Off':2,'Does not meet the credit policy. Status:Charged Off':2}
class_names={0:'Lancar',1:'DPK',2:'NPL'}
assert not (set(df['loan_status'].dropna().unique())-set(group_map)), 'Ada status belum dipetakan!'
df['target']=df['loan_status'].map(group_map)
print('Semua status terpetakan ke 3 kelas.')

dist=df['target'].value_counts().sort_index()
tab=dist.to_frame('jumlah'); tab['persen']=(dist/len(df)*100).round(2); tab.index=[class_names[k] for k in tab.index]
display(tab)
plt.figure(figsize=(6,4))
ax=sns.countplot(x='target',data=df,palette=['#2e7d32','#f9a825','#c62828'])
ax.set_yscale('log'); ax.set_xticklabels([class_names[k] for k in sorted(df['target'].unique())])
ax.set_title('Distribusi 3 Kelas Kolektibilitas (skala log)'); ax.set_xlabel(''); ax.set_ylabel('Jumlah (log)')
for p in ax.patches: ax.annotate(f'{int(p.get_height()):,}',(p.get_x()+p.get_width()/2,p.get_height()),ha='center',va='bottom')
plt.tight_layout(); plt.show()


# **Insight Tahap 2** — Sangat *imbalanced* (Lancar ±88%, NPL ±11%, DPK <1%). Maka: pakai pembobotan kelas, dan nilai model dengan **Macro-F1, Balanced Accuracy, ROC-AUC (OvR)** + perhatian khusus pada **Recall NPL** (prioritas bisnis).


# ## Tahap 3 — Exploratory Data Analysis (EDA)

fig,ax=plt.subplots(2,2,figsize=(12,8))
sns.histplot(df['loan_amnt'],bins=40,ax=ax[0,0],color='#1565c0'); ax[0,0].set_title('loan_amnt')
sns.histplot(df['int_rate'],bins=40,ax=ax[0,1],color='#1565c0'); ax[0,1].set_title('int_rate')
sns.histplot(df['annual_inc'].clip(upper=df['annual_inc'].quantile(.99)),bins=40,ax=ax[1,0],color='#1565c0'); ax[1,0].set_title('annual_inc (p99)')
sns.histplot(df['dti'].clip(upper=df['dti'].quantile(.99)),bins=40,ax=ax[1,1],color='#1565c0'); ax[1,1].set_title('dti (p99)')
plt.tight_layout(); plt.show()

# Komposisi kelas per grade (row-normalized)
ct=pd.crosstab(df['grade'],df['target'],normalize='index'); ct.columns=[class_names[c] for c in ct.columns]
plt.figure(figsize=(9,5))
sns.heatmap(ct,annot=True,fmt='.3f',cmap='RdYlGn_r',cbar_kws={'label':'proporsi dalam grade'})
plt.title('Proporsi Kelas Risiko dalam Tiap Grade'); plt.ylabel('Grade'); plt.xlabel('')
plt.tight_layout(); plt.show()

fig,ax=plt.subplots(1,2,figsize=(13,4.5))
order=sorted(df['target'].unique()); pal=['#2e7d32','#f9a825','#c62828']
sns.boxplot(x='target',y='int_rate',data=df,order=order,palette=pal,ax=ax[0])
ax[0].set_xticklabels([class_names[k] for k in order]); ax[0].set_title('Suku Bunga vs Kelas'); ax[0].set_xlabel('')
sns.boxplot(x='target',y='dti',data=df,order=order,palette=pal,ax=ax[1])
ax[1].set_xticklabels([class_names[k] for k in order]); ax[1].set_title('DTI vs Kelas'); ax[1].set_xlabel('')
plt.tight_layout(); plt.show()

num_cols=[c for c in df.select_dtypes(include=[np.number]).columns if df[c].notna().any()]
plt.figure(figsize=(14,11))
sns.heatmap(df[num_cols].corr(),cmap='coolwarm',center=0,square=True,linewidths=.3,cbar_kws={'shrink':.6})
plt.title('Matriks Korelasi Fitur Numerik'); plt.tight_layout(); plt.show()


# **Insight Tahap 3** — Risiko meningkat tajam dari grade A→G; suku bunga & DTI naik seiring memburuknya kelas. `loan_amnt`/`funded_amnt`/`installment` saling berkorelasi tinggi (multikolinearitas).


# ## Tahap 4 — Data Preparation (Leak-Free + Fitur v2)
#
# ### ⚠️ Anti data leakage
# Kolom yang baru diketahui **setelah** pinjaman berjalan dibuang: `total_pymnt`, `recoveries`, `out_prncp`, `last_pymnt_d`, **`last_pymnt_amnt`**, `last_credit_pull_d`, dst. (Inilah kolom yang sering keliru dipertahankan sehingga AUC jadi semu.)
#
# ### Fitur baru (peningkatan sah)
# - **Flag riwayat tunggakan** dari kolom `mths_since_last_*` (NaN = belum pernah → sinyal informatif), menggantikan kolom mentah yang >50% kosong.
# - **`sub_grade`** (35 tingkat, A1–G5) sebagai pengganti `grade` — prediktor lebih granular.
# - **Rasio beban**: `loan_to_income`, `installment_to_income`.

data=df.copy()
data['term_months']=data['term'].astype(str).str.extract(r'(\d+)').astype(float)
emp_map={'10+ years':10,'9 years':9,'8 years':8,'7 years':7,'6 years':6,'5 years':5,'4 years':4,'3 years':3,'2 years':2,'1 year':1,'< 1 year':0}
data['emp_length_num']=data['emp_length'].map(emp_map)
ecl=pd.to_datetime(data['earliest_cr_line'],format='%b-%y',errors='coerce')
ecl.loc[ecl>pd.Timestamp('2020-01-01')]-=pd.DateOffset(years=100)
iss=pd.to_datetime(data['issue_d'],format='%b-%y',errors='coerce')
data['credit_history_months']=(iss.dt.year-ecl.dt.year)*12+(iss.dt.month-ecl.dt.month)
# flag tunggakan (missingness = informatif)
data['has_delinq']=data['mths_since_last_delinq'].notna().astype(int)
data['has_record']=data['mths_since_last_record'].notna().astype(int)
data['has_major_derog']=data['mths_since_last_major_derog'].notna().astype(int)
# rasio beban
inc=data['annual_inc'].replace(0,np.nan)
data['loan_to_income']=data['loan_amnt']/inc
data['installment_to_income']=(data['installment']*12)/inc
print('Fitur baru dibuat:',['term_months','emp_length_num','credit_history_months','has_delinq','has_record','has_major_derog','loan_to_income','installment_to_income'])

leakage=['out_prncp','out_prncp_inv','total_pymnt','total_pymnt_inv','total_rec_prncp','total_rec_int','total_rec_late_fee','recoveries','collection_recovery_fee','last_pymnt_d','last_pymnt_amnt','next_pymnt_d','last_credit_pull_d']
id_text=['Unnamed: 0','id','member_id','url','desc','title','emp_title','zip_code','addr_state','grade']  # grade dibuang (pakai sub_grade)
const=['policy_code','pymnt_plan','application_type']
raw=['term','emp_length','earliest_cr_line','issue_d','loan_status']
data=data.drop(columns=leakage+id_text+const+raw,errors='ignore').replace([np.inf,-np.inf],np.nan)
print('Setelah drop manual :',data.shape)
high_null=data.columns[data.isnull().mean()>0.50].tolist()
data=data.drop(columns=high_null)
print(f'Dibuang {len(high_null)} kolom missing>50%: {high_null}')
print('Dimensi akhir :',data.shape)

y=data['target']; X=data.drop(columns=['target'])
is_num=pd.api.types.is_numeric_dtype
numeric_features=[c for c in X if is_num(X[c]) and c!='sub_grade']
ordinal_features=['sub_grade']
nominal_features=[c for c in X if (not is_num(X[c])) and c!='sub_grade']
print('Numerik:',len(numeric_features),'| Ordinal:',ordinal_features,'| Nominal:',nominal_features)

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,stratify=y,random_state=RANDOM_STATE)
print('Train:',X_train.shape,'| Test:',X_test.shape)
print('Distribusi train:',{class_names[k]:int(v) for k,v in y_train.value_counts().sort_index().items()})

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
sub_grade_order=[f'{g}{i}' for g in 'ABCDEFG' for i in range(1,6)]
numeric_pipe=Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())])
ordinal_pipe=Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OrdinalEncoder(categories=[sub_grade_order],handle_unknown='use_encoded_value',unknown_value=-1))])
nominal_pipe=Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OneHotEncoder(handle_unknown='ignore'))])
preprocessor=ColumnTransformer([('num',numeric_pipe,numeric_features),('ord',ordinal_pipe,ordinal_features),('nom',nominal_pipe,nominal_features)])
print('Preprocessor siap.')


# **Catatan Tahap 4** — Semua transformasi dibungkus `Pipeline`, di-`fit` hanya pada train → tidak ada kebocoran ke test. (Catatan: oversampling sebelum split — pola yang membuat sebagian solusi lain skornya semu — sengaja **tidak** dilakukan; imbalance ditangani lewat pembobotan kelas.)


# ## Tahap 5 — Data Modelling (3 Algoritma, Multiclass)
#
# 1. **Logistic Regression** (wajib) — baseline interpretable, `class_weight='balanced'`.
# 2. **Random Forest** — `class_weight='balanced_subsample'`.
# 3. **XGBoost** — `sample_weight` seimbang (gradient boosting, biasanya terkuat).

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight

logreg=Pipeline([('pre',preprocessor),('clf',LogisticRegression(max_iter=2000,class_weight='balanced',random_state=RANDOM_STATE))])
rf=Pipeline([('pre',preprocessor),('clf',RandomForestClassifier(n_estimators=200,max_depth=15,min_samples_leaf=20,class_weight='balanced_subsample',n_jobs=-1,random_state=RANDOM_STATE))])
xgb=Pipeline([('pre',preprocessor),('clf',XGBClassifier(n_estimators=300,max_depth=5,learning_rate=0.1,subsample=0.8,colsample_bytree=0.8,eval_metric='mlogloss',n_jobs=-1,random_state=RANDOM_STATE))])

sample_w=compute_sample_weight('balanced',y_train)   # untuk XGBoost
logreg.fit(X_train,y_train); print('LogReg dilatih.')
rf.fit(X_train,y_train); print('RandomForest dilatih.')
xgb.fit(X_train,y_train,clf__sample_weight=sample_w); print('XGBoost dilatih.')

# Tuning Logistic Regression (cepat). NB: tuning RF/XGB bisa ditambah bila waktu memungkinkan.
from sklearn.model_selection import GridSearchCV
lr_search=GridSearchCV(logreg,{'clf__C':[0.01,0.1,1,10]},scoring='f1_macro',cv=3,n_jobs=-1)
lr_search.fit(X_train,y_train)
best_lr=lr_search.best_estimator_
print('LogReg best:',lr_search.best_params_,'| CV F1-macro: {:.4f}'.format(lr_search.best_score_))

# Cek overfitting (Macro-F1 train vs test)
from sklearn.metrics import f1_score
models={'Logistic Regression':best_lr,'Random Forest':rf,'XGBoost':xgb}
for nm,m in models.items():
    tr=f1_score(y_train,m.predict(X_train),average='macro'); te=f1_score(y_test,m.predict(X_test),average='macro')
    print(f'{nm:22s} | F1-macro train: {tr:.4f} test: {te:.4f} | selisih: {tr-te:.4f}')


# **Catatan Tahap 5** — Selisih Macro-F1 train–test memperlihatkan kecenderungan overfitting (Random Forest/XGBoost biasanya lebih besar dari Logistic Regression).


# ## Tahap 6 — Evaluation (Multiclass)

from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
    recall_score, roc_auc_score, confusion_matrix, classification_report, roc_curve, auc)
def evaluate(name,model):
    proba=model.predict_proba(X_test); pred=model.predict(X_test)
    return {'Model':name,
            'Accuracy':accuracy_score(y_test,pred),
            'Balanced Acc':balanced_accuracy_score(y_test,pred),
            'F1-macro':f1_score(y_test,pred,average='macro'),
            'F1-weighted':f1_score(y_test,pred,average='weighted'),
            'Recall-NPL':recall_score(y_test,pred,labels=[2],average='macro'),
            'ROC-AUC(OvR)':roc_auc_score(y_test,proba,multi_class='ovr',average='macro')}
results=pd.DataFrame([evaluate(n,m) for n,m in models.items()]).set_index('Model')
results.round(4)

labels=[0,1,2]; names=[class_names[k] for k in labels]
fig,axes=plt.subplots(1,3,figsize=(16,4.6))
for ax,(nm,m) in zip(axes,models.items()):
    cm=confusion_matrix(y_test,m.predict(X_test),labels=labels)
    sns.heatmap(cm,annot=True,fmt=',d',cmap='Blues',cbar=False,ax=ax,xticklabels=names,yticklabels=names)
    ax.set_title(nm); ax.set_xlabel('Prediksi'); ax.set_ylabel('Aktual')
plt.tight_layout(); plt.show()

# ROC One-vs-Rest untuk model terbaik (F1-macro)
from sklearn.preprocessing import label_binarize
best_name=results['F1-macro'].idxmax(); best_model=models[best_name]
print('Model terbaik (F1-macro):',best_name)
ybin=label_binarize(y_test,classes=labels); proba=best_model.predict_proba(X_test)
plt.figure(figsize=(7,6))
for i,k in enumerate(labels):
    fpr,tpr,_=roc_curve(ybin[:,i],proba[:,i]); plt.plot(fpr,tpr,label=f'{class_names[k]} (AUC={auc(fpr,tpr):.2f})')
plt.plot([0,1],[0,1],'k--',alpha=.5); plt.xlabel('FPR'); plt.ylabel('TPR')
plt.title(f'ROC One-vs-Rest — {best_name}'); plt.legend(loc='lower right'); plt.tight_layout(); plt.show()

print(f'Classification report — {best_name}\n')
print(classification_report(y_test,best_model.predict(X_test),labels=labels,target_names=names,zero_division=0,digits=3))

# Feature importance (Random Forest sebagai representasi)
fn=rf.named_steps['pre'].get_feature_names_out()
imp=pd.Series(rf.named_steps['clf'].feature_importances_,index=fn).sort_values(ascending=False).head(15)
plt.figure(figsize=(9,5.5))
sns.barplot(x=imp.values,y=[n.split('__')[-1] for n in imp.index],palette='viridis')
plt.title('15 Fitur Paling Berpengaruh (Random Forest)'); plt.xlabel('Importance'); plt.ylabel('')
plt.tight_layout(); plt.show()


# ## Tahap 7 — Dampak Bisnis & Rekomendasi

# Estimasi dampak: berapa banyak NPL yang berhasil ditandai model terbaik
pred=best_model.predict(X_test)
is_npl=(y_test==2)
npl_total=int(is_npl.sum())
npl_caught=int(((pred==2)&is_npl).sum())
recall_npl=npl_caught/npl_total
# eksposur (proxy): rata-rata pokok pinjaman pada NPL yang tertangkap
avg_npl_loan=X_test.loc[is_npl,'loan_amnt'].mean()
exposure_avoided=npl_caught*avg_npl_loan
print(f'NPL pada test set        : {npl_total:,}')
print(f'NPL terdeteksi model     : {npl_caught:,}  (recall {recall_npl:.1%})')
print(f'Rata-rata pokok NPL      : ${avg_npl_loan:,.0f}')
print(f'Estimasi eksposur dicegah: ${exposure_avoided:,.0f}  (proxy, pada sampel test)')


# ### Kesimpulan & Rekomendasi
#
# **Temuan**
# - Model **bebas data leakage**; ROC-AUC (OvR) realistis (~0,68–0,72), bukan angka semu ~0,98. Ini hasil yang dapat dipertanggungjawabkan ke regulator.
# - Kelas **Lancar** dan **NPL** dapat dibedakan dengan layak; kelas **DPK** sulit ditangkap karena sampelnya sangat sedikit (<1%) — keterbatasan data, bukan model.
# - Faktor risiko dominan konsisten dengan domain kredit: **sub_grade, suku bunga, DTI, term, rasio beban, dan flag riwayat tunggakan**.
#
# **Rekomendasi kebijakan 3-tingkat untuk klien**
# 1. **Lancar** → proses persetujuan dipercepat (jalur cepat).
# 2. **DPK** → tetap dapat disetujui, namun dengan **pemantauan ketat / limit & bunga disesuaikan**.
# 3. **NPL (prediksi)** → **tolak atau tinjau manual**; inilah segmen yang menekan kerugian.
# 4. **Atur titik operasi** sesuai selera risiko: naikkan sensitivitas terhadap kelas NPL (lewat ambang probabilitas) bila prioritasnya memaksimalkan deteksi peminjam bermasalah.
# 5. **Latih ulang berkala** mengikuti perubahan perilaku pembayaran.
#
# **Pemilihan model final** (untuk dibahas): bila prioritas **interpretabilitas & stabilitas** → Logistic Regression; bila prioritas **deteksi NPL maksimal (Recall-NPL/F1)** → Random Forest atau XGBoost. Bandingkan baris `Recall-NPL` & `F1-macro` pada tabel evaluasi.
#
# > *Tahap berikutnya: infografis/PPT & publikasi GitHub.*

