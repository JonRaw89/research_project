import json
import pandas as pd
from scipy import stats

# load results
with open('results/combined_results.json', 'r') as f:
    raw_data = json.load(f)

records = []
for entry in raw_data:
    data = entry['data']
    cond = data['condition']
    cond_name = data['condition_name']
    seed = data['seed']
    det = data['detection']
    loc = data['localisation']
    records.append({
        'condition': cond,
        'condition_name': cond_name,
        'seed': seed,
        'auc_roc': det['auc_roc'],
        'f1': det['f1'],
        'precision': det['precision'],
        'recall': det['recall'],
        'top1_strict': loc['top1_acc'],
        'top5_strict': loc['top5_acc'],
        'top10_strict': loc['top10_acc'],
        'top1_tol': loc['top1_acc_tolerant'],
        'top5_tol': loc['top5_acc_tolerant'],
        'top10_tol': loc['top10_acc_tolerant'],
        'mtd': loc['mtd_rank']
    })

df = pd.DataFrame(records)

condition_order = ['Full Model', '-Elevation', '-BaseDemand', '-Length', '-Diameter', '-Roughness', 'TopologyOnly']
df['condition_name'] = pd.Categorical(df['condition_name'], categories=condition_order, ordered=True)

# detection results
det_metrics = ['auc_roc', 'f1', 'precision', 'recall']
det_summary = df.groupby('condition_name')[det_metrics].agg(['mean', 'std']).round(3)
det_summary = det_summary.reindex(columns=[(m, 'mean') for m in det_metrics] + [(m, 'std') for m in det_metrics])
print("\nTable 1: Detection Performance (mean ± std)\n")
print(det_summary.to_string())
det_summary.to_csv('results/result_data/table_1_detection.csv')


# det pairsed t-tests
auc_pivot = df.pivot(index='seed', columns='condition_name', values='auc_roc')
full_auc = auc_pivot['Full Model']
results_ttest = []

for cond in condition_order:
    if cond == 'Full Model':
        continue

    ablated_auc = auc_pivot[cond]
    valid = full_auc.notna() & ablated_auc.notna()
    t_stat, p_val = stats.ttest_rel(full_auc[valid], ablated_auc[valid])
    delta = (full_auc[valid] - ablated_auc[valid]).mean()

    results_ttest.append({
        'Condition': cond,
        'ΔAUC': round(delta, 3),
        't-statistic': round(t_stat, 3),
        'p-value (uncorr)': round(p_val, 3),
        'Bonferroni p': round(min(1.0, p_val * 6), 3)
    })

df_ttest = pd.DataFrame(results_ttest)
print("\nTable 2:Paired t-tests\n")
print(df_ttest.to_string(index=False))
df_ttest.to_csv('results/result_data/table_2_ttest.csv')


# localisation stats
loc_metrics_strict = ['top1_strict', 'top5_strict', 'top10_strict']
loc_metrics_tol = ['top1_tol', 'top5_tol', 'top10_tol']

# strict top-k 
strict_summary = df.groupby('condition_name')[loc_metrics_strict].agg(['mean', 'std']) * 100
strict_summary = strict_summary.reindex(columns=[(m, 'mean') for m in loc_metrics_strict] + [(m, 'std') for m in loc_metrics_strict])
print("\nTable 3: Strict Localisation\n")
print(strict_summary.to_string())
strict_summary.to_csv('results/result_data/table_3_strict_localisation.csv')

# tolerant top-k 
tol_summary = df.groupby('condition_name')[loc_metrics_tol].agg(['mean', 'std']) * 100
tol_summary = tol_summary.reindex(columns=[(m, 'mean') for m in loc_metrics_tol] + [(m, 'std') for m in loc_metrics_tol])
print("\nTable 4: Tolerant Localisation\n")
print(tol_summary.to_string())
tol_summary.to_csv('results/result_data/table_4_tolerant_localisation.csv')

# MTD 
mtd_summary = df.groupby('condition_name')['mtd'].agg(['mean', 'std']).round(4)
print("\nTable 5: MTD (Mean True Distance) summary\n")
print(mtd_summary.to_string())
mtd_summary.to_csv('results/result_data/table_5_mtd_summary.csv')
