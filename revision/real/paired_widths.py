"""Paired checks for the relative width reductions reported in Section 4."""
from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
df=pd.read_csv(p/'replicates.csv')
out=[]
for name, group in df.groupby('dataset'):
    a=group.pivot(index='replicate',columns='method',values='width')
    assert a.shape==(4000,7) and not a.isna().any().any()
    g=a['Gated MOE-PPI']
    for method in ['Full labelled','Constant simplex','Interaction projection']:
        y=a[method]
        diff=y-g
        pct=100*diff.mean()/y.mean()
        mcse=100*(diff-pct*y/100).sem()/y.mean()
        out.append([name,method,diff.mean(),diff.sem(),pct,mcse])
result=pd.DataFrame(out,columns=['dataset','comparator','paired_reduction','mcse','reduction_percent','mcse_percentage_points'])
result.to_csv(p/'paired_widths.csv',index=False)
print(result.to_string(index=False))
