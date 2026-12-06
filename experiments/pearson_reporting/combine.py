"""Combine four patient groups and verify R² reproduction against frozen results."""
import json
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from evaluate import OUT,ROOT,CONDITIONS,digest

cv=pd.concat([pd.read_csv(OUT/f'cv_{i}.csv') for i in range(4)],ignore_index=True)
ad=pd.concat([pd.read_csv(OUT/f'adaptation_{i}.csv') for i in range(4)],ignore_index=True)
old=pd.read_csv(ROOT/'results/refined_stress_v1/agreement.csv')
max_error=0.
for _,row in ad.iterrows():
    manufacturer,region=row['group'].split(' ')
    ref=old[(old.manufacturer==manufacturer)&(old.region==region)&(old.condition==row.condition)].iloc[0]
    for name in ('parent','refined','adapter'):
        error=abs(row[name+'_r2']-ref[name]);max_error=max(max_error,error)
        assert error<1e-10,(row['group'],row.condition,name,error)
arrays=[]
for i in range(4):
    with np.load(OUT/f'adaptation_{i}_bootstrap.npz') as f:arrays.append(dict(f))
records=[]
for c in CONDITIONS:
    row=dict(study='adaptation',group='equal-group mean',patients=117,slabs=3432,condition=c)
    for key in arrays[0]:
        if key.startswith(c+'__'):
            vals=np.mean([a[key] for a in arrays],axis=0);name=key.split('__')[1]
            row[name]=vals[0];row[name+'_low'],row[name+'_high']=np.quantile(vals[1:],[.025,.975])
    records.append(row)
cv.to_csv(OUT/'cv.csv',index=False);ad.to_csv(OUT/'adaptation.csv',index=False)
pd.DataFrame(records).to_csv(OUT/'overall.csv',index=False)
manifest={'completed_utc':datetime.now(timezone.utc).isoformat(),'status':'complete','post_hoc_metric_extension':True,'bootstrap':2000,'metric':'signed mean feature-wise Pearson r; original R² retained','r2_reproduction_max_abs_error':max_error,'tests':'3 known-answer tests passed, including affine bias, signed/constant features and patient resampling','code_sha256':{str(p.relative_to(ROOT)):digest(p) for p in (OUT.parent.parent/'experiments/pearson_reporting').glob('*.py')}}
(OUT/'analysis.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(cv[cv.condition.isin(['dose_0.025','views_8'])][['group','condition','measurement_r','image_r','frozen_r']].to_string(index=False))
print(pd.DataFrame(records)[['condition','parent_r','refined_r','adapter_r','refined_vs_adapter_r','refined_vs_adapter_r_low','refined_vs_adapter_r_high']].to_string(index=False))
print('Maximum R² reproduction error:',max_error)
