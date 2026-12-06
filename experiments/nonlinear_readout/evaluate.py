"""Score all frozen support-selected heads once on the pre-existing common cohort."""
import json
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from core import ROOT,legacy,predict,sha
from train import OUT,ready

CONDITIONS=['supplied_low','routine',*legacy.fs.STRESS_CONDITIONS]


def summary_row(manufacturer,region,n,condition,metrics,draw='mean'):
    row={'manufacturer':manufacturer,'region':region,'n_evaluation':n,'condition':condition,'draw':draw}
    for key,values in metrics.items():
        row[key]=float(values[0])
        row[key+'_low'],row[key+'_high']=map(float,np.quantile(values[1:],[.025,.975]))
    return row


def group(fold,letter,design,frozen):
    ids=sorted(design['common'][letter])
    manufacturer,region=legacy.GROUPS[fold],legacy.REGIONS[letter]
    store=legacy.fs.Store(dict.fromkeys(design['test'],fold))
    rng=np.random.default_rng([20261203,fold,ord(letter)])
    weights=np.vstack([np.ones(len(ids)),rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),2000)])
    def scores(pairs):
        return legacy.fs.r2s([legacy.fs.sums(x,y) for x,y in pairs],weights)[0]
    heads,old,refined=[],[],[]
    for draw in range(2):
        name=f'{manufacturer}_{region}_draw{draw}'
        head=torch.load(OUT/'heads'/f'{name}.pt',map_location='cpu',weights_only=True)
        meta=head['metadata']
        support=sorted(p for p in design['adapt'][f'10_{draw}'] if p.startswith(letter))
        if meta['support']!=support or set(ids)&set(support) or meta['frozen_files']!=frozen['files']:
            raise ValueError('Head support/code provenance mismatch')
        if sha(ROOT/meta['base_checkpoint'])!=meta['base_sha256'] or sha(ROOT/meta['published_head'])!=meta['published_head_sha256']:
            raise ValueError('Parent model changed')
        for path,digest in meta['support_input_sha256'].items():
            if sha(ROOT/path)!=digest:
                raise ValueError('Support input changed')
        heads.append(head)
        with np.load(ROOT/meta['published_head'],allow_pickle=False) as f:
            old.append(dict(f))
        folder=ROOT/'results/backbone_refinement_v1'/('draw1' if draw else '')
        with np.load(folder/f'fold{fold}_full_grid_held_out.npz',allow_pickle=False) as f:
            refined.append({k:f[k] for k in ['patient','z0','image_full','refined_full','refined_low']})
    by_condition={}
    draw_rows=[]
    for condition in CONDITIONS:
        pairs=[store.get(fold,'measurement',0,0,condition,p) for p in ids]
        stride=int(condition.split('_')[1]) if condition.startswith('views_') else 1
        per_draw=[]
        for draw,head in enumerate(heads):
            previous=old[draw]
            j=previous['view_strides'].tolist().index(stride)
            metrics={'identity':scores(pairs)}
            metrics['matched_offset']=scores([(x+previous['bias'][j],y) for x,y in pairs])
            metrics['adapter']=scores([(x+previous['bias'][j]+(x-previous['input_mean'][j])@previous['matrix'][j],y) for x,y in pairs])
            for variant in ['selected','nonlinear']:
                metrics[variant]=scores([(predict(head,x,stride,variant),y) for x,y in pairs])
            if condition in ['routine','supplied_low']:
                r=refined[draw]
                key='refined_full' if condition=='routine' else 'refined_low'
                comparison=[]
                for patient,(_,target) in zip(ids,pairs,strict=True):
                    take=r['patient']==patient
                    if not take.any():
                        raise ValueError('Missing refined baseline patient')
                    np.testing.assert_array_equal(r['z0'][take],store.ref[patient]['z0'])
                    np.testing.assert_array_equal(r['image_full'][take],target)
                    comparison.append((r[key][take],target))
                metrics['refined']=scores(comparison)
                metrics['selected_vs_refined']=metrics['selected']-metrics['refined']
            metrics['selected_vs_adapter']=metrics['selected']-metrics['adapter']
            metrics['nonlinear_vs_adapter']=metrics['nonlinear']-metrics['adapter']
            draw_rows.append(summary_row(manufacturer,region,len(ids),condition,metrics,draw))
            per_draw.append(metrics)
        by_condition[condition]={k:np.mean([m[k] for m in per_draw],axis=0) for k in per_draw[0]}
    return manufacturer,region,len(ids),by_condition,draw_rows


def main():
    frozen=ready()
    completion=OUT/'evaluation_complete.json'
    if completion.exists():
        previous=json.loads(completion.read_text())
        if previous['frozen_files']!=frozen['files']:
            raise ValueError('Completed study belongs to different frozen code')
        print('Evaluation already complete; refusing repeated scoring')
        return
    
    expected=[OUT/'heads'/f'{legacy.GROUPS[f]}_{legacy.REGIONS[l]}_draw{d}.pt' for f in [10,11] for l in ['C','L'] for d in [0,1]]
    if not all(p.is_file() for p in expected):
        raise ValueError('Incomplete training tasks')
    legacy.fs.set_version(12)
    design=legacy.fs.design()
    with threadpool_limits(limits=4):
        groups=[group(f,l,design[str(f)],frozen) for f in [10,11] for l in ['C','L']]
    rows=[summary_row(m,r,n,c,metrics) for m,r,n,conds,_ in groups for c,metrics in conds.items()]
    pooled={c:{k:np.mean([g[3][c][k] for g in groups],axis=0) for k in groups[0][3][c]} for c in CONDITIONS}
    overall=[summary_row('equal-weight mean','all',sum(g[2] for g in groups),c,m) for c,m in pooled.items()]
    for name,records in [('agreement',rows),('draw_agreement',[r for g in groups for r in g[4]]),('overall',overall)]:
        path=OUT/f'{name}.csv'
        pd.DataFrame(records).to_csv(path.with_suffix('.tmp'),index=False)
        path.with_suffix('.tmp').replace(path)
    sparse=pooled['views_8']['selected_vs_adapter']
    supplied=pooled['supplied_low']['selected_vs_refined']
    criteria={'sparse_mean_positive':bool(np.quantile(sparse[1:],.025)>0),'all_sparse_groups_noninferior':all(np.quantile(g[3]['views_8']['selected_vs_adapter'][1:],.025)>-.01 for g in groups),'supplied_noninferior_to_refined':bool(np.quantile(supplied[1:],.025)>-.005),'provenance_and_completeness':True}
    selection=[]
    for path in expected:
        h=torch.load(path,map_location='cpu',weights_only=True)
        for stride,mode in h['modes'].items():
            selection.append({'task':h['metadata']['task'],'stride':stride,**{k:mode['validation'][k] for k in ['selected','best_neural','published_baseline']}})
    pd.DataFrame(selection).to_csv(OUT/'selected_recipes.csv',index=False)
    report=['# Bounded nonlinear readout study','',f'Completed {datetime.now(timezone.utc).isoformat()}. Eight support-only tasks; evaluation on the previously studied117patient cohort. No release was changed.','', '## Prespecified decision','']
    report += [f'- {k}: {"pass" if v else "FAIL"}' for k,v in criteria.items()]
    report += ['',f'Eligible for separate review: **{all(criteria.values())}**. This does not authorize promotion or clinical use.','', '## Equal-group agreement','',pd.DataFrame(overall)[['condition','adapter','selected','nonlinear','selected_vs_adapter','selected_vs_adapter_low','selected_vs_adapter_high']].to_csv(index=False),'Full group/draw results, all conditions and the stronger full-view refined comparator are in the CSV files. Confidence intervals resample whole patients and condition on trained fits; two draws reuse evaluation patients. Failed gates retain existing models.','']
    (OUT/'report.md').write_text('\n'.join(report))
    record={'status':'complete','completed_utc':datetime.now(timezone.utc).isoformat(),'frozen_files':frozen['files'],'criteria':criteria,'eligible_for_separate_review':all(criteria.values()),'release_changed':False,'head_sha256':{str(p.relative_to(ROOT)):sha(p) for p in expected},'outputs':{name:sha(OUT/name) for name in ['agreement.csv','draw_agreement.csv','overall.csv','selected_recipes.csv','report.md']}}
    completion.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
    print((OUT/'report.md').read_text())


if __name__=='__main__':
    main()
