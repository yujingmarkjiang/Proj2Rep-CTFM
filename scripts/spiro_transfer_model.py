"""Fit and apply obstruction heads on frozen spirometry and clinical features."""
import json

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from copd_curve_model import COLUMNS, digest, weights_path
from embed_spiro import EMBED, SHAPE
from prepare_spiro_pretraining import DATA
from prepare_spiro_transfer import AIR_FEATURES
from train_spiro_encoder import CHECKPOINT

BASE_COLUMNS=COLUMNS+AIR_FEATURES+SHAPE
FULL=BASE_COLUMNS+EMBED
KINDS=["regressor","classifier","ridge"]
HEAD_WEIGHTS=np.array([.50,.25,.25])


def embedded_table(cycle,random=False):
    path=DATA/f"{cycle}_{'random' if random else 'learned'}.csv"
    receipt=json.loads(path.with_suffix(".json").read_text())
    if receipt["random_control"]!=random or digest(path)!=receipt["features_sha256"] or digest(CHECKPOINT/"encoder.pt")!=receipt["encoder_sha256"]:
        raise ValueError("Embedding provenance mismatch")
    return pd.read_csv(path,index_col="seqn",float_precision="round_trip")


def frame(split):
    df=pd.read_csv(DATA/f"clinical_{split}.csv",index_col="patient_id",float_precision="round_trip")
    cycle={"train":"E","validation":"F","test":"G"}[split]
    e=embedded_table(cycle)
    seqn=[int(k.rsplit("_",1)[1]) for k in df.index]
    e=e.reindex(seqn)
    e.index=df.index
    return df.join(e)


def matrix(train,query,with_embedding):
    x=train[BASE_COLUMNS].to_numpy();q=query[BASE_COLUMNS].to_numpy()
    if with_embedding:
        
        
        transform=make_pipeline(SimpleImputer(strategy="median"),PCA(n_components=12,svd_solver="full"))
        z=transform.fit_transform(train[EMBED]);test=transform.transform(query[EMBED])
        x=np.column_stack([x,z]);q=np.column_stack([q,test])
    return x,q


def head(train,query,kind,with_embedding,device,threads):
    x,q=matrix(train,query,with_embedding)
    post=train.post_ratio.to_numpy()
    delta=post-train.pre_fev1_fvc.to_numpy()
    cutoff=.70-query.pre_fev1_fvc.to_numpy()
    if kind=="ridge":
        prep=make_pipeline(SimpleImputer(strategy="median"),StandardScaler())
        model=BayesianRidge().fit(prep.fit_transform(x),delta)
        center,sd=model.predict(prep.transform(q),return_std=True)
        return t.cdf((cutoff-center)/np.maximum(sd,1e-6)/np.sqrt(.6),df=5)
    from tabicl import TabICLClassifier, TabICLRegressor
    cls=TabICLClassifier if kind=="classifier" else TabICLRegressor
    model=cls(model_path=weights_path(kind),allow_auto_download=False,n_estimators=16,batch_size=8,
              device=device,n_jobs=threads,random_state=4197,use_amp=False,use_fa3=False)
    if kind=="classifier":
        return model.fit(x,post<.7).predict_proba(q)[:,1]
    levels=np.arange(1,200)/200.
    quant=model.fit(x,delta).predict(q,output_type="quantiles",alphas=levels.tolist())
    return np.asarray([np.interp(c,np.sort(r),levels) for c,r in zip(cutoff,quant,strict=True)])


def load_context():
    spec=json.loads((CHECKPOINT/"obstruction.json").read_text())
    ctx=CHECKPOINT/"obstruction_context.csv"
    if digest(ctx)!=spec["context_sha256"] or digest(CHECKPOINT/"encoder.pt")!=spec["encoder_sha256"]:
        raise ValueError("Obstruction checkpoint checksum mismatch")
    return pd.read_csv(ctx,index_col="patient_id",float_precision="round_trip"),spec
