"""Harmonize adult training labels and baseline respiratory measurements."""

import json

import pandas as pd
import requests

from copd_curve_model import digest, design
from evaluate_copd_baselines import load_records
from prepare_copd_curves import BANK
from prepare_nhanes_copd import (
    CYCLES,
    TABLE_COLUMNS,
    join_tables,
    smoking_status,
    validate_xpt,
)
from prepare_spiro_pretraining import DATA, ROOT

AIR = ROOT / "data/raw/public/nhanes_airway"
RECORDS = ROOT / "data/processed/nhanes_copd"
AIR_FEATURES = [
    "feno_ppb",
    "chronic_cough",
    "chronic_phlegm",
    "wheeze_past_year",
    "asthma_ever",
]
AIR_HASH = ROOT / "metadata/spiro_airway_sources.json"


def airway(cycle):
    suffix = cycle["suffix"]
    sources = json.loads(AIR_HASH.read_text())
    tables = []
    for table, cols in {
        "ENX": ["ENXMEAN"],
        "RDQ": ["RDQ031", "RDQ050", "RDQ070"],
        "MCQ": ["MCQ010"],
    }.items():
        name = f"{table}_{suffix}.xpt"
        p = AIR / name
        if not p.exists():
            AIR.mkdir(parents=True, exist_ok=True)
            r = requests.get(sources[name]["url"], timeout=(20, 90))
            r.raise_for_status()
            tmp = p.with_suffix(".part")
            tmp.write_bytes(r.content)
            if digest(tmp) != sources[name]["sha256"]:
                raise ValueError("Downloaded airway table failed checksum")
            tmp.replace(p)
        if digest(p) != sources[name]["sha256"]:
            raise ValueError("Airway table checksum mismatch")
        f = pd.read_sas(p, format="xport").set_index("SEQN", verify_integrity=True)[
            cols
        ]
        if table != "ENX":
            f = f.apply(lambda x: x.map({1.0: 1.0, 2.0: 0.0}))
        tables.append(f)
    a = pd.concat(tables, axis=1)
    a.columns = AIR_FEATURES
    a.index = [f"NHANES_{cycle['cycle'].replace('-', '_')}_{int(k)}" for k in a.index]
    return a


def extra_adults():
    """Adults 18–39 in the first cycle with the same test, QC and volume rules."""
    folder = ROOT / "data/raw/public/nhanes_spiro/2007-2008"
    df = join_tables({t: validate_xpt(folder / f"{t}_E.xpt", t) for t in TABLE_COLUMNS})
    keep = df.RIDAGEYR.between(18, 39) & df.RIAGENDR.isin([1, 2]) & (df.SPDBRONC == 1)
    for prefix in ("N", "B"):
        fvc = df[f"SPX{prefix}FVC"]
        fev = df[f"SPX{prefix}FEV1"]
        keep &= (
            (df[f"SPX{prefix}STAT"] == 1)
            & df[f"SPX{prefix}QFVC"].isin(["A", "B"])
            & df[f"SPX{prefix}QFV1"].isin(["A", "B"])
            & (fev > 0)
            & (fev <= fvc)
        )
    rows = []
    for r in df.loc[keep].itertuples():
        rows.append(
            {
                "patient_id": f"NHANES_2007_2008_{int(r.SEQN)}",
                "target": {"post_fev1_fvc": r.SPXBFEV1 / r.SPXBFVC},
                "features": {
                    "age_years": r.RIDAGEYR,
                    "female": int(r.RIAGENDR == 2),
                    "smoking_status": smoking_status(r.SMQ020, r.SMQ040),
                    "height_cm": r.BMXHT,
                    "bmi": r.BMXBMI,
                    "pre_fev1_ml": r.SPXNFEV1,
                    "pre_fvc_ml": r.SPXNFVC,
                    "pre_fev1_fvc": r.SPXNFEV1 / r.SPXNFVC,
                    "pre_pef_ml_s": r.SPXNPEF,
                    "pre_fef257_ml_s": r.SPXNF257,
                },
            }
        )
    return rows


def prepare():
    for cycle in CYCLES:
        split = cycle["split"]
        rows = load_records(RECORDS / f"{split}.jsonl", split)
        if split == "train":
            rows += extra_adults()
        curves = pd.read_csv(
            BANK / f"{split}.csv", index_col="patient_id", float_precision="round_trip"
        )
        x = design(rows, curves).join(airway(cycle))
        x["post_ratio"] = [r["target"]["post_fev1_fvc"] for r in rows]
        x.to_csv(DATA / f"clinical_{split}.csv", index_label="patient_id")
        print(
            split,
            len(x),
            "younger adults:",
            int((x.age_years < 40).sum()),
            "FENO coverage:",
            x.feno_ppb.count(),
            flush=True,
        )


if __name__ == "__main__":
    prepare()
