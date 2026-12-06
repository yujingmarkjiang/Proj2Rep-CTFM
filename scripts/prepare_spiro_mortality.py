'Build harmonized NHANES III and NHANES 2007-2012 mortality cohorts.'

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/public"
OUT = ROOT / "data/processed/spiro_mortality_v1"
MORT_URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/"
OLD_URL = "https://wwwn.cdc.gov/nchs/data/nhanes3/1a/"
SHA256 = {
    "nhanes_mortality/NHANES_III_MORT_2019_PUBLIC.dat": "224293447dbb8ec9412acf05441ab7d271124a17419dba6cf236ae36d5dd5b98",
    "nhanes_mortality/NHANES_2007_2008_MORT_2019_PUBLIC.dat": "75f89bd545a13ba726a7eb56de4d62f6dfc8f0f76d505dc18ced9752d5e2c77d",
    "nhanes_mortality/NHANES_2009_2010_MORT_2019_PUBLIC.dat": "eabf074331e20d3f3cbb8ddf21e3a43e517f5694187c12b755741f4472894786",
    "nhanes_mortality/NHANES_2011_2012_MORT_2019_PUBLIC.dat": "ff98b6c87172643426b1c6d20f76495592bebd618ea18f742d98a44b84456b30",
    "nhanes3_core/adult.dat": "32a93a474cbd3bd0dd2ddc82153c47cf0b9f81eda025e255dd251bb5620a3adf",
    "nhanes3_core/exam.dat": "b2eba81d3c4f921a4fafe6847818e27813eab4a3494bcc26f90a6fe3fcc71fec",
}

ADULT = {
    "SEQN": (1, 5), "DMARETHN": (12, 12), "HSSEX": (15, 15), "HSAGEIR": (18, 19),
    "SDPPSU6": (43, 43), "SDPSTRA6": (44, 45), "WTPFEX6": (61, 69),
    "HFA8R": (1256, 1257), "HAC1C": (1467, 1467), "HAC1D": (1468, 1468),
    "HAC1E": (1469, 1469), "HAC1F": (1470, 1470), "HAC1G": (1471, 1471),
    "HAC1N": (1478, 1478), "HAC1O": (1479, 1479), "HAD1": (1561, 1561),
    "HAF10": (1648, 1648), "HAL1": (1884, 1884), "HAL3": (1888, 1888),
    "HAL6": (1893, 1893), "HAR1": (2281, 2281), "HAR3": (2285, 2285),
}  # fmt: skip
EXAM = {
    "SEQN": (1, 5), "BMPWT": (1508, 1513), "BMPBMI": (1524, 1527),
    "BMPHT": (1528, 1532), "SPPPEAK": (4460, 4464), "SPPFEV1": (4469, 4472),
    "SPPFVC": (4483, 4487), "SPPMMEF": (4488, 4492),
}  # fmt: skip
COLUMNS = [
    "cohort", "seqn", "age_years", "female", "race", "height_cm", "bmi",
    "smoking", "fev1_ml", "fvc_ml", "pef_ml_s", "fef2575_ml_s",
    "asthma", "chronic_bronchitis", "emphysema", "heart_failure",
    "heart_attack", "stroke", "cancer", "diabetes",
    "psu", "stratum", "weight", "months", "died", "cause",
]  # fmt: skip
CAUSES = {1: "heart", 2: "cancer", 3: "chronic_lower_respiratory", 4: "accident",
          5: "cerebrovascular", 6: "alzheimer", 7: "diabetes",
          8: "influenza_pneumonia", 9: "kidney", 10: "other"}  # fmt: skip


def fetch(rel, url):
    path = RAW / rel
    if not path.exists():
        resp = requests.get(url, timeout=(20, 600))
        resp.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
    if rel in SHA256 and hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[rel]:
        raise ValueError(f"Checksum mismatch: {rel}")
    return path


def fixed(path, layout):
    spec = [(a - 1, b) for a, b in layout.values()]
    return pd.read_fwf(path, colspecs=spec, names=list(layout), dtype=str).apply(
        pd.to_numeric, errors="coerce"
    )


def mortality(name):
    path = fetch(f"nhanes_mortality/{name}_MORT_2019_PUBLIC.dat", f"{MORT_URL}{name}_MORT_2019_PUBLIC.dat")
    layout = {"seqn": (1, 14), "eligible": (15, 15), "died": (16, 16),
              "cause": (17, 19), "months": (46, 48)}  # fmt: skip
    m = fixed(path, layout)
    m = m[(m.eligible == 1) & m.died.isin([0, 1]) & m.months.notna()]
    return m.drop(columns="eligible").astype({"seqn": int, "died": int})


def yes(s, missing=(7, 8, 9)):
    """1/2 yes-no item to 1/0; refused, unknown and blank stay missing."""
    return s.map({1: 1.0, 2: 0.0}).where(~s.isin(missing))


def smoking(ever, now):
    out = pd.Series("unknown", index=ever.index)
    out[ever == 2] = "never"
    out[(ever == 1) & (now.isin([1, 2]))] = "current"  
    out[(ever == 1) & (now == 3)] = "former"
    return out


def historical():
    a = fixed(fetch("nhanes3_core/adult.dat", OLD_URL + "adult.dat"), ADULT)
    e = fixed(fetch("nhanes3_core/exam.dat", OLD_URL + "exam.dat"), EXAM)
    d = a.merge(e, on="SEQN").merge(mortality("NHANES_III"), left_on="SEQN", right_on="seqn")
    
    now = d.HAR3.map({1: 1, 2: 3})
    blank = lambda s, fill: s.where(s < fill)
    return pd.DataFrame({
        "cohort": "nhanes3", "seqn": d.SEQN.astype(int), "age_years": d.HSAGEIR,
        "female": (d.HSSEX == 2).astype(float),
        "race": d.DMARETHN.map({1: "white", 2: "black", 3: "mexican_american", 4: "other"}),
        "height_cm": blank(d.BMPHT, 8888), "bmi": blank(d.BMPBMI, 8888),
        "smoking": smoking(d.HAR1, now),
        "fev1_ml": blank(d.SPPFEV1, 8888), "fvc_ml": blank(d.SPPFVC, 88888),
        "pef_ml_s": blank(d.SPPPEAK, 88888), "fef2575_ml_s": blank(d.SPPMMEF, 88888),
        "asthma": yes(d.HAC1E), "chronic_bronchitis": yes(d.HAC1F),
        "emphysema": yes(d.HAC1G), "heart_failure": yes(d.HAC1C),
        "heart_attack": yes(d.HAF10), "stroke": yes(d.HAC1D),
        "cancer": pd.concat([yes(d.HAC1N), yes(d.HAC1O)], axis=1).max(axis=1),
        "diabetes": yes(d.HAD1),
        "psu": d.SDPPSU6, "stratum": d.SDPSTRA6, "weight": d.WTPFEX6,
        "months": d.months, "died": d.died, "cause": d.cause.map(CAUSES),
    })  # fmt: skip


def modern(cycle, s, year):
    def table(name, folder="nhanes_spiro/" + cycle):
        path = fetch(
            f"{folder}/{name}_{s}.xpt",
            f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}_{s}.xpt",
        )
        return pd.read_sas(path, format="xport").rename(columns=str.upper)

    d = table("DEMO")
    for name, folder in [("BMX", None), ("SMQ", None), ("SPX", None),
                         ("MCQ", "nhanes_airway"), ("DIQ", "nhanes_mortality")]:  # fmt: skip
        t = table(name, folder) if folder else table(name)
        d = d.merge(t, on="SEQN", how="left", suffixes=("", "_dup"))
    d = d.merge(mortality(f"NHANES_{cycle.replace('-', '_')}"), left_on="SEQN", right_on="seqn")
    return pd.DataFrame({
        "cohort": cycle, "seqn": d.SEQN.astype(int), "age_years": d.RIDAGEYR,
        "female": (d.RIAGENDR == 2).astype(float),
        "race": d.RIDRETH1.map({1: "mexican_american", 2: "other", 3: "white", 4: "black", 5: "other"}),
        "height_cm": d.BMXHT, "bmi": d.BMXBMI,
        "smoking": smoking(d.SMQ020, d.SMQ040),
        "fev1_ml": d.SPXNFEV1, "fvc_ml": d.SPXNFVC,
        "pef_ml_s": d.SPXNPEF, "fef2575_ml_s": d.SPXNF257,
        "asthma": yes(d.MCQ010), "chronic_bronchitis": yes(d.MCQ160K),
        "emphysema": yes(d.MCQ160G), "heart_failure": yes(d.MCQ160B),
        "heart_attack": yes(d.MCQ160E), "stroke": yes(d.MCQ160F),
        "cancer": yes(d.MCQ220), "diabetes": d.DIQ010.map({1: 1.0, 2: 0.0, 3: 0.0}),
        "psu": d.SDMVPSU, "stratum": d.SDMVSTRA, "weight": d.WTMEC2YR,
        "months": d.months, "died": d.died, "cause": d.cause.map(CAUSES),
    })  # fmt: skip


def build():
    frames = [historical()] + [
        modern(c, s, y)
        for c, s, y in [("2007-2008", "E", 2007), ("2009-2010", "F", 2009), ("2011-2012", "G", 2011)]
    ]
    flow = {}
    kept = []
    for f, bank in zip(frames, ["nhanes3", "E", "F", "G"], strict=True):
        name = f.cohort.iloc[0]
        with np.load(ROOT / f"data/processed/spiro_pretraining_v1/{bank}.npz") as z:
            curves = np.unique(z["ids"])
        step = {"linked_and_mortality_eligible": len(f)}
        f = f[f.age_years.between(20, 79)]
        step["age_20_to_79"] = len(f)
        f = f[f.seqn.isin(curves)]
        step["accepted_waveform"] = len(f)
        core = ["height_cm", "bmi", "fev1_ml", "fvc_ml", "pef_ml_s", "fef2575_ml_s", "race"]
        f = f.dropna(subset=core)
        f = f[(f.fev1_ml > 0) & (f.fvc_ml >= f.fev1_ml)]
        step["complete_conventional_indices"] = len(f)
        step["deaths"] = int(f.died.sum())
        step["median_followup_years"] = round(float(f.months.median() / 12), 2)
        flow[name] = step
        kept.append(f[COLUMNS])
    out = pd.concat(kept, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "cohort.csv", index=False)
    receipt = {
        "flow": flow,
        "cause_counts": out[out.died == 1].groupby(["cohort", "cause"]).size().unstack(0).fillna(0).astype(int).to_dict(),
        "sources_sha256": SHA256,
        "cohort_sha256": hashlib.sha256((OUT / "cohort.csv").read_bytes()).hexdigest(),
    }
    (OUT / "cohort.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt["flow"], indent=2))
    print(pd.DataFrame(receipt["cause_counts"]))


if __name__ == "__main__":
    build()
