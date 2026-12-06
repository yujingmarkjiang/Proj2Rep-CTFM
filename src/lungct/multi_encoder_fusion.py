'Frozen Qwen clinical decisions plus matched, lightweight CT encoder adapters.'

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

BANK_ORDER = ("nv_reason", "glint", "dale_ct_2s", "radfinder")
KNOTS = (0.25, 0.5, 0.75, 1.0)
ARMS = {
    "clinical_qwen": (),
    "nv_reason": ("nv_reason",),
    "glint": ("glint",),
    "nv_glint": ("nv_reason", "glint"),
    "all_four": BANK_ORDER,
}
CLINICAL_FEATURES = (
    "baseline_fvc_litres",
    "baseline_percent_div100",
    "baseline_age_div100",
    "baseline_week_div52",
    "landmark_week_div52",
    "female",
    "ex_smoker",
    "currently_smokes",
    "never_smoked",
)


def clinical_features(records):
    """Strict baseline allowlist, independent of paths, prompts and targets."""
    rows = []
    for record in records:
        if record.get("task", "fibrosis") != "fibrosis":
            raise ValueError("The trained fusion head covers fibrosis only")
        sex = record["baseline_sex"]
        smoking = record["baseline_smoking_status"]
        if sex not in {"Male", "Female"} or smoking not in {
            "Ex-smoker",
            "Currently smokes",
            "Never smoked",
        }:
            raise ValueError("Unsupported baseline sex or smoking category")
        row = np.asarray(
            [
                float(record["baseline_fvc_ml"]) / 1000,
                float(record["baseline_percent"]) / 100,
                float(record["baseline_age"]) / 100,
                float(record["baseline_week"]) / 52,
                float(record["landmark_week"]) / 52,
                float(sex == "Female"),
                float(smoking == "Ex-smoker"),
                float(smoking == "Currently smokes"),
                float(smoking == "Never smoked"),
            ],
            dtype=np.float64,
        )
        if not np.isfinite(row).all() or (row[:3] <= 0).any():
            raise ValueError("Finite positive baseline FVC, Percent and age required")
        if row[4] < 0 or row[3] > row[4]:
            raise ValueError("Baseline must not follow the assessment landmark")
        rows.append(row)
    return np.asarray(rows, dtype=np.float64).reshape(-1, 9)


def nodal_basis(elapsed_years, knots=KNOTS):
    """Piecewise linear nodal deviations, zero at baseline and flat after a year."""
    times = np.asarray(elapsed_years, dtype=np.float64)
    if not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Elapsed years must be finite and nonnegative")
    knots = np.asarray(knots, dtype=np.float64)
    if (
        knots.ndim != 1
        or len(knots) < 1
        or not np.isfinite(knots).all()
        or (knots <= 0).any()
        or (np.diff(knots) <= 0).any()
    ):
        raise ValueError("Positive, increasing knots required")
    columns = []
    for index, center in enumerate(knots):
        previous = 0 if index == 0 else knots[index - 1]
        rising = np.clip((times - previous) / (center - previous), 0, 1)
        if index == len(knots) - 1:
            value = rising
        else:
            falling = np.clip(
                (knots[index + 1] - times) / (knots[index + 1] - center), 0, 1
            )
            value = np.where(times <= center, rising, falling)
        columns.append(value)
    return np.stack(columns, axis=-1)


def _standardize(values):
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    return mean, scale


def fit_projection(values, components=8):
    """Fit a deterministic PCA and score scaling using these training rows only."""
    from sklearn.decomposition import PCA

    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Projection fitting requires finite training rows")
    if components < 1 or min(values.shape) <= components:
        raise ValueError("Not enough training rows/features for requested PCA")
    mean, scale = _standardize(values)
    standardized = (values - mean) / scale
    pca = PCA(n_components=components, svd_solver="randomized", random_state=1729)
    pca.fit(standardized)
    scores = pca.transform(standardized)
    score_mean, score_scale = _standardize(scores)
    return {
        "mean": mean,
        "scale": scale,
        "pca_mean": pca.mean_,
        "components": pca.components_,
        "score_mean": score_mean,
        "score_scale": score_scale,
        "input_variance": values.var(axis=0),
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "training_rows": np.asarray(len(values), dtype=np.int64),
    }


def project(values, state):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(state["mean"]):
        raise ValueError("Frozen feature dimension disagrees with saved projection")
    if not np.isfinite(values).all():
        raise ValueError("Available frozen features must be finite")
    scaled = (values - state["mean"]) / state["scale"] - state["pca_mean"]
    scores = scaled @ state["components"].T
    return (scores - state["score_mean"]) / state["score_scale"]


class FrozenFeatureTransforms:
    def __init__(self, clinical_mean, clinical_scale, projections, components=8):
        self.clinical_mean = np.asarray(clinical_mean, dtype=np.float64)
        self.clinical_scale = np.asarray(clinical_scale, dtype=np.float64)
        self.projections = projections
        self.components = int(components)
        self.input_dimension = 9 + components + len(BANK_ORDER) * (components + 1)

    @classmethod
    def fit(cls, records, qwen_features, bank_features, components=8):
        mean, scale = _standardize(clinical_features(records))
        n = len(records)
        qwen_features = np.asarray(qwen_features)
        if len(qwen_features) != n:
            raise ValueError(
                "One frozen clinical Qwen representation per patient required"
            )
        projections = {"qwen": fit_projection(qwen_features, components)}
        for bank in BANK_ORDER:
            values = np.asarray(bank_features[bank], dtype=np.float64)
            if len(values) != n:
                raise ValueError("Training banks must match clinical row count")
            available = np.isfinite(values).all(axis=1)
            if (~available & ~np.isnan(values).all(axis=1)).any():
                raise ValueError("Missing images must use a whole-row NaN mask")
            projections[bank] = fit_projection(values[available], components)
        return cls(mean, scale, projections, components)

    def transform(self, records, qwen_features, bank_features, active_banks):
        if not set(active_banks).issubset(BANK_ORDER):
            raise ValueError("Unknown encoder requested")
        clinical = clinical_features(records)
        n = len(records)
        qwen = np.asarray(qwen_features, dtype=np.float64)
        if qwen.shape[0] != n:
            raise ValueError("Qwen row count mismatch")
        slots = [(clinical - self.clinical_mean) / self.clinical_scale]
        slots.append(project(qwen, self.projections["qwen"]))
        masks = []
        for bank in BANK_ORDER:
            embedding = np.zeros((n, self.components), dtype=np.float64)
            available = np.zeros(n, dtype=bool)
            values = bank_features.get(bank)
            if bank in active_banks and values is not None:
                values = np.asarray(values, dtype=np.float64)
                expected = (n, len(self.projections[bank]["mean"]))
                if values.shape != expected:
                    raise ValueError(f"Wrong {bank} feature shape; expected {expected}")
                available = np.isfinite(values).all(axis=1)
                if (~available & ~np.isnan(values).all(axis=1)).any():
                    raise ValueError("Only whole-row NaN may mark unavailable images")
                if available.any():
                    embedding[available] = project(
                        values[available], self.projections[bank]
                    )
            slots.append(embedding)
            masks.append(available.astype(np.float64))
        availability = np.column_stack(masks)
        slots.append(availability)
        design = np.column_stack(slots).astype(np.float32)
        if design.shape != (n, self.input_dimension) or not np.isfinite(design).all():
            raise ValueError("Invalid transformed fusion inputs")
        return design, availability.astype(bool)

    def save(self, path):
        arrays = {
            "clinical_mean": self.clinical_mean,
            "clinical_scale": self.clinical_scale,
        }
        arrays["components"] = np.asarray(self.components, np.int64)
        for name, state in self.projections.items():
            for key, value in state.items():
                arrays[f"{name}__{key}"] = value
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as bundle:
            projections = {}
            for name in ("qwen",) + BANK_ORDER:
                projections[name] = {
                    key.split("__", 1)[1]: np.asarray(bundle[key])
                    for key in bundle.files
                    if key.startswith(name + "__")
                }
            return cls(
                bundle["clinical_mean"],
                bundle["clinical_scale"],
                projections,
                int(bundle["components"]),
            )


class MultiEncoderFusionHead(nn.Module):
    def __init__(self, input_dimension=53, hidden=64, max_correction_liters=2.0):
        super().__init__()
        if (
            input_dimension < 1
            or hidden < 1
            or not np.isfinite(max_correction_liters)
            or max_correction_liters <= 0
        ):
            raise ValueError(
                "Positive head dimensions and finite correction bound required"
            )
        self.max_correction_liters = float(max_correction_liters)
        self.layers = nn.Sequential(
            nn.Linear(input_dimension, hidden), nn.Tanh(), nn.Linear(hidden, 4)
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features):
        if (
            features.ndim != 2
            or features.shape[1] != self.layers[0].in_features
            or not torch.isfinite(features).all()
        ):
            raise ValueError("Finite fusion inputs with the saved dimension required")
        return self.max_correction_liters * torch.tanh(self.layers(features))


class MultiEncoderFusionPredictor:
    'Loaded head and transforms; callers supply the frozen missing-CT parent outputs.'

    def __init__(self, head, transforms, config, device="cpu"):
        self.device = torch.device(device)
        self.head = head.to(self.device).eval()
        self.transforms = transforms
        self.config = config

    @classmethod
    def load(cls, path, device="cpu"):
        path = Path(path)
        config = json.loads((path / "model_config.json").read_text())
        transforms = FrozenFeatureTransforms.load(path / "transforms.npz")
        head = MultiEncoderFusionHead(
            transforms.input_dimension,
            config["hidden"],
            config["max_correction_liters"],
        )
        head.load_state_dict(load_file(path / "fusion_head.safetensors"), strict=True)
        return cls(head, transforms, config, device)

    @torch.no_grad()
    def coefficients(self, records, bank_features, qwen_features):
        design, availability = self.transforms.transform(
            records, qwen_features, bank_features, self.config["active_banks"]
        )
        coefficients = (
            self.head(torch.as_tensor(design, device=self.device)).cpu().numpy()
        )
        return coefficients, availability

    def predict(
        self, records, bank_features, qwen_features, base_slopes, elapsed_years
    ):
        'Return [patients, requested-times] forecasts and explicit bank availability.'
        coefficients, available = self.coefficients(
            records, bank_features, qwen_features
        )
        n = len(records)
        times = np.asarray(elapsed_years, dtype=np.float64)
        if times.ndim == 1:
            times = np.broadcast_to(times[None], (n, len(times)))
        if times.ndim != 2 or times.shape[0] != n:
            raise ValueError("Expected shared time vector or patient-by-time array")
        slopes = np.asarray(base_slopes, dtype=np.float64)
        if slopes.shape != (n,) or not np.isfinite(slopes).all():
            raise ValueError(
                "One finite parent slope in liters/year per patient required"
            )
        baseline = clinical_features(records)[:, 0] * 1000
        forecast = baseline[:, None] + 1000 * (
            slopes[:, None] * times
            + (nodal_basis(times, self.config["knots"]) * coefficients[:, None]).sum(-1)
        )
        return {
            "fvc_ml": forecast,
            "nodal_deviations_liters": coefficients,
            "availability_mask": available,
            "clinical_only_fallback": ~available.any(axis=1),
            "bank_order": BANK_ORDER,
        }


def save_fusion_checkpoint(path, head, transforms, config):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            key: value.detach().cpu().contiguous()
            for key, value in head.state_dict().items()
        },
        path / "fusion_head.safetensors",
    )
    transforms.save(path / "transforms.npz")
    (path / "model_config.json").write_text(json.dumps(config, indent=2) + "\n")
