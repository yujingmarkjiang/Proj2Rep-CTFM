"""Time-aware shrinkage of an observed FVC innovation; research use only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from lungct.dynamic_blend import BASE_METHODS, base_predictions
from lungct.regularized_fusion import RegularizedFusionPredictor
from lungct.sequential_monitor import TrajectoryMonitor


def gate_grid():
    """A fixed thirteen-candidate budget, including exact static fallback."""
    return [{"gain": 0.0, "reliability_weeks": 0.0, "decay_weeks": None}] + [
        {"gain": gain, "reliability_weeks": reliability, "decay_weeks": decay}
        for gain in [0.5, 1.0]
        for reliability in [0.0, 8.0, 26.0]
        for decay in [26.0, None]
    ]


def validate_gate(gate):
    if set(gate) != {"gain", "reliability_weeks", "decay_weeks"}:
        raise ValueError("Unexpected innovation-gate parameters")
    gain, reliability, decay = (
        gate[k] for k in ["gain", "reliability_weeks", "decay_weeks"]
    )
    if (
        not np.isfinite([gain, reliability]).all()
        or not 0 <= gain <= 1
        or reliability < 0
        or (decay is not None and (not np.isfinite(decay) or decay <= 0))
    ):
        raise ValueError("Invalid innovation-gate gain or time constants")


def innovation_forecast(record, slope, observations, weeks, assessment_week, gate):
    """Targets/free text are ignored; only explicitly available PFTs may update."""
    validate_gate(gate)
    
    validator = TrajectoryMonitor(
        {
            "baseline_sd_ml": 0,
            "slope_sd_ml_year": 0,
            "diffusion_sd_ml_year_1_5": 0,
            "measurement_sd_ml": 1,
        }
    )
    validator.predict(record, slope, observations, weeks, assessment_week)
    if len(observations) not in {1, 2}:
        raise ValueError("This refinement requires one or two follow-up observations")
    last = max(observations, key=lambda r: r["week"])
    elapsed = float(last["week"]) - float(record["baseline_week"])
    reliability = elapsed**2 / (elapsed**2 + gate["reliability_weeks"] ** 2)
    horizon = np.asarray(weeks, float) - float(last["week"])
    decay = (
        np.ones(len(horizon))
        if gate["decay_weeks"] is None
        else np.exp(-horizon / gate["decay_weeks"])
    )
    gain = gate["gain"] * reliability * decay
    static = (
        float(record["baseline_fvc_ml"])
        + 1000
        * float(slope)
        * (np.asarray(weeks, float) - float(record["baseline_week"]))
        / 52
    )
    prior_at_last = (
        float(record["baseline_fvc_ml"]) + 1000 * float(slope) * elapsed / 52
    )
    innovation = float(last["fvc_ml"]) - prior_at_last
    return static + gain * innovation, gain


def choose_gate(errors_by_candidate_patient, fold_ids, candidates):
    """One-SE simplicity rule on inner-fold means, never outer outcomes."""
    errors = np.asarray(errors_by_candidate_patient, float)
    folds = np.asarray(fold_ids)
    if errors.shape != (len(candidates), len(folds)) or not np.isfinite(errors).all():
        raise ValueError("Need a complete candidate-by-patient inner error panel")
    means = errors.mean(1)
    best = int(np.argmin(means))
    fold_means = np.asarray(
        [errors[best, folds == f].mean() for f in sorted(set(folds))]
    )
    se = (
        float(fold_means.std(ddof=1) / np.sqrt(len(fold_means)))
        if len(fold_means) > 1
        else 0.0
    )
    eligible = np.flatnonzero(means <= means[best] + se + 1e-12)

    
    def simplicity(i):
        c = candidates[i]
        return (
            c["gain"],
            -c["reliability_weeks"],
            c["decay_weeks"] or float("inf"),
            means[i],
            int(i),
        )

    selected = int(min(eligible, key=simplicity))
    return {
        "selected_index": selected,
        "selected_gate": candidates[selected],
        "minimum_index": best,
        "minimum_inner_patient_MAE_ml": float(means[best]),
        "selected_inner_patient_MAE_ml": float(means[selected]),
        "one_SE_threshold_ml": float(means[best] + se),
        "candidate_inner_patient_MAE_ml": means.tolist(),
        "rule": "one-SE heuristic on inner fold means; prefer smaller correction and stronger temporal shrinkage; not a confidence interval",
    }


class MonitorRefinementV2:
    def __init__(self, prior, monitor, convex_weights, gates):
        self.prior, self.monitor = prior, monitor
        self.convex_weights = {
            str(k): np.asarray(v, float) for k, v in convex_weights.items()
        }
        self.gates = {str(k): dict(v) for k, v in gates.items()}
        if set(self.gates) != {"1", "2"} or set(self.convex_weights) != {"1", "2"}:
            raise ValueError("Both one- and two-update states are required")
        for count in ["1", "2"]:
            validate_gate(self.gates[count])
            w = self.convex_weights[count]
            if (
                w.shape != (3,)
                or not np.isfinite(w).all()
                or (w < 0).any()
                or not np.isclose(w.sum(), 1)
            ):
                raise ValueError("Invalid convex comparator weights")

    def predict(self, record, bank_features, observations, weeks, assessment_week):
        count = str(len(observations))
        if count not in self.gates:
            raise ValueError("Only one or two explicit follow-up PFTs are supported")
        arrays = {
            k: np.asarray(v, float).reshape(1, -1) for k, v in bank_features.items()
        }
        slope = float(self.prior.slopes([record], arrays)["slope_1000ml_per_year"][0])
        components = base_predictions(
            record, slope, observations, weeks, assessment_week, self.monitor
        )
        prediction, gains = innovation_forecast(
            record, slope, observations, weeks, assessment_week, self.gates[count]
        )
        return {
            "week": np.asarray(weeks, float).tolist(),
            "mean_fvc_ml": prediction.tolist(),
            "effective_update_gain": gains.tolist(),
            "gate": self.gates[count],
            "observations_used": len(observations),
            "assessment_week": float(assessment_week),
            "component_predictions_ml": dict(
                zip(BASE_METHODS, components.T.tolist(), strict=True)
            ),
            "convex_comparator_ml": (components @ self.convex_weights[count]).tolist(),
            "uncertainty_status": "Point forecasts only; no clinically calibrated prediction intervals",
            "validation_status": "Training-patient nested development only; no new external validation",
        }

    def save(self, directory, provenance):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        self.prior.save(directory / "prior")
        self.monitor.save(directory / "monitor", provenance)
        (directory / "update_state.json").write_text(
            json.dumps(
                {
                    "gates": self.gates,
                    "convex_weights": {
                        k: v.tolist() for k, v in self.convex_weights.items()
                    },
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        identity = {
            str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob("*")
            if p.is_file()
        }
        (directory / "model_config.json").write_text(
            json.dumps(
                {
                    "model_type": "time_aware_innovation_monitor_refinement_v2",
                    "artifact_sha256": identity,
                    "provenance": provenance,
                    "pretrained_weights_updated": 0,
                    "clinical_use_validated": False,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        config = json.loads((directory / "model_config.json").read_text())
        if config.get("model_type") != "time_aware_innovation_monitor_refinement_v2":
            raise ValueError("Wrong refinement model type")
        actual = {
            str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in directory.rglob("*")
            if p.is_file() and p != directory / "model_config.json"
        }
        if actual != config["artifact_sha256"]:
            raise ValueError("Refinement checkpoint checksum mismatch")
        state = json.loads((directory / "update_state.json").read_text())
        return cls(
            RegularizedFusionPredictor.load(directory / "prior"),
            TrajectoryMonitor.load(directory / "monitor"),
            state["convex_weights"],
            state["gates"],
        )
