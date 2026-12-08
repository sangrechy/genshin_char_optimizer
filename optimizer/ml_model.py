"""Pre-trained lightweight Pure-NumPy MLP for Genshin game mechanics & stat weights.

Learns directly from synthetic rotation simulations covering burst/skill durations,
cooldowns, energy costs, damage splits, ICD/reactions, and build stat distributions.
Zero heavy ML framework dependencies — runs in milliseconds on CPU with NumPy alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .data_loader import MODELS_DIR, make_baseline_build
from .models import Artifact, CharacterKit, UserCharacterState
from .simulator import (
    AVG_SUBSTAT_ROLLS,
    compute_substat_marginal_gains,
    compute_team_context,
    simulate_character_rotation_dps,
)

STAT_WEIGHT_KEYS = ["crit_rate", "crit_dmg", "atk_pct", "hp_pct", "def_pct", "em", "er"]
DEFAULT_MODEL_PATH = MODELS_DIR / "mechanics_mlp.npz"


def extract_feature_vector(
    kit: CharacterKit,
    stats: Dict[str, float],
    er_req: float,
    has_cryo_or_hydro: bool = True,
    moonsign_active: bool = False,
) -> np.ndarray:
    """Encode character mechanics (timings, cost, split, reaction) + build stats into a 24-D vector."""
    return np.array(
        [
            # Scaling stat one-hot (4)
            1.0 if kit.scaling_stat == "atk" else 0.0,
            1.0 if kit.scaling_stat == "hp" else 0.0,
            1.0 if kit.scaling_stat == "def" else 0.0,
            1.0 if kit.scaling_stat == "em" else 0.0,
            # Rotation & timing mechanics (6)
            kit.field_time / 12.0,
            kit.skill_duration / max(1.0, kit.skill_cd),
            kit.burst_duration / max(1.0, kit.burst_cd),
            kit.burst_cost / 80.0,
            er_req,
            kit.rot_mv / 60.0,
            # Damage split & reaction mechanics (7)
            kit.dmg_split.get("na", 0.0),
            kit.dmg_split.get("ca", 0.0),
            kit.dmg_split.get("skill", 0.0),
            kit.dmg_split.get("burst", 0.0),
            kit.icd_reactable_ratio,
            1.0 if (kit.primary_reaction in ("melt", "vaporize") and has_cryo_or_hydro) else 0.0,
            1.0 if (kit.primary_reaction == "lunar_bloom" and moonsign_active) else 0.0,
            # Build stats (7)
            min(1.2, stats.get("crit_rate", 0.5)),
            min(3.5, stats.get("crit_dmg", 1.2)) / 2.5,
            min(4500.0, stats.get("atk", 2000.0)) / 3000.0,
            min(60000.0, stats.get("hp", 18000.0)) / 40000.0,
            min(1500.0, stats.get("em", 100.0)) / 800.0,
            min(3.0, stats.get("er", 1.2)) / 2.0,
            min(3.0, stats.get("dmg_pct", 0.8)) / 2.0,
        ],
        dtype=np.float64,
    )


class MechanicsMLP:
    """Lightweight 2-hidden-layer MLP (24 -> 64 -> 32 -> 8) trained in pure NumPy.

    Outputs:
      - y[0]: log1p(rotation_dps / 1000.0)
      - y[1..7]: normalized substat importance weights for STAT_WEIGHT_KEYS
    """

    def __init__(self, in_dim: int = 24, h1: int = 64, h2: int = 32, out_dim: int = 8, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / in_dim), (in_dim, h1))
        self.b1 = np.zeros(h1)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / h1), (h1, h2))
        self.b2 = np.zeros(h2)
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / h2), (h2, out_dim))
        self.b3 = np.zeros(out_dim)
        self.x_mean = np.zeros(in_dim)
        self.x_std = np.ones(in_dim)
        self.metrics: Dict[str, float] = {}

    def _forward(self, X: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        Xn = (X - self.x_mean) / self.x_std
        z1 = Xn @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0.0, z2)
        out = a2 @ self.W3 + self.b3
        return out, (Xn, z1, a1, z2, a2)

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        epochs: int = 160,
        batch_size: int = 128,
        lr: float = 3e-3,
        l2: float = 1e-4,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Train MLP with Adam optimizer and return train/validation R^2 metrics."""
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        idx = rng.permutation(n)
        split = int(0.85 * n)
        tr_idx, va_idx = idx[:split], idx[split:]

        X_tr, Y_tr = X[tr_idx], Y[tr_idx]
        X_va, Y_va = X[va_idx], Y[va_idx]

        self.x_mean = X_tr.mean(axis=0)
        self.x_std = np.where(X_tr.std(axis=0) < 1e-6, 1.0, X_tr.std(axis=0))

        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        for _ in range(epochs):
            perm = rng.permutation(X_tr.shape[0])
            for start in range(0, X_tr.shape[0], batch_size):
                b = perm[start : start + batch_size]
                xb, yb = X_tr[b], Y_tr[b]
                pred, (Xn, z1, a1, z2, a2) = self._forward(xb)
                diff = (pred - yb) * (2.0 / xb.shape[0])

                gW3 = a2.T @ diff + l2 * self.W3
                gb3 = diff.sum(axis=0)

                da2 = diff @ self.W3.T
                dz2 = da2 * (z2 > 0.0)
                gW2 = a1.T @ dz2 + l2 * self.W2
                gb2 = dz2.sum(axis=0)

                da1 = dz2 @ self.W2.T
                dz1 = da1 * (z1 > 0.0)
                gW1 = Xn.T @ dz1 + l2 * self.W1
                gb1 = dz1.sum(axis=0)

                grads = [gW1, gb1, gW2, gb2, gW3, gb3]
                step += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1.0 - beta1) * g
                    v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
                    m_hat = m[i] / (1.0 - beta1**step)
                    v_hat = v[i] / (1.0 - beta2**step)
                    p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        va_pred, _ = self._forward(X_va)
        dps_r2 = _r2_score(Y_va[:, 0], va_pred[:, 0])
        weights_r2 = _r2_score(Y_va[:, 1:].ravel(), va_pred[:, 1:].ravel())
        self.metrics = {
            "val_dps_r2": round(float(dps_r2), 4),
            "val_weights_r2": round(float(weights_r2), 4),
            "train_samples": int(X_tr.shape[0]),
            "val_samples": int(X_va.shape[0]),
        }
        return self.metrics

    def predict(self, feat: np.ndarray) -> Tuple[float, Dict[str, float]]:
        """Predict rotation DPS and normalized substat importance weights."""
        x = feat.reshape(1, -1)
        out, _ = self._forward(x)
        row = out[0]
        pred_dps = float(max(0.0, np.expm1(np.clip(row[0], 0.0, 10.0)) * 1000.0))
        raw_w = np.clip(row[1:], 0.0, None)
        total = float(raw_w.sum())
        if total > 1e-6:
            raw_w = raw_w / total
        weights = {k: round(float(v), 3) for k, v in zip(STAT_WEIGHT_KEYS, raw_w)}
        return round(pred_dps, 1), weights

    def save(self, path: Optional[Path] = None) -> Path:
        target = path or DEFAULT_MODEL_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            W3=self.W3,
            b3=self.b3,
            x_mean=self.x_mean,
            x_std=self.x_std,
            metrics=np.array([
                self.metrics.get("val_dps_r2", 0.0),
                self.metrics.get("val_weights_r2", 0.0),
                self.metrics.get("train_samples", 0),
                self.metrics.get("val_samples", 0),
            ]),
        )
        return target

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "MechanicsMLP":
        target = path or DEFAULT_MODEL_PATH
        data = np.load(target)
        model = cls(
            in_dim=data["W1"].shape[0],
            h1=data["W1"].shape[1],
            h2=data["W2"].shape[1],
            out_dim=data["W3"].shape[1],
        )
        model.W1 = data["W1"]
        model.b1 = data["b1"]
        model.W2 = data["W2"]
        model.b2 = data["b2"]
        model.W3 = data["W3"]
        model.b3 = data["b3"]
        model.x_mean = data["x_mean"]
        model.x_std = data["x_std"]
        if "metrics" in data:
            m = data["metrics"]
            model.metrics = {
                "val_dps_r2": round(float(m[0]), 4),
                "val_weights_r2": round(float(m[1]), 4),
                "train_samples": int(m[2]),
                "val_samples": int(m[3]),
            }
        return model


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - (ss_res / max(ss_tot, 1e-12))


def generate_synthetic_training_data(
    kits: Dict[str, CharacterKit],
    artifact_sets: Dict[str, dict],
    n_samples: int = 2400,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic (kit mechanics + randomized build) training samples via the exact simulator."""
    rng = np.random.default_rng(seed)
    kit_list = list(kits.values())
    X_rows: List[np.ndarray] = []
    Y_rows: List[np.ndarray] = []

    for i in range(n_samples):
        kit = kit_list[i % len(kit_list)]
        base_state = make_baseline_build(kit)

        # Randomize substat budgets to teach the MLP diminishing returns, CR/CD ratios, and ER cliffs
        rand_subs = {
            "crit_rate": float(rng.uniform(0.05, 0.55)),
            "crit_dmg": float(rng.uniform(0.20, 1.40)),
            "atk_pct": float(rng.uniform(0.0, 0.90)),
            "hp_pct": float(rng.uniform(0.0, 0.90)),
            "def_pct": float(rng.uniform(0.0, 0.80)),
            "em": float(rng.uniform(0.0, 520.0)),
            "er": float(rng.uniform(0.0, 1.25)),
        }
        # Inject randomized stat profile as a single synthetic build artifact
        synth_art = Artifact(
            id=f"synth_{i}",
            set_key=kit.recommended_sets[0] if kit.recommended_sets else "gilded_dreams",
            slot="flower",
            main_stat=f"{kit.element.lower()}_dmg_pct",
            main_value=float(rng.uniform(0.20, 0.90)),
            substats=rand_subs,
        )
        state = UserCharacterState(
            char_id=kit.id,
            level=int(rng.choice([70, 80, 90])),
            constellation=int(rng.choice([0, 0, 1, 2])),
            talent_na=int(rng.choice([6, 8, 9, 10])),
            talent_skill=int(rng.choice([6, 8, 9, 10])),
            talent_burst=int(rng.choice([6, 8, 9, 10])),
            weapon_base_atk=float(rng.choice([454.0, 510.0, 565.0, 608.0, 674.0])),
            weapon_substat=base_state.weapon_substat,
            weapon_subvalue=base_state.weapon_subvalue,
            weapon_dmg_bonus=float(rng.uniform(0.0, 0.45)),
            artifacts=[synth_art],
        )

        # Synthetic representative team context for this character
        has_react = kit.primary_reaction in ("melt", "vaporize", "lunar_bloom")
        moonsign = "moonsign" in kit.tags
        team_ctx = {
            "team_atk_pct": float(rng.uniform(0.0, 0.45)),
            "team_hp_pct": 0.25 if kit.scaling_stat == "hp" else 0.0,
            "team_flat_atk": float(rng.choice([0.0, 700.0, 1050.0])) if kit.scaling_stat == "atk" else 0.0,
            "team_dmg_pct": float(rng.uniform(0.20, 0.90)),
            "team_em": float(rng.uniform(0.0, 260.0)) if has_react else 0.0,
            "team_crit_rate": float(rng.choice([0.0, 0.15])),
            "team_crit_dmg": 0.20 if moonsign else 0.0,
            "team_lunar_dmg_pct": 0.20 if moonsign else 0.0,
            "res_shred": {kit.element: float(rng.uniform(0.20, 0.55))},
            "elem_counts": {kit.element: int(rng.choice([1, 2]))},
            "nightsoul_count": 2 if "nightsoul" in kit.tags else 0,
            "moonsign_count": 2 if moonsign else 0,
            "hydro_cryo_only": "hydro_cryo_only" in kit.tags,
            "pyro_electro_only": "overload_only" in kit.tags,
            "has_hp_drain": "hp_drain" in kit.tags or kit.id == "skirk",
            "has_sustain": True,
            "has_shield": True,
            "has_cryo_aura": kit.primary_reaction == "melt",
            "has_hydro_app": kit.primary_reaction in ("vaporize", "lunar_bloom", "freeze"),
            "has_electro_app": kit.primary_reaction == "overload",
            "has_dendro_app": kit.primary_reaction == "lunar_bloom",
            "fav_count": int(rng.choice([0, 1, 2])),
            "total_particles": 18.0,
        }

        dps, stats, er_req, _, _ = simulate_character_rotation_dps(kit, state, artifact_sets, team_ctx, 20.0)
        gains = compute_substat_marginal_gains(kit, state, artifact_sets, team_ctx, 20.0)

        g_vec = np.array([max(0.0, gains[k]) for k in STAT_WEIGHT_KEYS], dtype=np.float64)
        g_sum = float(g_vec.sum())
        if g_sum > 1e-6:
            g_vec = g_vec / g_sum

        feat = extract_feature_vector(
            kit,
            stats,
            er_req,
            has_cryo_or_hydro=bool(team_ctx["has_cryo_aura"] or team_ctx["has_hydro_app"]),
            moonsign_active=moonsign,
        )
        target = np.concatenate([[np.log1p(max(0.0, dps) / 1000.0)], g_vec])
        X_rows.append(feat)
        Y_rows.append(target)

    return np.vstack(X_rows), np.vstack(Y_rows)


def train_and_save_model(
    kits: Dict[str, CharacterKit],
    artifact_sets: Dict[str, dict],
    n_samples: int = 2400,
    epochs: int = 160,
    path: Optional[Path] = None,
) -> Tuple[MechanicsMLP, Dict[str, float]]:
    """Generate synthetic mechanics data, train the MLP, and persist to disk."""
    X, Y = generate_synthetic_training_data(kits, artifact_sets, n_samples=n_samples)
    model = MechanicsMLP(in_dim=X.shape[1])
    metrics = model.fit(X, Y, epochs=epochs)
    model.save(path)
    return model, metrics


def load_or_train_model(
    kits: Dict[str, CharacterKit],
    artifact_sets: Dict[str, dict],
    path: Optional[Path] = None,
) -> MechanicsMLP:
    """Load pre-trained MLP if present, otherwise train and save it automatically."""
    target = path or DEFAULT_MODEL_PATH
    if target.exists():
        return MechanicsMLP.load(target)
    model, _ = train_and_save_model(kits, artifact_sets, path=target)
    return model
