"""Pre-trained AI Team Synergy & Optimal Rotation-Time Neural Network (TeamSynergyNet).

Learns from 4-character component mechanics (cooldowns, durations, field times,
elemental aura/reactions, Nightsoul, Moonsign, Hydro/Cryo & Overload restrictions,
energy particle economy, sustain, and buff stacking) to:
  1. Predict Team Rotation DPS
  2. Predict AI-defined Optimal Rotation Time (seconds)
  3. Predict Team Synergy Score (0-100)
  4. Autonomously design & rank top teams for any character in the 30-char roster.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .data_loader import MODELS_DIR, make_baseline_build
from .ml_model import _r2_score, _silu, _silu_grad
from .models import CharacterKit, TeamComp
from .simulator import compute_team_context, simulate_team_dps

DEFAULT_TEAM_MODEL_PATH = MODELS_DIR / "team_synergy_net.npz"
ELEMENTS = ("Pyro", "Hydro", "Cryo", "Electro", "Dendro", "Anemo", "Geo")


def compute_optimal_rotation_time(members: List[CharacterKit]) -> float:
    """Physics-based optimal rotation length (s) from cooldowns, durations, and field times."""
    total_field = sum(m.field_time for m in members)
    carry = members[0]
    # Rotation cannot be shorter than the carry's primary burst/skill cycle or total field time
    core_cd = max(carry.burst_cd, carry.skill_cd if carry.skill_cd <= 21.0 else 18.0)
    support_cd = max((m.burst_cd for m in members[1:] if m.burst_cost > 0), default=15.0)
    # Tight rotations sit between 16s and 22s; excess field time extends the rotation
    ideal_cd = max(core_cd, min(20.0, support_cd))
    return round(float(np.clip(max(total_field, ideal_cd), 15.0, 26.0)), 1)


def extract_team_feature_vector(
    members: List[CharacterKit],
    artifact_sets: Dict[str, dict],
) -> np.ndarray:
    """Encode a 4-character team's 64-parameter component mechanics into a 44-D feature vector."""
    carry = members[0]
    elem_counts = Counter(m.element for m in members)
    states = {m.id: make_baseline_build(m) for m in members}
    ctx = compute_team_context(members, states, artifact_sets)

    total_field = sum(m.field_time for m in members)
    max_burst_cd = max(m.burst_cd for m in members)
    avg_burst_cost = sum(m.burst_cost for m in members) / 4.0
    total_rot_mv = sum(m.rot_mv for m in members)
    carry_shred = float(ctx["res_shred"].get(carry.element, 0.0))

    carry_react_match = 0.0
    if carry.element == "Pyro" and (ctx["has_cryo_aura"] or ctx["has_hydro_app"]):
        carry_react_match = 1.0 if ctx["has_cryo_aura"] else 0.8
    elif carry.element == "Hydro" and carry.primary_reaction == "vaporize" and ctx["has_pyro_app"]:
        carry_react_match = 1.0
    elif carry.primary_reaction in ("lunar_bloom", "lunar_charged") and ctx["has_hydro_app"] and int(ctx["moonsign_count"]) >= 2:
        carry_react_match = 1.0
    elif carry.primary_reaction == "freeze" and ctx["hydro_cryo_only"]:
        carry_react_match = 1.0
    elif carry.primary_reaction in ("aggravate", "spread") and ctx["has_dendro_app"] and ctx["has_electro_app"]:
        carry_react_match = 0.9

    hc_ok = 1.0 if (ctx["hydro_cryo_only"] or not any(m.team_restriction == "hydro_cryo_only" for m in members)) else 0.0
    ov_ok = 1.0 if (ctx["pyro_electro_only"] or not any(m.team_restriction == "pyro_electro_only" for m in members)) else 0.0

    feats = [
        # Carry scaling & role profile (6)
        1.0 if carry.scaling_stat == "atk" else 0.0,
        1.0 if carry.scaling_stat == "hp" else 0.0,
        1.0 if carry.scaling_stat == "em" else 0.0,
        carry.rot_mv / 60.0,
        carry.icd_reactable_ratio,
        carry.field_time / 12.0,
        # Element counts normalized (7)
        *[elem_counts.get(e, 0) / 4.0 for e in ELEMENTS],
        # Timing, cooldowns & energy economy (9)
        total_field / 20.0,
        max_burst_cd / 20.0,
        avg_burst_cost / 80.0,
        float(ctx["total_particles"]) / 24.0,
        float(ctx["fav_count"]) / 4.0,
        total_rot_mv / 140.0,
        sum(m.off_field_element_app for m in members[1:]) / 3.0,
        float(ctx["team_energy_refund"]) / 25.0,
        sum(m.buff_uptime for m in members[1:]) / 3.0,
        # Buff, additive base dmg, DEF/RES shred totals (10)
        float(ctx["team_atk_pct"]),
        float(ctx["team_flat_atk"]) / 1500.0,
        float(ctx["team_dmg_pct"]) / 1.5,
        float(ctx["team_em"]) / 500.0,
        float(ctx["team_crit_rate"]) / 0.4,
        float(ctx["team_crit_dmg"]) / 0.5,
        carry_shred,
        float(ctx["team_lunar_dmg_pct"]) / 0.4,
        float(ctx["team_additive_dmg"]) / 1000.0,
        float(ctx["team_def_shred"]),
        # Special mechanics, HP flux, poise & restrictions (12)
        float(ctx["nightsoul_count"]) / 4.0,
        float(ctx["moonsign_count"]) / 4.0,
        float(ctx["phec_distinct"]) / 4.0,
        1.0 if ctx["hydro_cryo_only"] else 0.0,
        1.0 if ctx["pyro_electro_only"] else 0.0,
        1.0 if ctx["has_sustain"] else 0.0,
        1.0 if ctx["has_shield"] else 0.0,
        float(ctx["total_hp_drain"]),
        float(ctx["total_heal_pct"]),
        float(ctx["team_ir"]),
        carry_react_match,
        hc_ok * ov_ok,
    ]
    return np.array(feats, dtype=np.float64)


class TeamSynergyNet:
    """Deep Pure-NumPy Neural Network (44 -> 128 -> 64 -> 32 -> 3) for AI Team Design.

    Outputs:
      - y[0]: log1p(team_dps / 1000.0)
      - y[1]: optimal_rotation_time / 20.0
      - y[2]: synergy_score (0..1 -> displayed as 0..100)
    """

    def __init__(self, in_dim: int = 44, out_dim: int = 3, seed: int = 101) -> None:
        rng = np.random.default_rng(seed)
        dims = [in_dim, 128, 64, 32, out_dim]
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / dims[0]), (dims[0], dims[1]))
        self.b1 = np.zeros(dims[1])
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / dims[1]), (dims[1], dims[2]))
        self.b2 = np.zeros(dims[2])
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / dims[2]), (dims[2], dims[3]))
        self.b3 = np.zeros(dims[3])
        self.W4 = rng.normal(0.0, np.sqrt(2.0 / dims[3]), (dims[3], dims[4]))
        self.b4 = np.zeros(dims[4])
        self.x_mean = np.zeros(in_dim)
        self.x_std = np.ones(in_dim)
        self.metrics: Dict[str, float] = {}

    def _forward(self, X: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        Xn = (X - self.x_mean) / self.x_std
        z1 = Xn @ self.W1 + self.b1
        a1 = _silu(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = _silu(z2)
        z3 = a2 @ self.W3 + self.b3
        a3 = _silu(z3)
        out = a3 @ self.W4 + self.b4
        return out, (Xn, z1, a1, z2, a2, z3, a3)

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        epochs: int = 160,
        batch_size: int = 128,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        seed: int = 101,
    ) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(X.shape[0])
        split = int(0.88 * X.shape[0])
        X_tr, Y_tr = X[idx[:split]], Y[idx[:split]]
        X_va, Y_va = X[idx[split:]], Y[idx[split:]]

        self.x_mean = X_tr.mean(axis=0)
        self.x_std = np.where(X_tr.std(axis=0) < 1e-6, 1.0, X_tr.std(axis=0))

        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3, self.W4, self.b4]
        is_w = [True, False, True, False, True, False, True, False]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        loss_scale = np.array([1.2, 1.8, 1.5], dtype=np.float64)

        for ep in range(epochs):
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * ep / max(1, epochs))))
            perm = rng.permutation(X_tr.shape[0])
            for start in range(0, X_tr.shape[0], batch_size):
                b = perm[start : start + batch_size]
                xb, yb = X_tr[b], Y_tr[b]
                pred, (Xn, z1, a1, z2, a2, z3, a3) = self._forward(xb)
                diff = (pred - yb) * loss_scale * (2.0 / xb.shape[0])

                gW4 = a3.T @ diff
                gb4 = diff.sum(axis=0)
                da3 = diff @ self.W4.T
                dz3 = da3 * _silu_grad(z3)
                gW3 = a2.T @ dz3
                gb3 = dz3.sum(axis=0)
                da2 = dz3 @ self.W3.T
                dz2 = da2 * _silu_grad(z2)
                gW2 = a1.T @ dz2
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ self.W2.T
                dz1 = da1 * _silu_grad(z1)
                gW1 = Xn.T @ dz1
                gb1 = dz1.sum(axis=0)

                grads = [gW1, gb1, gW2, gb2, gW3, gb3, gW4, gb4]
                step += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1.0 - beta1) * g
                    v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
                    m_hat = m[i] / (1.0 - beta1**step)
                    v_hat = v[i] / (1.0 - beta2**step)
                    if is_w[i]:
                        p *= 1.0 - cur_lr * weight_decay
                    p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

        va_pred, _ = self._forward(X_va)
        self.metrics = {
            "val_team_dps_r2": round(float(_r2_score(Y_va[:, 0], va_pred[:, 0])), 4),
            "val_rot_time_r2": round(float(_r2_score(Y_va[:, 1], va_pred[:, 1])), 4),
            "val_synergy_r2": round(float(_r2_score(Y_va[:, 2], va_pred[:, 2])), 4),
            "train_samples": int(X_tr.shape[0]),
            "val_samples": int(X_va.shape[0]),
            "epochs": int(epochs),
        }
        return self.metrics

    def predict(self, feat: np.ndarray) -> Tuple[float, float, float]:
        """Return (ai_team_dps, ai_rotation_time_sec, ai_synergy_score_0_100)."""
        out, _ = self._forward(feat.reshape(1, -1))
        row = out[0]
        dps = float(max(0.0, np.expm1(np.clip(row[0], 0.0, 10.0)) * 1000.0))
        rot_time = float(np.clip(row[1] * 20.0, 15.0, 26.0))
        syn = float(np.clip(row[2] * 100.0, 0.0, 100.0))
        return round(dps, 1), round(rot_time, 1), round(syn, 1)

    def save(self, path: Optional[Path] = None) -> Path:
        target = path or DEFAULT_TEAM_MODEL_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            W1=self.W1, b1=self.b1,
            W2=self.W2, b2=self.b2,
            W3=self.W3, b3=self.b3,
            W4=self.W4, b4=self.b4,
            x_mean=self.x_mean,
            x_std=self.x_std,
            metrics=np.array([
                self.metrics.get("val_team_dps_r2", 0.0),
                self.metrics.get("val_rot_time_r2", 0.0),
                self.metrics.get("val_synergy_r2", 0.0),
                self.metrics.get("train_samples", 0),
                self.metrics.get("val_samples", 0),
                self.metrics.get("epochs", 0),
            ]),
        )
        return target

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "TeamSynergyNet":
        target = path or DEFAULT_TEAM_MODEL_PATH
        data = np.load(target)
        model = cls(in_dim=data["W1"].shape[0], out_dim=data["W4"].shape[1])
        for name in ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4", "x_mean", "x_std"):
            setattr(model, name, data[name])
        if "metrics" in data:
            m = data["metrics"]
            model.metrics = {
                "val_team_dps_r2": round(float(m[0]), 4),
                "val_rot_time_r2": round(float(m[1]), 4),
                "val_synergy_r2": round(float(m[2]), 4),
                "train_samples": int(m[3]),
                "val_samples": int(m[4]),
                "epochs": int(m[5]) if len(m) > 5 else 0,
            }
        return model


def generate_team_training_data(
    kits: Dict[str, CharacterKit],
    artifact_sets: Dict[str, dict],
    n_samples: int = 5000,
    seed: int = 101,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample diverse 4-character teams across all 30 characters to train TeamSynergyNet."""
    rng = np.random.default_rng(seed)
    all_ids = list(kits.keys())
    carries = [cid for cid, k in kits.items() if k.role == "main_dps"]
    supports = [cid for cid, k in kits.items() if k.role != "main_dps"]

    X_rows: List[np.ndarray] = []
    Y_rows: List[np.ndarray] = []

    # Cache baseline states for fast simulation
    base_states = {cid: make_baseline_build(kit) for cid, kit in kits.items()}

    for i in range(n_samples):
        # 75% carry + 3 supports, 25% any 4 distinct characters
        if i % 4 != 0 and carries:
            carry_id = carries[i % len(carries)]
            trio = list(rng.choice(supports, size=3, replace=False))
            m_ids = [carry_id] + trio
        else:
            m_ids = list(rng.choice(all_ids, size=4, replace=False))

        members = [kits[cid] for cid in m_ids]
        rot_time = compute_optimal_rotation_time(members)
        team = TeamComp(
            id=f"tr_{i}",
            name="train",
            carry_id=m_ids[0],
            members=m_ids,
            archetype="Auto",
            rotation_length=rot_time,
        )
        states = {cid: base_states[cid] for cid in m_ids}
        sim = simulate_team_dps(team, kits, states, artifact_sets)
        dps = float(sim["total_dps"])

        # Synergy score (0..1): combines DPS efficiency, sustain, field-time fit, and reaction alignment
        feat = extract_team_feature_vector(members, artifact_sets)
        dps_norm = min(1.0, dps / 135000.0)
        fit_score = max(0.0, 1.0 - max(0.0, sum(m.field_time for m in members) - 20.5) * 0.12)
        sustain_bonus = 0.12 if sim["has_sustain"] else 0.0
        synergy = float(np.clip(0.72 * dps_norm + 0.16 * fit_score + sustain_bonus, 0.0, 1.0))

        X_rows.append(feat)
        Y_rows.append(np.array([np.log1p(dps / 1000.0), rot_time / 20.0, synergy], dtype=np.float64))

    return np.vstack(X_rows), np.vstack(Y_rows)


def train_and_save_team_model(
    kits: Dict[str, CharacterKit],
    artifact_sets: Dict[str, dict],
    n_samples: int = 5000,
    epochs: int = 160,
    path: Optional[Path] = None,
) -> Tuple[TeamSynergyNet, Dict[str, float]]:
    X, Y = generate_team_training_data(kits, artifact_sets, n_samples=n_samples)
    model = TeamSynergyNet(in_dim=X.shape[1])
    metrics = model.fit(X, Y, epochs=epochs)
    model.save(path)
    return model, metrics


def load_or_train_team_model(
    kits: Dict[str, CharacterKit],
    artifact_sets: Dict[str, dict],
    path: Optional[Path] = None,
) -> TeamSynergyNet:
    target = path or DEFAULT_TEAM_MODEL_PATH
    if target.exists():
        try:
            return TeamSynergyNet.load(target)
        except Exception:
            pass
    model, _ = train_and_save_team_model(kits, artifact_sets, path=target)
    return model


def ai_design_teams(
    carry_id: str,
    kits: Dict[str, CharacterKit],
    artifact_sets: Dict[str, dict],
    team_model: Optional[TeamSynergyNet] = None,
    allowed_roster: Optional[List[str]] = None,
    top_k: int = 7,
) -> List[Dict[str, object]]:
    """Use TeamSynergyNet + mechanics physics to autonomously design & time top teams for ANY carry."""
    model = team_model or load_or_train_team_model(kits, artifact_sets)
    carry = kits[carry_id]
    pool_ids = allowed_roster if allowed_roster is not None else list(kits.keys())
    candidates = [
        kits[cid]
        for cid in pool_ids
        if cid in kits and cid != carry_id and kits[cid].role != "main_dps"
    ]
    # Also allow high-utility dual-carry off-field appliers (e.g. Mavuika/Raiden) if in pool
    for flex_id in ("mavuika", "raiden"):
        if flex_id in kits and flex_id != carry_id and flex_id in pool_ids:
            candidates.append(kits[flex_id])

    if carry.team_restriction == "hydro_cryo_only":
        candidates = [c for c in candidates if c.element in ("Hydro", "Cryo")]

    # Strict mechanic-affinity pre-scorer so AI only searches genuine synergistic supports
    def _support_affinity(s: CharacterKit) -> float:
        # Exclude completely incompatible element/mechanic specialists
        if s.id == "lauma" and carry.primary_reaction != "lunar_bloom":
            return -100.0
        if s.id == "columbina" and carry.primary_reaction not in ("lunar_bloom", "lunar_charged"):
            return -20.0
        if s.id == "nilou" and carry.primary_reaction != "lunar_bloom":
            return -80.0
        if s.id == "xianyun" and "plunge_carry" not in carry.tags:
            return -50.0
        if s.id == "shenhe" and carry.element != "Cryo":
            return -80.0
        if s.id == "faruzan" and carry.element != "Anemo":
            return -80.0
        if s.id == "kujou_sara" and carry.element != "Electro":
            return -60.0
        if s.id == "ineffa" and carry.primary_reaction != "lunar_charged" and carry.element not in ("Hydro", "Electro"):
            return -50.0
        if s.team_restriction == "pyro_electro_only" and carry.element not in ("Pyro", "Electro"):
            return -80.0
        if s.id == "bennett" and (carry.scaling_stat in ("hp", "em") and carry.primary_reaction in ("lunar_bloom", "freeze")):
            return -40.0
        if s.id == "furina" and not carry.can_be_healed_externally:
            return -60.0
        if s.id == "furina" and carry.damage_pipeline == "direct_lunar":
            return -35.0
        if carry.id == "mualani" and s.element == "Hydro" and s.off_field_element_app >= 0.6:
            return -40.0

        score = s.rot_mv * 0.35 + (0.0 if carry.damage_pipeline == "direct_lunar" else s.team_dmg_pct * 40.0) + s.team_atk_pct * 28.0
        if carry.scaling_stat == "atk":
            score += s.team_flat_atk * 0.025
        if carry.scaling_stat == "em" or carry.primary_reaction in ("melt", "vaporize", "lunar_bloom", "lunar_charged", "aggravate", "spread"):
            score += s.team_em * 0.12
        score += s.team_crit_rate * 40.0 + s.team_crit_dmg * 30.0
        score += float(s.res_shred.get(carry.element, 0.0)) * 90.0
        if s.provides_sustain != "none":
            score += 10.0
        if "nightsoul" in carry.tags and "nightsoul" in s.tags:
            score += 35.0
        if "moonsign" in carry.tags and "moonsign" in s.tags:
            score += 55.0
        if carry.primary_reaction in ("lunar_bloom", "lunar_charged") and s.element == "Hydro" and s.off_field_element_app >= 0.6:
            score += 38.0
        if carry.element == "Pyro" and s.element in ("Cryo", "Hydro") and s.off_field_element_app >= 0.6:
            score += 30.0
        if carry.element == "Pyro" and s.element == "Dendro":
            score -= 35.0
        if carry.primary_reaction == "burning" and s.element in ("Pyro", "Dendro"):
            score += 35.0
        if "plunge_carry" in carry.tags and "plunge_buffer" in s.tags:
            score += 55.0
        if carry.element == "Anemo" and "anemo_buffer" in s.tags:
            score += 60.0
        if carry.element == "Cryo" and s.id in ("escoffier", "shenhe", "furina", "citlali", "mona", "yelan"):
            score += 30.0
        return score

    if len(candidates) > 15:
        candidates.sort(key=_support_affinity, reverse=True)
        candidates = candidates[:15]

    base_states = {cid: make_baseline_build(kit) for cid, kit in kits.items()}
    scored: List[Dict[str, object]] = []

    for trio in combinations(candidates, 3):
        members = [carry] + list(trio)
        if sum(m.field_time for m in members) > 23.0:
            continue
        if carry.primary_reaction in ("lunar_bloom", "lunar_charged") and not any(m.element == "Hydro" for m in trio):
            continue

        feat = extract_team_feature_vector(members, artifact_sets)
        ai_dps, ai_rot_time, ai_synergy = model.predict(feat)

        m_ids = [m.id for m in members]
        team = TeamComp(
            id=f"ai_{'_'.join(m_ids)}",
            name=f"{carry.name} AI Max ({' + '.join(m.name for m in trio)})",
            carry_id=carry_id,
            members=m_ids,
            archetype=_infer_ai_archetype(carry, list(trio)),
            rotation_length=ai_rot_time,
            notes=f"AI-detected max-DPS comp (AI rotation: {ai_rot_time}s, AI synergy: {ai_synergy}/100).",
        )
        sim = simulate_team_dps(team, kits, {cid: base_states[cid] for cid in m_ids}, artifact_sets)
        sim["ai_predicted_dps"] = ai_dps
        sim["ai_rotation_time"] = ai_rot_time
        sim["ai_synergy_score"] = ai_synergy
        sim["source"] = "ai_detected"
        scored.append(sim)

    scored.sort(key=lambda r: (float(r["total_dps"]) * 0.75 + float(r["ai_predicted_dps"]) * 0.25), reverse=True)
    return scored[:top_k]


def _infer_ai_archetype(carry: CharacterKit, trio: List[CharacterKit]) -> str:
    elems = {m.element for m in trio}
    if carry.primary_reaction == "lunar_bloom" and "Hydro" in elems:
        return "Lunar-Bloom"
    if carry.element == "Cryo" and elems.issubset({"Hydro", "Cryo"}):
        return "Freeze"
    if carry.element == "Pyro" and "Cryo" in elems:
        return "Melt"
    if carry.element == "Pyro" and "Hydro" in elems:
        return "Vaporize"
    if carry.element == "Pyro" and elems.issubset({"Pyro", "Electro"}):
        return "Overload"
    if carry.element == "Hydro":
        return "Hydro Hyper"
    return f"Mono-{carry.element}"
