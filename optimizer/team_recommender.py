"""Stage 1 (Mechanics-Based) & Stage 2 (User-Personalized) Team Recommender."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional

from .data_loader import make_baseline_build
from .models import CharacterKit, TeamComp, UserCharacterState
from .simulator import simulate_team_dps


def rank_curated_teams_by_mechanics(
    carry_id: Optional[str],
    kits: Dict[str, CharacterKit],
    teams: List[TeamComp],
    artifact_sets: Dict[str, dict],
) -> List[Dict[str, object]]:
    """Stage 1: Rank curated teams purely on character mechanics (standardized KQM Lv90 C0 builds)."""
    filtered = [t for t in teams if (carry_id is None or t.carry_id == carry_id)]
    results: List[Dict[str, object]] = []

    for team in filtered:
        states: Dict[str, UserCharacterState] = {}
        for cid in team.members:
            set_key = team.recommended_artifact_sets.get(cid)
            states[cid] = make_baseline_build(kits[cid], set_key=set_key, level=90, constellation=0, talent_level=9)
        sim = simulate_team_dps(team, kits, states, artifact_sets)
        sim["recommended_sets"] = team.recommended_artifact_sets
        results.append(sim)

    results.sort(key=lambda r: float(r["total_dps"]), reverse=True)
    return results


def discover_teams_from_mechanics(
    carry_id: str,
    kits: Dict[str, CharacterKit],
    artifact_sets: Dict[str, dict],
    allowed_roster: Optional[List[str]] = None,
    top_k: int = 7,
) -> List[Dict[str, object]]:
    """Dynamically generate & rank 4-character teams for ANY carry from kit mechanics alone."""
    carry = kits[carry_id]
    pool_ids = allowed_roster if allowed_roster is not None else list(kits.keys())
    candidates = [
        kits[cid]
        for cid in pool_ids
        if cid in kits and cid != carry_id and kits[cid].role != "main_dps"
    ]

    # Prune obviously incompatible teammates using hard kit mechanics
    if "hydro_cryo_only" in carry.tags:
        candidates = [c for c in candidates if c.element in ("Hydro", "Cryo")]

    scored: List[Dict[str, object]] = []
    for trio in combinations(candidates, 3):
        members = [carry] + list(trio)
        # Skip teams with > 22s total field time or no reaction enabler for Lunar-Bloom
        if sum(m.field_time for m in members) > 22.0:
            continue
        if "lunar_bloom" in carry.tags and not any(m.element == "Hydro" for m in trio):
            continue

        m_ids = [m.id for m in members]
        team = TeamComp(
            id=f"dyn_{'_'.join(m_ids)}",
            name=f"{carry.name} Dynamic ({' + '.join(m.name for m in trio)})",
            carry_id=carry_id,
            members=m_ids,
            archetype=_infer_archetype(carry, list(trio)),
            rotation_length=20.0,
            notes="Auto-discovered from character mechanics.",
        )
        states = {m.id: make_baseline_build(m) for m in members}
        sim = simulate_team_dps(team, kits, states, artifact_sets)
        scored.append(sim)

    scored.sort(key=lambda r: float(r["total_dps"]), reverse=True)
    return scored[:top_k]


def rank_teams_personalized(
    carry_id: Optional[str],
    kits: Dict[str, CharacterKit],
    teams: List[TeamComp],
    artifact_sets: Dict[str, dict],
    user_roster: Dict[str, UserCharacterState],
) -> Dict[str, List[Dict[str, object]]]:
    """Stage 2: Personalized team ranking based on user's actual levels, constellations, weapons & artifacts.

    Returns two rankings:
      - 'best_right_now': using user's exact current investment (missing chars penalized / flagged)
      - 'highest_ceiling': projected at Lv90 Talent 9/9/9 for teams where user owns all 4 members
    """
    filtered = [t for t in teams if (carry_id is None or t.carry_id == carry_id)]
    now_list: List[Dict[str, object]] = []
    ceiling_list: List[Dict[str, object]] = []

    for team in filtered:
        missing = [cid for cid in team.members if cid not in user_roster]
        owned_count = len(team.members) - len(missing)

        # Current investment state
        now_states: Dict[str, UserCharacterState] = {}
        ceil_states: Dict[str, UserCharacterState] = {}
        for cid in team.members:
            rec_set = team.recommended_artifact_sets.get(cid)
            if cid in user_roster:
                st = user_roster[cid]
                # If user roster entry has no artifacts yet, fall back to baseline artifacts at their real level/constellation
                if not st.artifacts and st.total_atk is None:
                    base = make_baseline_build(kits[cid], set_key=rec_set, level=st.level, constellation=st.constellation)
                    base.talent_na, base.talent_skill, base.talent_burst = st.talent_na, st.talent_skill, st.talent_burst
                    now_states[cid] = base
                else:
                    now_states[cid] = st
                ceil_states[cid] = make_baseline_build(
                    kits[cid], set_key=rec_set, level=90, constellation=st.constellation, talent_level=9
                )
            else:
                # Unowned character: simulated at Lv1 baseline so it ranks below fully owned teams
                now_states[cid] = make_baseline_build(kits[cid], set_key=rec_set, level=1, constellation=0, talent_level=1)
                ceil_states[cid] = make_baseline_build(kits[cid], set_key=rec_set, level=90, constellation=0, talent_level=9)

        now_sim = simulate_team_dps(team, kits, now_states, artifact_sets)
        now_sim["owned_count"] = owned_count
        now_sim["missing_members"] = missing
        now_sim["fully_owned"] = len(missing) == 0
        if missing:
            now_sim["total_dps"] = round(float(now_sim["total_dps"]) * (0.45 + 0.12 * owned_count), 1)
        now_list.append(now_sim)

        ceil_sim = simulate_team_dps(team, kits, ceil_states, artifact_sets)
        ceil_sim["owned_count"] = owned_count
        ceil_sim["missing_members"] = missing
        ceil_sim["fully_owned"] = len(missing) == 0
        ceiling_list.append(ceil_sim)

    now_list.sort(key=lambda r: (bool(r["fully_owned"]), float(r["total_dps"])), reverse=True)
    ceiling_list.sort(key=lambda r: (bool(r["fully_owned"]), float(r["total_dps"])), reverse=True)

    return {"best_right_now": now_list, "highest_ceiling": ceiling_list}


def _infer_archetype(carry: CharacterKit, trio: List[CharacterKit]) -> str:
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
    return f"Mono-{carry.element}"
