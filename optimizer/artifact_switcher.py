"""Stage 3: Personalized Multi-Character Artifact Switching Optimizer."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Optional, Tuple

from .models import Artifact, CharacterKit, TeamComp, UserCharacterState
from .simulator import simulate_team_dps

SLOTS = ("flower", "plume", "sands", "goblet", "circlet")


def optimize_team_artifact_swaps(
    team: TeamComp,
    kits: Dict[str, CharacterKit],
    states: Dict[str, UserCharacterState],
    artifact_pool: List[Artifact],
    artifact_sets: Dict[str, dict],
    max_rounds: int = 3,
) -> Dict[str, object]:
    """Optimize artifact assignment across a 4-character team from showcase + bag artifacts.

    Uses iterative coordinate ascent with single-piece equip and cross-character swaps,
    guaranteeing no artifact is assigned to more than one teammate simultaneously.
    """
    member_ids = [cid for cid in team.members if cid in kits and cid in states]
    working_states: Dict[str, UserCharacterState] = {
        cid: deepcopy(states[cid]) for cid in member_ids
    }

    # Build deduplicated pool by artifact ID (including currently equipped artifacts)
    pool_by_id: Dict[str, Artifact] = {}
    for a in artifact_pool:
        pool_by_id[a.id] = a
    for cid in member_ids:
        for a in working_states[cid].artifacts:
            pool_by_id[a.id] = a

    # Track initial owner for clean diff reporting
    initial_owner: Dict[str, Optional[str]] = {aid: a.owner for aid, a in pool_by_id.items()}
    for cid in member_ids:
        for a in working_states[cid].artifacts:
            initial_owner[a.id] = cid

    # Current assignment: (cid, slot) -> artifact_id
    assigned: Dict[Tuple[str, str], str] = {}
    used_by: Dict[str, str] = {}  # artifact_id -> cid
    for cid in member_ids:
        for a in working_states[cid].artifacts:
            if a.slot in SLOTS and (cid, a.slot) not in assigned:
                assigned[(cid, a.slot)] = a.id
                used_by[a.id] = cid

    def sync_states() -> None:
        for cid in member_ids:
            working_states[cid].artifacts = [
                pool_by_id[assigned[(cid, s)]]
                for s in SLOTS
                if (cid, s) in assigned
            ]
            # Clear static Enka snapshot so simulator recalculates from new artifacts
            working_states[cid].total_atk = None

    sync_states()
    before_sim = simulate_team_dps(team, kits, working_states, artifact_sets)
    best_dps = float(before_sim["total_dps"])

    pool_by_slot: Dict[str, List[Artifact]] = {s: [] for s in SLOTS}
    for a in pool_by_id.values():
        if a.slot in pool_by_slot:
            pool_by_slot[a.slot].append(a)

    # Coordinate ascent over (member, slot): test equipping unequipped pieces OR swapping with another teammate
    for _ in range(max_rounds):
        improved = False
        for cid in member_ids:
            for slot in SLOTS:
                cur_id = assigned.get((cid, slot))
                best_choice = (cur_id, None)  # (new_aid, swap_partner_cid)
                best_local_dps = best_dps

                for cand in pool_by_slot[slot]:
                    if cand.id == cur_id:
                        continue
                    holder = used_by.get(cand.id)

                    # Apply candidate move tentatively
                    if holder is None:
                        assigned[(cid, slot)] = cand.id
                        if cur_id:
                            used_by.pop(cur_id, None)
                        used_by[cand.id] = cid
                    else:
                        # Swap cand between holder and cid
                        assigned[(cid, slot)] = cand.id
                        used_by[cand.id] = cid
                        if cur_id:
                            assigned[(holder, slot)] = cur_id
                            used_by[cur_id] = holder
                        else:
                            assigned.pop((holder, slot), None)

                    sync_states()
                    sim = simulate_team_dps(team, kits, working_states, artifact_sets)
                    dps = float(sim["total_dps"])

                    if dps > best_local_dps + 1e-3:
                        best_local_dps = dps
                        best_choice = (cand.id, holder)

                    # Revert tentative move
                    if cur_id:
                        assigned[(cid, slot)] = cur_id
                        used_by[cur_id] = cid
                    else:
                        assigned.pop((cid, slot), None)

                    if holder is None:
                        used_by.pop(cand.id, None)
                    else:
                        assigned[(holder, slot)] = cand.id
                        used_by[cand.id] = holder

                # Commit best move for (cid, slot) if it improved team DPS
                chosen_id, holder = best_choice
                if chosen_id != cur_id and chosen_id is not None:
                    if holder is None:
                        assigned[(cid, slot)] = chosen_id
                        if cur_id:
                            used_by.pop(cur_id, None)
                        used_by[chosen_id] = cid
                    else:
                        assigned[(cid, slot)] = chosen_id
                        used_by[chosen_id] = cid
                        if cur_id:
                            assigned[(holder, slot)] = cur_id
                            used_by[cur_id] = holder
                        else:
                            assigned.pop((holder, slot), None)
                    best_dps = best_local_dps
                    improved = True

        if not improved:
            break

    sync_states()
    after_sim = simulate_team_dps(team, kits, working_states, artifact_sets)

    # Build human-readable swap actions
    swaps: List[Dict[str, str]] = []
    for cid in member_ids:
        for slot in SLOTS:
            aid = assigned.get((cid, slot))
            if not aid:
                continue
            orig = initial_owner.get(aid)
            if orig != cid:
                art = pool_by_id[aid]
                swaps.append(
                    {
                        "artifact_id": aid,
                        "slot": slot,
                        "set_key": art.set_key,
                        "main_stat": art.main_stat,
                        "from": orig or "bag",
                        "to": cid,
                    }
                )

    before_dps = float(before_sim["total_dps"])
    after_dps = float(after_sim["total_dps"])
    gain_pct = ((after_dps - before_dps) / max(before_dps, 1.0)) * 100.0

    return {
        "team_id": team.id,
        "team_name": team.name,
        "before_dps": round(before_dps, 1),
        "after_dps": round(after_dps, 1),
        "gain_pct": round(gain_pct, 2),
        "before_member_dps": before_sim["member_dps"],
        "after_member_dps": after_sim["member_dps"],
        "swaps": swaps,
    }
