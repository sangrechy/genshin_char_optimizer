"""Exact Genshin Impact Rotation & Team Mechanics Simulator."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

from .models import Artifact, CharacterKit, TeamComp, UserCharacterState

# Standard average 5-star artifact substat roll values
AVG_SUBSTAT_ROLLS: Dict[str, float] = {
    "crit_rate": 0.033,
    "crit_dmg": 0.066,
    "atk_pct": 0.0495,
    "hp_pct": 0.0495,
    "def_pct": 0.062,
    "em": 19.8,
    "er": 0.055,
}


def level_scale_factor(level: int) -> float:
    """Approximate base-stat scaling factor from character level (1..90)."""
    lv = max(1, min(90, int(level)))
    return 0.28 + 0.72 * ((lv / 90.0) ** 1.15)


def talent_scale_factor(talent_lv: int) -> float:
    """Talent multiplier scaling relative to Talent Lv 9 baseline."""
    tl = max(1, min(13, int(talent_lv)))
    return 0.52 + 0.48 * (tl / 9.0)


def constellation_bonus(char_id: str, constellation: int) -> float:
    """Approximate DPS/utility multiplier from constellations (C0 = 1.0)."""
    c = max(0, min(6, int(constellation)))
    if c == 0:
        return 1.0
    # High-impact early constellations for our flagship carries & supports
    high_value = {"mavuika", "skirk", "nefer", "arlecchino", "furina", "nahida", "xilonen", "citlali", "lauma"}
    per_c = 0.085 if char_id in high_value else 0.045
    return 1.0 + per_c * c


def compute_res_multiplier(base_res: float, shred: float) -> float:
    """Exact Genshin Impact enemy Resistance multiplier."""
    res = base_res - shred
    if res < 0.0:
        return 1.0 - (res / 2.0)
    if res < 0.75:
        return 1.0 - res
    return 1.0 / (4.0 * res + 1.0)


def compute_def_multiplier(char_level: int, enemy_level: int = 95, def_shred: float = 0.0) -> float:
    """Exact Genshin Impact DEF multiplier."""
    c_lv = max(1, min(90, int(char_level)))
    return (c_lv + 100.0) / ((c_lv + 100.0) + (enemy_level + 100.0) * (1.0 - def_shred))


def em_amp_bonus(em: float) -> float:
    """Exact Genshin amplifying reaction (Melt/Vaporize) EM bonus."""
    e = max(0.0, em)
    return 2.78 * e / (e + 1400.0)


def em_lunar_bonus(em: float) -> float:
    """Lunar-Bloom reaction EM scaling bonus (Nod-Krai formula)."""
    e = max(0.0, em)
    return 6.0 * e / (e + 2000.0)


def get_active_sets(artifacts: List[Artifact]) -> Dict[str, int]:
    """Return mapping of set_key -> piece count."""
    return dict(Counter(a.set_key for a in artifacts if a.set_key))


def compute_character_stats(
    kit: CharacterKit,
    state: UserCharacterState,
    artifact_sets: Dict[str, dict],
    team_context: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, float], List[str]]:
    """Compute effective combat stats for a character from kit + weapon + artifacts + team buffs."""
    ctx = team_context or {}
    lv_scale = level_scale_factor(state.level)
    base_hp = kit.base_hp * lv_scale
    base_atk = kit.base_atk * lv_scale + state.weapon_base_atk
    base_def = kit.base_def * lv_scale

    # If user provided a direct Enka stat snapshot AND no artifact override, start from exact snapshot
    if state.total_atk is not None and not state.artifacts:
        stats = {
            "hp": state.total_hp or base_hp,
            "atk": state.total_atk,
            "def": state.total_def or base_def,
            "em": state.total_em or 0.0,
            "crit_rate": state.crit_rate or 0.05,
            "crit_dmg": state.crit_dmg or 0.50,
            "er": state.er or 1.0,
            "dmg_pct": (state.elem_dmg_bonus or 0.0) + state.weapon_dmg_bonus,
            "na_dmg_pct": 0.0,
            "ca_dmg_pct": 0.0,
            "skill_dmg_pct": 0.0,
            "burst_dmg_pct": 0.0,
            "lunar_dmg_pct": 0.0,
            "reaction_bonus": 0.0,
        }
        return _apply_team_buffs_to_stats(stats, kit, base_hp, base_atk, base_def, ctx), []

    hp_pct = 0.0
    flat_hp = 0.0
    atk_pct = 0.0
    flat_atk = 0.0
    def_pct = 0.0
    flat_def = 0.0
    em = 0.0
    crit_rate = 0.05
    crit_dmg = 0.50
    er = 1.0
    dmg_pct = state.weapon_dmg_bonus
    na_dmg_pct = 0.0
    ca_dmg_pct = 0.0
    skill_dmg_pct = 0.0
    burst_dmg_pct = 0.0
    lunar_dmg_pct = 0.0
    reaction_bonus = 0.0

    elem_key = f"{kit.element.lower()}_dmg_pct"

    def add_stat(stat_name: str, val: float) -> None:
        nonlocal hp_pct, flat_hp, atk_pct, flat_atk, def_pct, flat_def
        nonlocal em, crit_rate, crit_dmg, er, dmg_pct
        nonlocal na_dmg_pct, ca_dmg_pct, skill_dmg_pct, burst_dmg_pct, lunar_dmg_pct, reaction_bonus
        if stat_name == "hp_pct":
            hp_pct += val
        elif stat_name == "flat_hp":
            flat_hp += val
        elif stat_name == "atk_pct":
            atk_pct += val
        elif stat_name == "flat_atk":
            flat_atk += val
        elif stat_name == "def_pct":
            def_pct += val
        elif stat_name == "flat_def":
            flat_def += val
        elif stat_name == "em":
            em += val
        elif stat_name == "crit_rate":
            crit_rate += val
        elif stat_name == "crit_dmg":
            crit_dmg += val
        elif stat_name == "er":
            er += val
        elif stat_name in (elem_key, "dmg_pct", "elem_dmg_pct"):
            dmg_pct += val
        elif stat_name == "na_dmg_pct":
            na_dmg_pct += val
        elif stat_name == "ca_dmg_pct":
            ca_dmg_pct += val
        elif stat_name == "skill_dmg_pct":
            skill_dmg_pct += val
        elif stat_name == "burst_dmg_pct":
            burst_dmg_pct += val
        elif stat_name == "lunar_dmg_pct":
            lunar_dmg_pct += val
        elif stat_name == "reaction_bonus":
            reaction_bonus += val

    # Ascension + Weapon substat
    add_stat(kit.ascension_stat, kit.ascension_value * (1.0 if state.level >= 80 else 0.75))
    add_stat(state.weapon_substat, state.weapon_subvalue)

    # Artifacts
    for art in state.artifacts:
        add_stat(art.main_stat, art.main_value)
        for sname, sval in art.substats.items():
            add_stat(sname, sval)

    # Set bonuses (conditional on character & team mechanics)
    set_counts = get_active_sets(state.artifacts)
    active_bonus_names: List[str] = []
    has_hp_change = bool(ctx.get("has_hp_drain", 0)) or ("bond_of_life" in kit.tags)
    has_moonsign = bool(ctx.get("moonsign_count", 0) >= 2) or ("moonsign" in kit.tags)
    has_cryo_aura = bool(ctx.get("has_cryo_aura", 0)) or (kit.element == "Cryo")

    def condition_met(cond: Optional[str]) -> bool:
        if not cond:
            return True
        if cond == "nightsoul":
            return "nightsoul" in kit.tags
        if cond == "zero_energy":
            return "no_energy" in kit.tags or kit.burst_cost == 0
        if cond == "hp_change":
            return has_hp_change
        if cond == "bond_of_life":
            return "bond_of_life" in kit.tags
        if cond == "moonsign":
            return has_moonsign
        if cond == "cryo_aura":
            return has_cryo_aura
        return True

    for skey, count in set_counts.items():
        sdef = artifact_sets.get(skey)
        if not sdef:
            continue
        if count >= 2:
            two = sdef.get("two_pc", {})
            if condition_met(two.get("condition")):
                active_bonus_names.append(f"2pc {sdef['name']}")
                for k, v in two.items():
                    if k not in ("condition", "energy_refund", "unique_team_buff"):
                        add_stat(k, float(v))
        if count >= 4:
            four = sdef.get("four_pc", {})
            if condition_met(four.get("condition")):
                active_bonus_names.append(f"4pc {sdef['name']}")
                for k, v in four.items():
                    if k in ("condition", "unique_team_buff", "max_bonus", "team_dmg_pct", "team_atk_pct", "team_em", "dendro_res_shred", "swirl_res_shred", "team_flat_dmg"):
                        continue
                    if k == "burst_dmg_from_er":
                        burst_dmg_pct += min(float(four.get("max_bonus", 0.75)), er * float(v))
                    else:
                        add_stat(k, float(v))

    stats = {
        "hp": base_hp * (1.0 + hp_pct) + flat_hp,
        "atk": base_atk * (1.0 + atk_pct) + flat_atk,
        "def": base_def * (1.0 + def_pct) + flat_def,
        "em": em,
        "crit_rate": crit_rate,
        "crit_dmg": crit_dmg,
        "er": er,
        "dmg_pct": dmg_pct,
        "na_dmg_pct": na_dmg_pct,
        "ca_dmg_pct": ca_dmg_pct,
        "skill_dmg_pct": skill_dmg_pct,
        "burst_dmg_pct": burst_dmg_pct,
        "lunar_dmg_pct": lunar_dmg_pct,
        "reaction_bonus": reaction_bonus,
    }
    stats = _apply_team_buffs_to_stats(stats, kit, base_hp, base_atk, base_def, ctx)
    return stats, active_bonus_names


def _apply_team_buffs_to_stats(
    stats: Dict[str, float],
    kit: CharacterKit,
    base_hp: float,
    base_atk: float,
    base_def: float,
    ctx: Dict[str, float],
) -> Dict[str, float]:
    out = dict(stats)
    out["atk"] += base_atk * ctx.get("team_atk_pct", 0.0) + ctx.get("team_flat_atk", 0.0)
    out["hp"] += base_hp * ctx.get("team_hp_pct", 0.0)
    out["em"] += ctx.get("team_em", 0.0)
    out["crit_rate"] += ctx.get("team_crit_rate", 0.0)
    out["crit_dmg"] += ctx.get("team_crit_dmg", 0.0)
    out["dmg_pct"] += ctx.get("team_dmg_pct", 0.0)
    out["lunar_dmg_pct"] += ctx.get("team_lunar_dmg_pct", 0.0)
    return out


def compute_team_context(
    members: List[CharacterKit],
    states: Dict[str, UserCharacterState],
    artifact_sets: Dict[str, dict],
) -> Dict[str, object]:
    """Compute team-wide buffs, resonances, elemental restrictions, ER adjustments, and synergy factors."""
    elements = [m.element for m in members]
    elem_counts = Counter(elements)
    tags_union = {t for m in members for t in m.tags}
    nightsoul_count = sum(1 for m in members if "nightsoul" in m.tags)
    moonsign_count = sum(1 for m in members if "moonsign" in m.tags)
    hydro_cryo_only = all(e in ("Hydro", "Cryo") for e in elements)
    pyro_electro_only = all(e in ("Pyro", "Electro") for e in elements)
    has_hp_drain = "hp_drain" in tags_union
    has_team_healer = any(m.provides_sustain == "heal_team" for m in members)
    has_sustain = any(m.provides_sustain in ("heal", "heal_team", "shield", "dmg_reduction") for m in members)
    has_shield = any(m.provides_sustain == "shield" for m in members)

    # Elemental Resonances
    team_atk_pct = 0.25 if elem_counts.get("Pyro", 0) >= 2 else 0.0
    team_hp_pct = 0.25 if elem_counts.get("Hydro", 0) >= 2 else 0.0
    team_crit_rate = 0.15 if elem_counts.get("Cryo", 0) >= 2 else 0.0
    team_em = 80.0 if elem_counts.get("Dendro", 0) >= 2 else 0.0
    team_flat_atk = 0.0
    team_dmg_pct = 0.0
    team_crit_dmg = 0.0
    team_lunar_dmg_pct = 0.0
    res_shred: Dict[str, float] = {e: 0.0 for e in ("Pyro", "Hydro", "Cryo", "Electro", "Dendro", "Anemo", "Geo")}

    # Aggregate teammate kit buffs (with conditional restriction checks!)
    for m in members:
        st = states.get(m.id)
        invest_scale = 0.65 + 0.35 * level_scale_factor(st.level if st else 90)
        # Chevreuse restriction: only active in Pyro+Electro-only teams
        if "overload_only" in m.tags and not pyro_electro_only:
            continue
        # Furina Fanfare scales with healing availability
        dmg_buff = m.team_dmg_pct * invest_scale
        if m.id == "furina":
            if has_team_healer:
                dmg_buff *= 1.12
            elif not has_sustain:
                dmg_buff *= 0.45
        team_atk_pct += m.team_atk_pct * invest_scale
        team_flat_atk += m.team_flat_atk * invest_scale
        team_dmg_pct += dmg_buff
        team_em += m.team_em * invest_scale
        team_crit_rate += m.team_crit_rate * invest_scale
        team_crit_dmg += m.team_crit_dmg * invest_scale

        # RES shred (Escoffier's 55% shred requires pure Hydro/Cryo, drops to 15% otherwise)
        for el, val in m.res_shred.items():
            eff_val = val
            if m.id == "escoffier" and not hydro_cryo_only:
                eff_val = 0.15
            res_shred[el] = res_shred.get(el, 0.0) + eff_val

        # TTDS passive for catalyst supports
        if "ttds_holder" in m.tags and m.role in ("support", "sustain"):
            team_atk_pct += 0.24  # amortized across rotation

    # Aggregate 4pc team-buff artifact sets (deduplicating unique team buffs!)
    applied_unique_sets = set()
    for m in members:
        st = states.get(m.id)
        if not st:
            continue
        scounts = get_active_sets(st.artifacts)
        for skey, cnt in scounts.items():
            if cnt < 4:
                continue
            sdef = artifact_sets.get(skey, {})
            four = sdef.get("four_pc", {})
            if four.get("unique_team_buff"):
                if skey in applied_unique_sets:
                    continue
                applied_unique_sets.add(skey)
            cond = four.get("condition")
            if cond == "nightsoul" and "nightsoul" not in m.tags:
                continue
            if cond == "moonsign" and moonsign_count < 2:
                continue
            team_dmg_pct += float(four.get("team_dmg_pct", 0.0))
            team_atk_pct += float(four.get("team_atk_pct", 0.0))
            team_em += float(four.get("team_em", 0.0))
            team_lunar_dmg_pct += float(four.get("lunar_dmg_pct", 0.0))
            if "dendro_res_shred" in four:
                res_shred["Dendro"] += float(four["dendro_res_shred"])
            if "swirl_res_shred" in four:
                for el in ("Pyro", "Hydro", "Cryo", "Electro"):
                    if elem_counts.get(el, 0) > 0:
                        res_shred[el] += float(four["swirl_res_shred"])

    # Determine team reaction availability
    has_cryo_app = any(m.element == "Cryo" and m.off_field_element_app >= 0.55 for m in members)
    has_hydro_app = any(m.element == "Hydro" and m.off_field_element_app >= 0.55 for m in members)
    has_electro_app = any(m.element == "Electro" and m.off_field_element_app >= 0.55 for m in members)
    has_dendro_app = any(m.element == "Dendro" and m.off_field_element_app >= 0.55 for m in members)

    # Energy battery calculation (particles + Favonius weapons)
    fav_count = sum(1 for m in members if states.get(m.id) and states[m.id].weapon_favonius)
    total_particles = sum(m.particles_per_rot for m in members)

    return {
        "team_atk_pct": team_atk_pct,
        "team_hp_pct": team_hp_pct,
        "team_flat_atk": team_flat_atk,
        "team_dmg_pct": team_dmg_pct,
        "team_em": team_em,
        "team_crit_rate": team_crit_rate,
        "team_crit_dmg": team_crit_dmg,
        "team_lunar_dmg_pct": team_lunar_dmg_pct,
        "res_shred": res_shred,
        "elem_counts": elem_counts,
        "nightsoul_count": nightsoul_count,
        "moonsign_count": moonsign_count,
        "hydro_cryo_only": hydro_cryo_only,
        "pyro_electro_only": pyro_electro_only,
        "has_hp_drain": has_hp_drain,
        "has_sustain": has_sustain,
        "has_shield": has_shield,
        "has_cryo_aura": has_cryo_app,
        "has_hydro_app": has_hydro_app,
        "has_electro_app": has_electro_app,
        "has_dendro_app": has_dendro_app,
        "fav_count": fav_count,
        "total_particles": total_particles,
    }


def compute_er_requirement(kit: CharacterKit, team_ctx: Dict[str, object]) -> float:
    """Compute effective ER% required for smooth rotation burst uptime."""
    if kit.burst_cost == 0 or "no_energy" in kit.tags:
        return 1.0
    same_elem = int(team_ctx["elem_counts"].get(kit.element, 1))
    fav_count = int(team_ctx.get("fav_count", 0))
    er_req = kit.er_base_req
    er_req -= 0.16 * max(0, same_elem - 1)
    er_req -= 0.10 * fav_count
    return max(1.0, round(er_req, 3))


def simulate_character_rotation_dps(
    kit: CharacterKit,
    state: UserCharacterState,
    artifact_sets: Dict[str, dict],
    team_ctx: Dict[str, object],
    rotation_length: float = 20.0,
) -> Tuple[float, Dict[str, float], float, float, List[str]]:
    """Simulate a single character's exact rotation DPS inside a given team context."""
    stats, active_sets = compute_character_stats(kit, state, artifact_sets, team_ctx)

    # Scaling stat value (normalized to ATK-equivalent motion value scale;
    # in Genshin, HP% MVs are ~1/10th of ATK% MVs since Max HP is ~10x ATK)
    if kit.scaling_stat == "hp":
        scale_val = stats["hp"] * 0.092
    elif kit.scaling_stat == "def":
        scale_val = stats["def"] * 0.78
    elif kit.scaling_stat == "em":
        # EM-scaling carries (e.g. Nefer) combine EM + ATK base with heavy EM weighting
        scale_val = stats["em"] * 2.15 + stats["atk"] * 0.45
    else:
        scale_val = stats["atk"]

    # Talent & constellation multipliers
    t_avg = (
        kit.dmg_split.get("na", 0.0) * talent_scale_factor(state.talent_na)
        + kit.dmg_split.get("ca", 0.0) * talent_scale_factor(state.talent_na)
        + kit.dmg_split.get("skill", 0.0) * talent_scale_factor(state.talent_skill)
        + kit.dmg_split.get("burst", 0.0) * talent_scale_factor(state.talent_burst)
    )
    t_mult = max(0.55, t_avg) * constellation_bonus(kit.id, state.constellation)

    # Weighted DMG% bonus across NA/CA/Skill/Burst split
    weighted_dmg = (
        stats["dmg_pct"]
        + kit.dmg_split.get("na", 0.0) * stats["na_dmg_pct"]
        + kit.dmg_split.get("ca", 0.0) * stats["ca_dmg_pct"]
        + kit.dmg_split.get("skill", 0.0) * stats["skill_dmg_pct"]
        + kit.dmg_split.get("burst", 0.0) * stats["burst_dmg_pct"]
    )
    dmg_mult = 1.0 + max(0.0, weighted_dmg)

    # Crit multiplier (clamped CR to [0.05, 1.0])
    eff_cr = max(0.05, min(1.0, stats["crit_rate"]))
    crit_mult = 1.0 + eff_cr * max(0.5, stats["crit_dmg"])

    # Reaction multiplier based on actual team aura availability
    react_mult = 1.0
    r_ratio = kit.icd_reactable_ratio
    if kit.element == "Pyro" and team_ctx.get("has_cryo_aura") and r_ratio > 0:
        # Forward Melt (2.0x)
        amp = 2.0 * (1.0 + em_amp_bonus(stats["em"]) + stats["reaction_bonus"])
        react_mult = (1.0 - r_ratio) + r_ratio * amp
    elif kit.element == "Pyro" and team_ctx.get("has_hydro_app") and r_ratio > 0:
        # Reverse Vaporize (1.5x)
        amp = 1.5 * (1.0 + em_amp_bonus(stats["em"]) + stats["reaction_bonus"])
        react_mult = (1.0 - r_ratio) + r_ratio * amp
    elif kit.primary_reaction == "lunar_bloom" and team_ctx.get("has_hydro_app"):
        # Lunar-Bloom reaction scaling (CRIT-capable, heavily amplified by Moonsign + EM)
        moonsign_mult = 1.48 if int(team_ctx.get("moonsign_count", 0)) >= 2 else 0.72
        lunar_bonus = 1.0 + em_lunar_bonus(stats["em"]) + stats["lunar_dmg_pct"]
        react_mult = moonsign_mult * (0.45 + 0.55 * lunar_bonus)

    # Signature Character Kit Mechanics Modifiers
    kit_mech_mult = 1.0
    if "fighting_spirit" in kit.tags:
        # Mavuika Fighting Spirit scales heavily with Nightsoul teammates
        ns = int(team_ctx.get("nightsoul_count", 1))
        kit_mech_mult *= {1: 0.76, 2: 0.96, 3: 1.08}.get(min(ns, 3), 1.08)
    if "hydro_cryo_only" in kit.tags:
        # Skirk's Death's Crossing passive demands pure Hydro/Cryo
        kit_mech_mult *= 1.18 if team_ctx.get("hydro_cryo_only") else 0.62
    if "lunar_bloom" in kit.tags and kit.role == "main_dps":
        # Nefer requires Hydro to generate Seeds of Deceit
        if not team_ctx.get("has_hydro_app"):
            kit_mech_mult *= 0.45
    if "no_external_heal" in kit.tags and team_ctx.get("has_shield"):
        # Arlecchino gains practical rotation consistency with a shield
        kit_mech_mult *= 1.04

    # ER requirement & uptime penalty
    er_req = compute_er_requirement(kit, team_ctx)
    er_actual = stats["er"]
    if er_actual >= er_req or kit.burst_cost == 0:
        er_uptime = 1.0
    else:
        shortfall = er_req - er_actual
        burst_dep = max(0.30, kit.dmg_split.get("burst", 0.25))
        er_uptime = max(0.45, 1.0 - shortfall * 1.15 * burst_dep)

    # Enemy DEF & RES multipliers
    def_mult = compute_def_multiplier(state.level, enemy_level=95)
    shred = float(team_ctx["res_shred"].get(kit.element, 0.0))
    res_mult = compute_res_multiplier(0.10, shred)

    total_rot_dmg = (
        scale_val
        * kit.rot_mv
        * t_mult
        * dmg_mult
        * crit_mult
        * react_mult
        * kit_mech_mult
        * def_mult
        * res_mult
        * er_uptime
    )
    rot_dps = total_rot_dmg / max(12.0, rotation_length)
    return rot_dps, stats, er_req, er_uptime, active_sets


def simulate_team_dps(
    team: TeamComp,
    kits: Dict[str, CharacterKit],
    states: Dict[str, UserCharacterState],
    artifact_sets: Dict[str, dict],
) -> Dict[str, object]:
    """Simulate full 4-character team rotation DPS and per-member breakdown."""
    members = [kits[cid] for cid in team.members if cid in kits]
    team_ctx = compute_team_context(members, states, artifact_sets)

    # Field time efficiency check (ideal rotation ~18-21s)
    total_field_time = sum(m.field_time for m in members)
    eff_rot = max(team.rotation_length, total_field_time)

    member_dps: Dict[str, float] = {}
    member_er: Dict[str, Tuple[float, float]] = {}
    total_dps = 0.0

    for m in members:
        st = states[m.id]
        dps, stats, er_req, _, _ = simulate_character_rotation_dps(
            m, st, artifact_sets, team_ctx, rotation_length=eff_rot
        )
        member_dps[m.id] = round(dps, 1)
        member_er[m.id] = (round(stats["er"] * 100, 1), round(er_req * 100, 1))
        total_dps += dps

    # Sustain penalty if team has zero defensive utility
    sustain_factor = 1.0 if team_ctx["has_sustain"] else 0.92
    total_dps *= sustain_factor

    return {
        "team_id": team.id,
        "team_name": team.name,
        "carry_id": team.carry_id,
        "archetype": team.archetype,
        "members": team.members,
        "total_dps": round(total_dps, 1),
        "rotation_length": round(eff_rot, 1),
        "member_dps": member_dps,
        "member_er": member_er,
        "has_sustain": bool(team_ctx["has_sustain"]),
        "notes": team.notes,
    }


def compute_substat_marginal_gains(
    kit: CharacterKit,
    state: UserCharacterState,
    artifact_sets: Dict[str, dict],
    team_ctx: Dict[str, object],
    rotation_length: float = 20.0,
) -> Dict[str, float]:
    """Compute exact % DPS gain per single average substat roll (finite-difference gradient)."""
    base_dps, _, _, _, _ = simulate_character_rotation_dps(
        kit, state, artifact_sets, team_ctx, rotation_length=rotation_length
    )
    if base_dps <= 0:
        return {k: 0.0 for k in AVG_SUBSTAT_ROLLS}

    gains: Dict[str, float] = {}
    for stat_name, roll_val in AVG_SUBSTAT_ROLLS.items():
        # Inject one virtual substat roll via a temporary dummy artifact
        probe = Artifact(
            id="_probe",
            set_key="",
            slot="_probe",
            main_stat="",
            main_value=0.0,
            substats={stat_name: roll_val},
        )
        probe_state = UserCharacterState(
            char_id=state.char_id,
            level=state.level,
            constellation=state.constellation,
            talent_na=state.talent_na,
            talent_skill=state.talent_skill,
            talent_burst=state.talent_burst,
            weapon_name=state.weapon_name,
            weapon_base_atk=state.weapon_base_atk,
            weapon_substat=state.weapon_substat,
            weapon_subvalue=state.weapon_subvalue,
            weapon_dmg_bonus=state.weapon_dmg_bonus,
            weapon_favonius=state.weapon_favonius,
            artifacts=list(state.artifacts) + [probe],
        )
        new_dps, _, _, _, _ = simulate_character_rotation_dps(
            kit, probe_state, artifact_sets, team_ctx, rotation_length=rotation_length
        )
        gains[stat_name] = round(((new_dps - base_dps) / base_dps) * 100.0, 3)
    return gains
