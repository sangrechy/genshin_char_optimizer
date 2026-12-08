"""Exact Genshin Impact Rotation & Team Mechanics Simulator (64-parameter engine)."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

from .models import Artifact, CharacterKit, TeamComp, UserCharacterState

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
    lv = max(1, min(90, int(level)))
    return 0.28 + 0.72 * ((lv / 90.0) ** 1.15)


def talent_scale_factor(talent_lv: int) -> float:
    tl = max(1, min(13, int(talent_lv)))
    return 0.52 + 0.48 * (tl / 9.0)


def constellation_bonus(char_id: str, constellation: int) -> float:
    c = max(0, min(6, int(constellation)))
    if c == 0:
        return 1.0
    high_value = {
        "mavuika", "skirk", "nefer", "arlecchino", "neuvillette",
        "furina", "nahida", "xilonen", "citlali", "lauma", "flins", "clorinde", "varesa",
    }
    per_c = 0.085 if char_id in high_value else 0.045
    return 1.0 + per_c * c


def compute_res_multiplier(base_res: float, shred: float) -> float:
    res = base_res - shred
    if res < 0.0:
        return 1.0 - (res / 2.0)
    if res < 0.75:
        return 1.0 - res
    return 1.0 / (4.0 * res + 1.0)


def compute_def_multiplier(
    char_level: int,
    enemy_level: int = 95,
    def_shred: float = 0.0,
    def_ignore: float = 0.0,
) -> float:
    c_lv = max(1, min(90, int(char_level)))
    eff_def = (enemy_level + 100.0) * (1.0 - min(0.9, def_shred)) * (1.0 - min(0.9, def_ignore))
    return (c_lv + 100.0) / ((c_lv + 100.0) + eff_def)


def em_amp_bonus(em: float) -> float:
    e = max(0.0, em)
    return 2.78 * e / (e + 1400.0)


def em_quicken_bonus(em: float) -> float:
    e = max(0.0, em)
    return 5.0 * e / (e + 1200.0)


def em_lunar_bonus(em: float) -> float:
    e = max(0.0, em)
    return 6.0 * e / (e + 2000.0)


def get_active_sets(artifacts: List[Artifact]) -> Dict[str, int]:
    return dict(Counter(a.set_key for a in artifacts if a.set_key))


def compute_character_stats(
    kit: CharacterKit,
    state: UserCharacterState,
    artifact_sets: Dict[str, dict],
    team_context: Optional[Dict[str, object]] = None,
) -> Tuple[Dict[str, float], List[str]]:
    """Compute effective combat stats including innate kit passives, artifacts, sets, and team buffs."""
    ctx = team_context or {}
    lv_scale = level_scale_factor(state.level)
    base_hp = kit.base_hp * lv_scale
    base_atk = kit.base_atk * lv_scale + state.weapon_base_atk
    base_def = kit.base_def * lv_scale

    if state.total_atk is not None and not state.artifacts:
        stats = {
            "hp": state.total_hp or base_hp,
            "atk": state.total_atk,
            "def": state.total_def or base_def,
            "em": state.total_em or 0.0,
            "crit_rate": (state.crit_rate or 0.05) + kit.innate_crit_rate,
            "crit_dmg": (state.crit_dmg or 0.50) + kit.innate_crit_dmg,
            "er": state.er or 1.0,
            "dmg_pct": (state.elem_dmg_bonus or 0.0) + state.weapon_dmg_bonus + kit.innate_dmg_bonus,
            "na_dmg_pct": 0.0,
            "ca_dmg_pct": 0.0,
            "skill_dmg_pct": 0.0,
            "burst_dmg_pct": 0.0,
            "lunar_dmg_pct": kit.reaction_dmg_bonus,
            "reaction_bonus": kit.reaction_dmg_bonus,
        }
        return _apply_team_buffs_to_stats(stats, kit, base_hp, base_atk, base_def, ctx), []

    hp_pct = 0.0
    flat_hp = 0.0
    atk_pct = 0.0
    flat_atk = 0.0
    def_pct = 0.0
    flat_def = 0.0
    em = 0.0
    crit_rate = 0.05 + kit.innate_crit_rate
    crit_dmg = 0.50 + kit.innate_crit_dmg
    er = 1.0
    dmg_pct = state.weapon_dmg_bonus + kit.innate_dmg_bonus
    na_dmg_pct = 0.0
    ca_dmg_pct = 0.0
    skill_dmg_pct = 0.0
    burst_dmg_pct = 0.0
    lunar_dmg_pct = kit.reaction_dmg_bonus
    reaction_bonus = kit.reaction_dmg_bonus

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

    add_stat(kit.ascension_stat, kit.ascension_value * (1.0 if state.level >= 80 else 0.75))
    add_stat(state.weapon_substat, state.weapon_subvalue)

    for art in state.artifacts:
        add_stat(art.main_stat, art.main_value)
        for sname, sval in art.substats.items():
            add_stat(sname, sval)

    set_counts = get_active_sets(state.artifacts)
    active_bonus_names: List[str] = []
    has_hp_change = bool(ctx.get("has_hp_drain", 0)) or kit.hp_drain_per_rot > 0 or ("bond_of_life" in kit.tags)
    has_moonsign = bool(int(ctx.get("moonsign_count", 0)) >= 2) or ("moonsign" in kit.tags)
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
    ctx: Dict[str, object],
) -> Dict[str, float]:
    out = dict(stats)
    out["atk"] += base_atk * float(ctx.get("team_atk_pct", 0.0)) + float(ctx.get("team_flat_atk", 0.0))
    out["hp"] += base_hp * float(ctx.get("team_hp_pct", 0.0))
    out["em"] += float(ctx.get("team_em", 0.0))
    out["crit_rate"] += float(ctx.get("team_crit_rate", 0.0))
    out["crit_dmg"] += float(ctx.get("team_crit_dmg", 0.0))
    out["dmg_pct"] += float(ctx.get("team_dmg_pct", 0.0))
    out["lunar_dmg_pct"] += float(ctx.get("team_lunar_dmg_pct", 0.0))
    return out


def _resolve_targeted_buffs(
    target: CharacterKit,
    members: List[CharacterKit],
    states: Dict[str, UserCharacterState],
    team_ctx: Dict[str, object],
) -> Dict[str, float]:
    """Compute buffs that ACTUALLY apply to `target` based on element, reaction, and kit rules.

    Prevents unrealistic buff leaks (e.g. Lauma buffing non-Lunar carries, Xianyun buffing
    non-Plunge carries, Shenhe buffing non-Cryo, Faruzan buffing non-Anemo, Sara buffing non-Electro).
    """
    pyro_electro_only = bool(team_ctx["pyro_electro_only"])
    has_team_healer = bool(team_ctx["has_team_healer"])
    total_heal_pct = float(team_ctx["total_heal_pct"])
    total_hp_drain = float(team_ctx["total_hp_drain"])

    atk_pct = float(team_ctx["res_atk_pct"])
    hp_pct = float(team_ctx["res_hp_pct"])
    flat_atk = 0.0
    dmg_pct = float(team_ctx["res_dmg_pct"])
    em = float(team_ctx["res_em"])
    crit_rate = float(team_ctx["res_crit_rate"])
    crit_dmg = 0.0
    lunar_dmg_pct = float(team_ctx["set_lunar_dmg_pct"])
    additive_dmg = 0.0
    def_shred = 0.0

    # Add deduplicated 4pc artifact team buffs
    atk_pct += float(team_ctx["set_atk_pct"])
    dmg_pct += float(team_ctx["set_dmg_pct"])
    em += float(team_ctx["set_em"])

    is_lunar_bloom = target.primary_reaction == "lunar_bloom"
    is_lunar_any = target.primary_reaction in ("lunar_bloom", "lunar_charged")
    is_plunge = "plunge_carry" in target.tags

    for m in members:
        if m.id == target.id and m.role != "support":
            # A carry doesn't double-count its own team buff unless it's a self-buffing support
            pass
        st = states.get(m.id)
        invest = 0.65 + 0.35 * level_scale_factor(st.level if st else 90)
        uptime = max(0.35, m.buff_uptime) if m.buff_uptime > 0 else 0.85

        # Chevreuse: strictly Pyro + Electro teams only
        if m.team_restriction == "pyro_electro_only" and not pyro_electro_only:
            continue

        # Lauma: ONLY buffs Lunar-Bloom / Bloom carries
        if m.id == "lauma":
            if is_lunar_bloom:
                em += m.team_em * invest * uptime
                crit_rate += m.team_crit_rate * invest * uptime
                crit_dmg += m.team_crit_dmg * invest * uptime
                lunar_dmg_pct += m.team_dmg_pct * invest * uptime
                additive_dmg += m.additive_base_dmg * invest * uptime
            continue

        # Columbina: Lunar DMG% buff ONLY applies to Lunar-Bloom / Lunar-Charged carries
        if m.id == "columbina":
            if is_lunar_any:
                lunar_dmg_pct += m.team_dmg_pct * invest * uptime
                em += m.team_em * invest * uptime
            continue

        # Ineffa: Lunar-Charged buff ONLY applies to Lunar-Charged / Electro-Charged carries
        if m.id == "ineffa":
            if target.primary_reaction == "lunar_charged" or target.element in ("Hydro", "Electro"):
                em += m.team_em * invest * uptime
                if target.primary_reaction == "lunar_charged":
                    lunar_dmg_pct += m.team_dmg_pct * invest * uptime
            continue

        # Xianyun: Plunge flat DMG ONLY applies to Plunge carries (Xiao, Varesa, Hu Tao)
        if m.id == "xianyun":
            if is_plunge:
                additive_dmg += m.additive_base_dmg * invest * uptime
                dmg_pct += m.team_dmg_pct * invest * uptime
            continue

        # Shenhe: Icy Quills & Cryo DMG ONLY apply to Cryo characters
        if m.id == "shenhe":
            if target.element == "Cryo":
                additive_dmg += m.additive_base_dmg * invest * uptime
                dmg_pct += m.team_dmg_pct * invest * uptime
            continue

        # Faruzan: Anemo DMG% & CRIT DMG ONLY apply to Anemo characters
        if m.id == "faruzan":
            if target.element == "Anemo":
                dmg_pct += m.team_dmg_pct * invest * uptime
                crit_dmg += m.team_crit_dmg * invest * uptime
            continue

        # Kujou Sara: C6 Electro CRIT DMG ONLY applies to Electro characters
        if m.id == "kujou_sara":
            flat_atk += m.team_flat_atk * invest * uptime
            if target.element == "Electro":
                crit_dmg += m.team_crit_dmg * invest * uptime
            continue

        # Nilou: Bloom/Lunar-Bloom EM & DMG% ONLY apply to Dendro/Hydro bloom teams
        if m.id == "nilou":
            if is_lunar_bloom:
                em += m.team_em * invest * uptime
                lunar_dmg_pct += m.team_dmg_pct * invest * uptime
            continue

        # Bennett: Flat ATK applies to everyone, C6 +15% Pyro DMG ONLY to Pyro characters
        if m.id == "bennett":
            flat_atk += m.team_flat_atk * invest * uptime
            if target.element == "Pyro":
                dmg_pct += m.team_dmg_pct * invest * uptime
            continue

        # Furina: Fanfare universal DMG% scaled by HP drain + healing flux,
        # severely penalized if the target carry cannot be healed externally (Arlecchino anti-synergy)
        if m.id == "furina":
            flux = min(1.25, 0.45 + 0.55 * total_heal_pct + 0.30 * total_hp_drain)
            fanfare = m.team_dmg_pct * invest * (1.12 if has_team_healer else flux)
            if not target.can_be_healed_externally:
                fanfare *= 0.35
            dmg_pct += fanfare
            continue

        # Kazuha: Elemental DMG% only for Swirlable PHEC elements
        if m.id == "kazuha":
            if target.element in ("Pyro", "Hydro", "Cryo", "Electro"):
                dmg_pct += m.team_dmg_pct * invest * uptime
            continue

        # Generic universal buffers (Iansan, Mona, Yelan, Sucrose, Nahida, Rosaria, Raiden, Mavuika, etc.)
        atk_pct += m.team_atk_pct * invest * uptime
        flat_atk += m.team_flat_atk * invest * uptime
        dmg_pct += m.team_dmg_pct * invest * uptime
        em += m.team_em * invest * uptime
        crit_rate += m.team_crit_rate * invest * uptime
        crit_dmg += m.team_crit_dmg * invest * uptime
        def_shred += m.def_shred

        # TTDS (+48% ATK amortized to +24%) only meaningful for ATK-scaling main DPS
        if "ttds_holder" in m.tags and m.role in ("support", "sustain") and target.role == "main_dps" and target.scaling_stat == "atk":
            atk_pct += 0.24

    return {
        "team_atk_pct": atk_pct,
        "team_hp_pct": hp_pct,
        "team_flat_atk": flat_atk,
        "team_dmg_pct": dmg_pct,
        "team_em": em,
        "team_crit_rate": crit_rate,
        "team_crit_dmg": crit_dmg,
        "team_lunar_dmg_pct": lunar_dmg_pct,
        "team_additive_dmg": additive_dmg,
        "team_def_shred": def_shred,
    }


def compute_team_context(
    members: List[CharacterKit],
    states: Dict[str, UserCharacterState],
    artifact_sets: Dict[str, dict],
) -> Dict[str, object]:
    """Compute team-wide resonances, elemental auras, Nightsoul points spent, and restrictions."""
    elements = [m.element for m in members]
    elem_counts = Counter(elements)
    phec_distinct = len({e for e in elements if e in ("Pyro", "Hydro", "Cryo", "Electro")})
    hydro_react_elements = len({e for e in elements if e in ("Pyro", "Cryo", "Electro", "Dendro", "Anemo", "Geo")})
    tags_union = {t for m in members for t in m.tags}
    nightsoul_count = sum(1 for m in members if "nightsoul" in m.tags)
    total_nightsoul_spent = sum(m.nightsoul_spent_per_rot for m in members)
    moonsign_count = sum(1 for m in members if "moonsign" in m.tags)
    hydro_cryo_only = all(e in ("Hydro", "Cryo") for e in elements)
    pyro_electro_only = all(e in ("Pyro", "Electro") for e in elements)
    has_furina = any(m.id == "furina" for m in members)

    total_hp_drain = sum(m.hp_drain_per_rot for m in members)
    total_heal_pct = sum(m.heal_per_rot_pct for m in members)
    has_hp_drain = total_hp_drain > 0.0 or ("hp_drain" in tags_union)
    has_team_healer = any(m.provides_sustain == "heal_team" for m in members)
    has_sustain = any(m.provides_sustain in ("heal", "heal_team", "shield", "dmg_reduction") for m in members)
    has_shield = any(m.shield_strength_hp_ratio > 0 or m.provides_sustain == "shield" for m in members)
    team_ir = max((m.interruption_res for m in members), default=0.2)

    res_atk_pct = 0.25 if elem_counts.get("Pyro", 0) >= 2 else 0.0
    res_hp_pct = 0.25 if elem_counts.get("Hydro", 0) >= 2 else 0.0
    res_crit_rate = 0.15 if elem_counts.get("Cryo", 0) >= 2 else 0.0
    res_em = 80.0 if elem_counts.get("Dendro", 0) >= 2 else 0.0
    res_dmg_pct = 0.15 if (elem_counts.get("Geo", 0) >= 2 and has_shield) else 0.0

    team_energy_refund = sum(m.team_energy_refund for m in members)
    res_shred: Dict[str, float] = {e: 0.0 for e in ("Pyro", "Hydro", "Cryo", "Electro", "Dendro", "Anemo", "Geo")}
    if elem_counts.get("Geo", 0) >= 2 and has_shield:
        res_shred["Geo"] += 0.20

    for m in members:
        uptime = max(0.35, m.buff_uptime) if m.buff_uptime > 0 else 0.85
        if m.team_restriction == "pyro_electro_only" and not pyro_electro_only:
            continue
        for el, val in m.res_shred.items():
            eff_val = val
            if m.id == "escoffier" and not hydro_cryo_only:
                eff_val = 0.15
            res_shred[el] = res_shred.get(el, 0.0) + eff_val * min(1.0, uptime + 0.1)

    set_atk_pct = 0.0
    set_dmg_pct = 0.0
    set_em = 0.0
    set_lunar_dmg_pct = 0.0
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
            set_dmg_pct += float(four.get("team_dmg_pct", 0.0))
            set_atk_pct += float(four.get("team_atk_pct", 0.0))
            set_em += float(four.get("team_em", 0.0))
            set_lunar_dmg_pct += float(four.get("lunar_dmg_pct", 0.0))
            if "dendro_res_shred" in four:
                res_shred["Dendro"] += float(four["dendro_res_shred"])
            if "swirl_res_shred" in four:
                for el in ("Pyro", "Hydro", "Cryo", "Electro"):
                    if elem_counts.get(el, 0) > 0:
                        res_shred[el] += float(four["swirl_res_shred"])

    has_pyro_app = any(m.element == "Pyro" and m.off_field_element_app >= 0.55 for m in members)
    has_cryo_app = any(m.element == "Cryo" and m.off_field_element_app >= 0.55 for m in members)
    has_hydro_app = any(m.element == "Hydro" and m.off_field_element_app >= 0.55 for m in members)
    has_electro_app = any(m.element == "Electro" and m.off_field_element_app >= 0.55 for m in members)
    has_dendro_app = any(m.element == "Dendro" and m.off_field_element_app >= 0.55 for m in members)

    fav_count = sum(1 for m in members if states.get(m.id) and states[m.id].weapon_favonius)
    total_particles = sum(m.particles_per_rot for m in members)

    base_ctx: Dict[str, object] = {
        "members": members,
        "states": states,
        "res_atk_pct": res_atk_pct,
        "res_hp_pct": res_hp_pct,
        "res_crit_rate": res_crit_rate,
        "res_em": res_em,
        "res_dmg_pct": res_dmg_pct,
        "set_atk_pct": set_atk_pct,
        "set_dmg_pct": set_dmg_pct,
        "set_em": set_em,
        "set_lunar_dmg_pct": set_lunar_dmg_pct,
        "team_energy_refund": team_energy_refund,
        "res_shred": res_shred,
        "elem_counts": elem_counts,
        "phec_distinct": phec_distinct,
        "hydro_react_elements": hydro_react_elements,
        "nightsoul_count": nightsoul_count,
        "total_nightsoul_spent": total_nightsoul_spent,
        "moonsign_count": moonsign_count,
        "hydro_cryo_only": hydro_cryo_only,
        "pyro_electro_only": pyro_electro_only,
        "has_furina": has_furina,
        "has_hp_drain": has_hp_drain,
        "total_hp_drain": total_hp_drain,
        "total_heal_pct": total_heal_pct,
        "has_team_healer": has_team_healer,
        "has_sustain": has_sustain,
        "has_shield": has_shield,
        "team_ir": team_ir,
        "has_pyro_app": has_pyro_app,
        "has_cryo_aura": has_cryo_app,
        "has_hydro_app": has_hydro_app,
        "has_electro_app": has_electro_app,
        "has_dendro_app": has_dendro_app,
        "fav_count": fav_count,
        "total_particles": total_particles,
    }
    carry = members[0]
    carry_buffs = _resolve_targeted_buffs(carry, members, states, base_ctx)
    base_ctx.update(carry_buffs)
    return base_ctx


def compute_er_requirement(kit: CharacterKit, team_ctx: Dict[str, object]) -> float:
    if kit.burst_cost == 0 or "no_energy" in kit.tags:
        return 1.0
    same_elem = int(team_ctx["elem_counts"].get(kit.element, 1))
    fav_count = int(team_ctx.get("fav_count", 0))
    energy_refund = kit.flat_energy_refund + float(team_ctx.get("team_energy_refund", 0.0))
    refund_factor = max(0.55, 1.0 - (energy_refund / max(40.0, float(kit.burst_cost))) * 0.65)
    er_req = kit.er_base_req * refund_factor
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
    """Simulate rotation DPS across Genshin's 4 real damage pipelines."""
    if "members" in team_ctx and "states" in team_ctx:
        targeted = _resolve_targeted_buffs(kit, team_ctx["members"], team_ctx["states"], team_ctx)
        member_ctx = dict(team_ctx)
        member_ctx.update(targeted)
    else:
        member_ctx = team_ctx

    stats, active_sets = compute_character_stats(kit, state, artifact_sets, member_ctx)
    shred = float(team_ctx["res_shred"].get(kit.element, 0.0))
    res_mult = compute_res_multiplier(0.10, shred)

    er_req = compute_er_requirement(kit, team_ctx)
    er_actual = stats["er"]
    if er_actual >= er_req or kit.burst_cost == 0:
        er_uptime = 1.0
    else:
        shortfall = er_req - er_actual
        burst_dep = max(0.30, kit.dmg_split.get("burst", 0.25))
        er_uptime = max(0.45, 1.0 - shortfall * 1.15 * burst_dep)

    eff_cr = max(0.05, min(1.0, stats["crit_rate"]))
    crit_mult = 1.0 + eff_cr * max(0.5, stats["crit_dmg"])
    c_mult = constellation_bonus(kit.id, state.constellation)

    # =========================================================================
    # PIPELINE 1: DIRECT LUNAR REACTION (Nefer Lunar-Bloom, Flins Lunar-Charged)
    # Exact engine rule: IGNORES enemy DEF, IGNORES generic DMG% (Furina/Goblet),
    # CAN CRIT, scales on Level + EM + explicit Lunar DMG% + Lunar Quills + RES.
    # =========================================================================
    if kit.damage_pipeline == "direct_lunar":
        lv_mult = level_scale_factor(state.level) ** 1.35
        # Nefer scales purely on EM; Flins scales on ATK + EM
        base_scale = (stats["em"] * 2.25) if kit.scaling_stat == "em" else (stats["atk"] * 0.75 + stats["em"] * 1.35)
        eff_mv = kit.rot_mv * talent_scale_factor(state.talent_skill) * c_mult
        lunar_quills = (kit.additive_base_dmg + float(member_ctx.get("team_additive_dmg", 0.0))) * max(6, kit.hits_per_rotation // 2)
        base_lunar = (base_scale * eff_mv * lv_mult + lunar_quills)

        # Only explicit Lunar DMG% + EM Lunar formula apply (generic DMG% = 0%!)
        lunar_mult = 1.0 + em_lunar_bonus(stats["em"]) + stats["lunar_dmg_pct"]
        moonsign_cnt = int(team_ctx.get("moonsign_count", 1))
        has_hydro = bool(team_ctx.get("has_hydro_app"))
        moonsign_mult = (1.35 if moonsign_cnt >= 2 else 0.65) if has_hydro else 0.42
        if kit.primary_reaction == "lunar_bloom" and (team_ctx.get("has_pyro_app") or team_ctx.get("has_electro_app")):
            moonsign_mult *= 0.76
        # NOTE: No DEF multiplier! Direct Lunar reactions completely bypass enemy DEF.
        total_rot_dmg = base_lunar * lunar_mult * moonsign_mult * crit_mult * res_mult * er_uptime
        return total_rot_dmg / max(12.0, rotation_length), stats, er_req, er_uptime, active_sets

    # =========================================================================
    # PIPELINE 2: PURE TRANSFORMATIVE (Kuki Hyperbloom, Sucrose Swirl)
    # Exact engine rule: IGNORES enemy DEF, IGNORES generic DMG%, CANNOT CRIT.
    # =========================================================================
    if kit.damage_pipeline == "transformative":
        lv_mult = level_scale_factor(state.level) ** 1.85
        em_trans = 1.0 + (16.0 * max(0.0, stats["em"])) / (max(0.0, stats["em"]) + 2000.0) + stats["reaction_bonus"]
        base_trans = 1446.85 * lv_mult * kit.hits_per_rotation * (3.0 if kit.primary_reaction == "hyperbloom" else 0.65)
        if kit.primary_reaction == "hyperbloom" and not (team_ctx.get("has_hydro_app") and team_ctx.get("has_dendro_app")):
            base_trans *= 0.20
        total_rot_dmg = base_trans * em_trans * res_mult * er_uptime
        return total_rot_dmg / max(12.0, rotation_length), stats, er_req, er_uptime, active_sets

    # =========================================================================
    # PIPELINES 3 & 4: STANDARD / AMPLIFYING & ADDITIVE QUICKEN
    # =========================================================================
    if kit.scaling_stat == "hp":
        scale_val = stats["hp"] * 0.092
    elif kit.scaling_stat == "def":
        scale_val = stats["def"] * 0.78
    elif kit.scaling_stat == "em":
        scale_val = stats["em"] * 2.15 + stats["atk"] * 0.45
    else:
        scale_val = stats["atk"]

    na_mv = kit.na_combo_mv or kit.rot_mv * kit.dmg_split.get("na", 0.0)
    ca_mv = kit.ca_combo_mv or kit.rot_mv * kit.dmg_split.get("ca", 0.0)
    sk_mv = kit.skill_rot_mv or kit.rot_mv * kit.dmg_split.get("skill", 0.0)
    bu_mv = kit.burst_rot_mv or kit.rot_mv * kit.dmg_split.get("burst", 0.0)

    # Exact Arlecchino Bond of Life exponential decay (130% start, -7.5% per NA hit)
    bol_mult = 1.0
    if kit.id == "arlecchino":
        n_hits = max(12, kit.hits_per_rotation)
        avg_bol = sum(1.30 * (0.925 ** k) for k in range(n_hits)) / n_hits
        bol_mult = 0.78 + 0.36 * avg_bol  # ~1.05 at full 130% rotation

    eff_mv = (
        (na_mv * bol_mult + ca_mv) * talent_scale_factor(state.talent_na)
        + sk_mv * talent_scale_factor(state.talent_skill)
        + bu_mv * talent_scale_factor(state.talent_burst)
    ) * c_mult

    # Additive Quicken flat base DMG (Spread/Aggravate) goes BEFORE DMG% * Crit * DEF * RES
    quicken_add = 0.0
    if kit.damage_pipeline == "additive_quicken" and (
        (kit.element == "Electro" and team_ctx.get("has_dendro_app"))
        or (kit.element == "Dendro" and team_ctx.get("has_electro_app"))
    ):
        q_coeff = 1.25 if kit.element == "Dendro" else 1.15
        quicken_add = 1446.85 * level_scale_factor(state.level) * q_coeff * (1.0 + em_quicken_bonus(stats["em"])) * (kit.hits_per_rotation * kit.icd_reactable_ratio)

    add_dmg = (kit.additive_base_dmg + float(member_ctx.get("team_additive_dmg", 0.0))) * max(6, kit.hits_per_rotation // 2) + quicken_add
    base_rot_dmg = scale_val * eff_mv + add_dmg

    # Mavuika exact Fighting Spirit (0-200) from Nightsoul Points Spent -> Burst & decaying A4 (+40% -> 0% over 20s)
    mavuika_a4_avg_dmg = 0.0
    mavuika_fs_mult = 1.0
    if kit.id == "mavuika":
        fs = min(200.0, float(team_ctx.get("total_nightsoul_spent", 80.0)) + 14.0)
        fs_ratio = fs / 200.0
        # A4 Kiongozi decays linearly from 0.40 * fs_ratio over 20s (avg ~0.28 during 7s burst window)
        mavuika_a4_avg_dmg = 0.28 * fs_ratio
        # Burst + CA Fighting Spirit scaling scales sharply with FS (200 FS = 1.15x, 150 FS = 0.89x, 100 FS = 0.66x)
        mavuika_fs_mult = 0.45 + 0.70 * (fs_ratio ** 1.25)

    weighted_dmg = (
        stats["dmg_pct"]
        + mavuika_a4_avg_dmg
        + kit.dmg_split.get("na", 0.0) * stats["na_dmg_pct"]
        + kit.dmg_split.get("ca", 0.0) * stats["ca_dmg_pct"]
        + kit.dmg_split.get("skill", 0.0) * stats["skill_dmg_pct"]
        + kit.dmg_split.get("burst", 0.0) * stats["burst_dmg_pct"]
    )
    dmg_mult = 1.0 + max(0.0, weighted_dmg)

    # Amplifying Reactions + real aura interference rules
    react_mult = 1.0
    r_ratio = kit.icd_reactable_ratio
    if kit.element == "Pyro" and team_ctx.get("has_cryo_aura") and r_ratio > 0:
        eff_r = r_ratio * (0.45 if team_ctx.get("has_dendro_app") else 1.0)
        amp = 2.0 * (1.0 + em_amp_bonus(stats["em"]) + stats["reaction_bonus"])
        react_mult = (1.0 - eff_r) + eff_r * amp
    elif kit.element == "Pyro" and team_ctx.get("has_hydro_app") and r_ratio > 0:
        eff_r = r_ratio * (0.50 if team_ctx.get("has_dendro_app") else 1.0)
        amp = 1.5 * (1.0 + em_amp_bonus(stats["em"]) + stats["reaction_bonus"])
        react_mult = (1.0 - eff_r) + eff_r * amp
    elif kit.element == "Hydro" and kit.primary_reaction == "vaporize" and team_ctx.get("has_pyro_app") and r_ratio > 0:
        # Mualani: a second off-field Hydro applier steals her Pyro aura!
        extra_hydro = int(team_ctx["elem_counts"].get("Hydro", 1)) > 1
        eff_r = r_ratio * (0.50 if extra_hydro else 1.0)
        amp = 2.0 * (1.0 + em_amp_bonus(stats["em"]) + stats["reaction_bonus"])
        react_mult = (1.0 - eff_r) + eff_r * amp
    elif kit.element == "Cryo" and kit.primary_reaction == "melt" and team_ctx.get("has_pyro_app") and r_ratio > 0:
        amp = 1.5 * (1.0 + em_amp_bonus(stats["em"]) + stats["reaction_bonus"])
        react_mult = (1.0 - r_ratio) + r_ratio * amp

    # Independent Multiplicative Kit Buckets (Skirk Death's Crossing, Neuvillette Draconic Glories, etc.)
    special_mult = mavuika_fs_mult
    if kit.id == "skirk":
        hc_allies = sum(1 for m in team_ctx.get("members", []) if m.id != "skirk" and m.element in ("Hydro", "Cryo"))
        # Exact Death's Crossing multiplicative bucket: 110% / 120% / 170% (NA) & 105% / 115% / 160% (Burst)
        dc_na = {0: 1.0, 1: 1.10, 2: 1.20, 3: 1.70}.get(min(hc_allies, 3), 1.0)
        dc_q = {0: 1.0, 1: 1.05, 2: 1.15, 3: 1.60}.get(min(hc_allies, 3), 1.0)
        special_mult *= (0.78 * dc_na + 0.22 * dc_q)
    elif kit.id == "neuvillette":
        # Exact Draconic Glories multiplicative CA bucket: 110% / 125% / 160%
        dg_stacks = min(3, int(team_ctx.get("hydro_react_elements", 0)) + (1 if state.constellation >= 1 else 0))
        special_mult *= {0: 1.0, 1: 1.10, 2: 1.25, 3: 1.60}.get(dg_stacks, 1.0)
    elif kit.team_restriction == "phec_3_distinct":
        phec = int(team_ctx.get("phec_distinct", 1))
        special_mult *= {1: 0.76, 2: 0.92, 3: 1.12, 4: 1.15}.get(min(phec, 4), 1.0)
    elif kit.team_restriction == "burning_required":
        special_mult *= 1.18 if team_ctx.get("has_pyro_app") else 0.62
    if kit.id == "emilie":
        special_mult *= 1.32 if team_ctx.get("has_pyro_app") else 0.55

    # Arlecchino + Furina anti-synergy (stuck at 50% HP, cannot be healed externally)
    if not kit.can_be_healed_externally and team_ctx.get("has_furina"):
        special_mult *= 0.80
    elif not kit.can_be_healed_externally and team_ctx.get("has_shield"):
        special_mult *= 1.05
    elif kit.role == "main_dps" and kit.interruption_res < 0.4 and float(team_ctx.get("team_ir", 0.2)) >= 0.75:
        special_mult *= 1.03

    def_mult = compute_def_multiplier(
        state.level,
        enemy_level=95,
        def_shred=float(member_ctx.get("team_def_shred", 0.0)),
        def_ignore=kit.def_ignore,
    )

    total_rot_dmg = (
        base_rot_dmg
        * special_mult
        * dmg_mult
        * crit_mult
        * react_mult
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
    base_dps, _, _, _, _ = simulate_character_rotation_dps(
        kit, state, artifact_sets, team_ctx, rotation_length=rotation_length
    )
    if base_dps <= 0:
        return {k: 0.0 for k in AVG_SUBSTAT_ROLLS}

    gains: Dict[str, float] = {}
    for stat_name, roll_val in AVG_SUBSTAT_ROLLS.items():
        probe = Artifact(
            id="_probe", set_key="", slot="_probe", main_stat="", main_value=0.0,
            substats={stat_name: roll_val},
        )
        probe_state = UserCharacterState(
            char_id=state.char_id, level=state.level, constellation=state.constellation,
            talent_na=state.talent_na, talent_skill=state.talent_skill, talent_burst=state.talent_burst,
            weapon_name=state.weapon_name, weapon_base_atk=state.weapon_base_atk,
            weapon_substat=state.weapon_substat, weapon_subvalue=state.weapon_subvalue,
            weapon_dmg_bonus=state.weapon_dmg_bonus, weapon_favonius=state.weapon_favonius,
            artifacts=list(state.artifacts) + [probe],
        )
        new_dps, _, _, _, _ = simulate_character_rotation_dps(
            kit, probe_state, artifact_sets, team_ctx, rotation_length=rotation_length
        )
        gains[stat_name] = round(((new_dps - base_dps) / base_dps) * 100.0, 3)
    return gains
