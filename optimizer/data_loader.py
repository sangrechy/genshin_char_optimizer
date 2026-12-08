"""Data loader for 60 characters (64 mechanics params each), artifacts, curated & player teams."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from .models import Artifact, CharacterKit, TeamComp, UserCharacterState

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
PLAYER_TEAMS_PATH = DATA_DIR / "player_teams.json"


def load_characters(path: Optional[Path] = None) -> Dict[str, CharacterKit]:
    """Load 60-character 64-parameter mechanics database from JSON."""
    file_path = path or (DATA_DIR / "characters.json")
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    kits: Dict[str, CharacterKit] = {}
    for cid, cfg in raw.items():
        kits[cid] = CharacterKit(
            id=cfg["id"],
            name=cfg["name"],
            enka_id=int(cfg.get("enka_id", 0)),
            element=cfg["element"],
            weapon=cfg["weapon"],
            rarity=int(cfg.get("rarity", 5)),
            role=cfg["role"],
            scaling_stat=cfg["scaling_stat"],
            base_hp=float(cfg["base_hp"]),
            base_atk=float(cfg["base_atk"]),
            base_def=float(cfg["base_def"]),
            ascension_stat=cfg["ascension_stat"],
            ascension_value=float(cfg["ascension_value"]),
            field_time=float(cfg["field_time"]),
            skill_cd=float(cfg["skill_cd"]),
            skill_duration=float(cfg["skill_duration"]),
            burst_cd=float(cfg["burst_cd"]),
            burst_duration=float(cfg["burst_duration"]),
            burst_cost=int(cfg["burst_cost"]),
            particles_per_rot=float(cfg["particles_per_rot"]),
            er_base_req=float(cfg["er_base_req"]),
            dmg_split=dict(cfg["dmg_split"]),
            rot_mv=float(cfg["rot_mv"]),
            icd_reactable_ratio=float(cfg["icd_reactable_ratio"]),
            primary_reaction=cfg["primary_reaction"],
            snapshots_buffs=bool(cfg.get("snapshots_buffs", False)),
            team_atk_pct=float(cfg.get("team_atk_pct", 0.0)),
            team_flat_atk=float(cfg.get("team_flat_atk", 0.0)),
            team_dmg_pct=float(cfg.get("team_dmg_pct", 0.0)),
            team_em=float(cfg.get("team_em", 0.0)),
            team_crit_rate=float(cfg.get("team_crit_rate", 0.0)),
            team_crit_dmg=float(cfg.get("team_crit_dmg", 0.0)),
            res_shred=dict(cfg.get("res_shred", {})),
            provides_sustain=cfg.get("provides_sustain", "none"),
            off_field_element_app=float(cfg.get("off_field_element_app", 0.0)),
            tags=list(cfg.get("tags", [])),
            recommended_sets=list(cfg.get("recommended_sets", [])),
            wiki_summary=cfg.get("wiki_summary", ""),
            # 32 detailed combat mechanics parameters
            elemental_gauge_units=float(cfg.get("elemental_gauge_units", 1.0)),
            icd_hits=int(cfg.get("icd_hits", 3)),
            icd_seconds=float(cfg.get("icd_seconds", 2.5)),
            hits_per_rotation=int(cfg.get("hits_per_rotation", 16)),
            aura_consumption_rate=float(cfg.get("aura_consumption_rate", 0.4)),
            na_combo_mv=float(cfg.get("na_combo_mv", 0.0)),
            ca_combo_mv=float(cfg.get("ca_combo_mv", 0.0)),
            skill_rot_mv=float(cfg.get("skill_rot_mv", 0.0)),
            burst_rot_mv=float(cfg.get("burst_rot_mv", 0.0)),
            additive_base_dmg=float(cfg.get("additive_base_dmg", 0.0)),
            def_shred=float(cfg.get("def_shred", 0.0)),
            def_ignore=float(cfg.get("def_ignore", 0.0)),
            buff_uptime=float(cfg.get("buff_uptime", 0.85)),
            off_field_uptime=float(cfg.get("off_field_uptime", 0.5)),
            swap_cast_time=float(cfg.get("swap_cast_time", 2.0)),
            keeps_infusion_on_swap=bool(cfg.get("keeps_infusion_on_swap", False)),
            can_be_healed_externally=bool(cfg.get("can_be_healed_externally", True)),
            particle_generation_type=str(cfg.get("particle_generation_type", "frontloaded")),
            flat_energy_refund=float(cfg.get("flat_energy_refund", 0.0)),
            team_energy_refund=float(cfg.get("team_energy_refund", 0.0)),
            special_resource_name=str(cfg.get("special_resource_name", "None")),
            special_resource_max=float(cfg.get("special_resource_max", 0.0)),
            interruption_res=float(cfg.get("interruption_res", 0.2)),
            hp_drain_per_rot=float(cfg.get("hp_drain_per_rot", 0.0)),
            heal_per_rot_pct=float(cfg.get("heal_per_rot_pct", 0.0)),
            shield_strength_hp_ratio=float(cfg.get("shield_strength_hp_ratio", 0.0)),
            innate_dmg_bonus=float(cfg.get("innate_dmg_bonus", 0.0)),
            innate_crit_rate=float(cfg.get("innate_crit_rate", 0.0)),
            innate_crit_dmg=float(cfg.get("innate_crit_dmg", 0.0)),
            reaction_dmg_bonus=float(cfg.get("reaction_dmg_bonus", 0.0)),
            aoe_radius_rating=float(cfg.get("aoe_radius_rating", 0.7)),
            team_restriction=str(cfg.get("team_restriction", "none")),
            damage_pipeline=str(cfg.get("damage_pipeline", "standard")),
            nightsoul_spent_per_rot=float(cfg.get("nightsoul_spent_per_rot", 0.0)),
        )
    return kits


def load_artifact_sets(path: Optional[Path] = None) -> Dict[str, dict]:
    """Load artifact set definitions from JSON."""
    file_path = path or (DATA_DIR / "artifacts.json")
    return json.loads(file_path.read_text(encoding="utf-8"))


def load_teams(path: Optional[Path] = None) -> List[TeamComp]:
    """Load curated net-recommended team compositions from JSON."""
    file_path = path or (DATA_DIR / "teams.json")
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    return [
        TeamComp(
            id=t["id"],
            name=t["name"],
            carry_id=t["carry_id"],
            members=list(t["members"]),
            archetype=t["archetype"],
            rotation_length=float(t.get("rotation_length", 20.0)),
            notes=t.get("notes", ""),
            recommended_artifact_sets=dict(t.get("recommended_artifact_sets", {})),
        )
        for t in raw
    ]


def load_player_teams(path: Optional[Path] = None) -> List[TeamComp]:
    """Load player-recommended custom teams saved by the user."""
    file_path = path or PLAYER_TEAMS_PATH
    if not file_path.exists():
        return []
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    return [
        TeamComp(
            id=t["id"],
            name=t["name"],
            carry_id=t["carry_id"],
            members=list(t["members"]),
            archetype=t.get("archetype", "Player Custom"),
            rotation_length=float(t.get("rotation_length", 20.0)),
            notes=t.get("notes", "Player-recommended custom team."),
            recommended_artifact_sets=dict(t.get("recommended_artifact_sets", {})),
        )
        for t in raw
    ]


def save_player_team(team: TeamComp, path: Optional[Path] = None) -> List[TeamComp]:
    """Append or update a player-recommended team in player_teams.json."""
    file_path = path or PLAYER_TEAMS_PATH
    existing = [t for t in load_player_teams(file_path) if t.id != team.id]
    existing.append(team)
    file_path.write_text(json.dumps([asdict(t) for t in existing], indent=2), encoding="utf-8")
    return existing


def build_enka_id_map(kits: Dict[str, CharacterKit]) -> Dict[int, str]:
    """Return mapping of Enka avatarId -> local character id."""
    return {kit.enka_id: cid for cid, kit in kits.items() if kit.enka_id}


def make_baseline_build(
    kit: CharacterKit,
    set_key: Optional[str] = None,
    level: int = 90,
    constellation: int = 0,
    talent_level: int = 9,
) -> UserCharacterState:
    """Create a KQM-standard baseline build for a character (20-substat standard)."""
    chosen_set = set_key or (kit.recommended_sets[0] if kit.recommended_sets else "gilded_dreams")

    if kit.er_base_req >= 1.75 and kit.role != "main_dps":
        sands_stat, sands_val = "er", 0.518
    elif kit.scaling_stat == "hp":
        sands_stat, sands_val = "hp_pct", 0.466
    elif kit.scaling_stat == "def":
        sands_stat, sands_val = "def_pct", 0.583
    elif kit.scaling_stat == "em":
        sands_stat, sands_val = "em", 187.0
    else:
        sands_stat, sands_val = "atk_pct", 0.466

    elem_key = f"{kit.element.lower()}_dmg_pct"
    if kit.scaling_stat == "em" and kit.primary_reaction in ("lunar_bloom", "swirl", "hyperbloom"):
        goblet_stat, goblet_val = "em", 187.0
    elif kit.role == "sustain":
        goblet_stat, goblet_val = ("hp_pct", 0.466) if kit.scaling_stat == "hp" else ("atk_pct", 0.466)
    else:
        goblet_stat, goblet_val = elem_key, 0.466

    if kit.role in ("main_dps", "sub_dps"):
        circlet_stat, circlet_val = ("crit_rate", 0.311) if kit.ascension_stat == "crit_dmg" else ("crit_dmg", 0.622)
    elif kit.scaling_stat == "em":
        circlet_stat, circlet_val = "em", 187.0
    elif kit.scaling_stat == "def":
        circlet_stat, circlet_val = "def_pct", 0.583
    else:
        circlet_stat, circlet_val = "hp_pct", 0.466

    is_dps = kit.role in ("main_dps", "sub_dps")
    base_subs = (
        {"crit_rate": 0.066, "crit_dmg": 0.14, "atk_pct": 0.05, "em": 20.0, "er": 0.055}
        if is_dps
        else {"er": 0.11, "hp_pct": 0.05, "atk_pct": 0.05, "em": 23.0, "crit_rate": 0.033}
    )

    slots = [
        ("flower", "flat_hp", 4780.0),
        ("plume", "flat_atk", 311.0),
        ("sands", sands_stat, sands_val),
        ("goblet", goblet_stat, goblet_val),
        ("circlet", circlet_stat, circlet_val),
    ]
    artifacts = [
        Artifact(
            id=f"base_{kit.id}_{slot}",
            set_key=chosen_set,
            slot=slot,
            level=20,
            rarity=5,
            main_stat=mstat,
            main_value=mval,
            substats=dict(base_subs),
            owner=kit.id,
        )
        for slot, mstat, mval in slots
    ]

    weapon_sub = "crit_rate" if is_dps else "er"
    weapon_val = 0.221 if is_dps else 0.459
    return UserCharacterState(
        char_id=kit.id,
        level=level,
        constellation=constellation,
        talent_na=talent_level,
        talent_skill=talent_level,
        talent_burst=talent_level,
        weapon_name="Baseline 5-Star" if kit.rarity == 5 and is_dps else "Favonius / 4-Star Support",
        weapon_base_atk=608.0 if (kit.rarity == 5 and is_dps) else 510.0,
        weapon_substat=weapon_sub,
        weapon_subvalue=weapon_val,
        weapon_dmg_bonus=0.24 if is_dps else 0.0,
        weapon_favonius=(not is_dps),
        artifacts=artifacts,
    )
