"""Core data models for character mechanics, user builds, artifacts, and teams."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class CharacterKit:
    """Structured representation of a character's combat & rotation mechanics."""

    id: str
    name: str
    enka_id: int
    element: str  # Pyro, Hydro, Cryo, Electro, Dendro, Anemo, Geo
    weapon: str  # Sword, Claymore, Polearm, Bow, Catalyst
    rarity: int
    role: str  # main_dps, sub_dps, support, sustain
    scaling_stat: str  # atk, hp, def, em
    # Base stats at Level 90
    base_hp: float
    base_atk: float
    base_def: float
    ascension_stat: str
    ascension_value: float
    # Rotation & timing mechanics
    field_time: float  # seconds spent on-field per rotation
    skill_cd: float
    skill_duration: float
    burst_cd: float
    burst_duration: float
    burst_cost: int  # 0 for special-resource bursts (Mavuika Fighting Spirit, Skirk Serpent's Subtlety)
    particles_per_rot: float
    er_base_req: float  # baseline ER% (e.g., 1.0 = 100%, 1.6 = 160%)
    # Damage profile (sums to ~1.0 for damage dealers)
    dmg_split: Dict[str, float]  # {"na": 0.0, "ca": 0.0, "skill": 0.0, "burst": 0.0, "reaction": 0.0}
    rot_mv: float  # effective rotation motion value (% of scaling stat over full rotation)
    icd_reactable_ratio: float  # fraction of damage eligible for amplifying/lunar reactions
    primary_reaction: str  # melt, vaporize, freeze, lunar_bloom, overload, mono, hyperbloom, swirl, none
    snapshots_buffs: bool = False
    # Team buffs & utility provided
    team_atk_pct: float = 0.0
    team_flat_atk: float = 0.0
    team_dmg_pct: float = 0.0
    team_em: float = 0.0
    team_crit_rate: float = 0.0
    team_crit_dmg: float = 0.0
    res_shred: Dict[str, float] = field(default_factory=dict)  # element -> shred (e.g. {"Pyro": 0.36})
    provides_sustain: str = "none"  # none, heal, shield, heal_team, dmg_reduction
    off_field_element_app: float = 0.0  # 0.0 to 1.0 reliability
    # Special mechanics & archetype tags
    tags: List[str] = field(default_factory=list)
    recommended_sets: List[str] = field(default_factory=list)
    wiki_summary: str = ""


@dataclass
class Artifact:
    """Single equipped or inventory Genshin artifact."""

    id: str
    set_key: str
    slot: str  # flower, plume, sands, goblet, circlet
    level: int = 20
    rarity: int = 5
    main_stat: str = "flat_hp"
    main_value: float = 4780.0
    substats: Dict[str, float] = field(default_factory=dict)  # e.g. {"crit_rate": 0.078, "crit_dmg": 0.21, "atk_pct": 0.099}
    owner: Optional[str] = None  # character id currently equipping it, or None if in bag


@dataclass
class UserCharacterState:
    """Personalized character build state (from Enka.Network or local roster JSON)."""

    char_id: str
    level: int = 90
    constellation: int = 0
    talent_na: int = 9
    talent_skill: int = 9
    talent_burst: int = 9
    weapon_name: str = "Signature/5-Star Baseline"
    weapon_base_atk: float = 565.0
    weapon_substat: str = "crit_rate"
    weapon_subvalue: float = 0.221
    weapon_dmg_bonus: float = 0.24
    weapon_favonius: bool = False
    artifacts: List[Artifact] = field(default_factory=list)
    # Optional direct stat snapshot from Enka fightPropMap
    total_hp: Optional[float] = None
    total_atk: Optional[float] = None
    total_def: Optional[float] = None
    total_em: Optional[float] = None
    crit_rate: Optional[float] = None
    crit_dmg: Optional[float] = None
    er: Optional[float] = None
    elem_dmg_bonus: Optional[float] = None


@dataclass
class TeamComp:
    """A 4-character team composition."""

    id: str
    name: str
    carry_id: str
    members: List[str]  # 4 character ids, carry first
    archetype: str
    rotation_length: float = 20.0
    notes: str = ""
    recommended_artifact_sets: Dict[str, str] = field(default_factory=dict)


@dataclass
class BuildAnalysis:
    """Output of single-character or team-context build optimization."""

    char_id: str
    char_name: str
    estimated_rot_dps: float
    ml_predicted_dps: float
    er_actual: float
    er_required: float
    er_uptime_factor: float
    effective_stats: Dict[str, float]
    substat_marginal_gains: Dict[str, float]  # % DPS gain per average substat roll
    ml_stat_weights: Dict[str, float]  # normalized 0-1 importance predicted by pre-trained MLP
    weakest_slot: Optional[str] = None
    set_bonus_active: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
