"""Core data models for 64-parameter character mechanics, user builds, artifacts, and teams."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class CharacterKit:
    """Comprehensive 64-parameter representation of a character's combat & rotation mechanics."""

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
    field_time: float
    skill_cd: float
    skill_duration: float
    burst_cd: float
    burst_duration: float
    burst_cost: int
    particles_per_rot: float
    er_base_req: float
    # Damage profile & motion values
    dmg_split: Dict[str, float]
    rot_mv: float
    icd_reactable_ratio: float
    primary_reaction: str
    snapshots_buffs: bool = False
    # Team buffs & utility provided
    team_atk_pct: float = 0.0
    team_flat_atk: float = 0.0
    team_dmg_pct: float = 0.0
    team_em: float = 0.0
    team_crit_rate: float = 0.0
    team_crit_dmg: float = 0.0
    res_shred: Dict[str, float] = field(default_factory=dict)
    provides_sustain: str = "none"
    off_field_element_app: float = 0.0
    # Tags & sets
    tags: List[str] = field(default_factory=list)
    recommended_sets: List[str] = field(default_factory=list)
    wiki_summary: str = ""
    # --- Detailed Combat Mechanics Parameters (32 additional simulation-active fields) ---
    elemental_gauge_units: float = 1.0
    icd_hits: int = 3
    icd_seconds: float = 2.5
    hits_per_rotation: int = 16
    aura_consumption_rate: float = 0.4
    na_combo_mv: float = 0.0
    ca_combo_mv: float = 0.0
    skill_rot_mv: float = 0.0
    burst_rot_mv: float = 0.0
    additive_base_dmg: float = 0.0
    def_shred: float = 0.0
    def_ignore: float = 0.0
    buff_uptime: float = 0.85
    off_field_uptime: float = 0.5
    swap_cast_time: float = 2.0
    keeps_infusion_on_swap: bool = False
    can_be_healed_externally: bool = True
    particle_generation_type: str = "frontloaded"
    flat_energy_refund: float = 0.0
    team_energy_refund: float = 0.0
    special_resource_name: str = "None"
    special_resource_max: float = 0.0
    interruption_res: float = 0.2
    hp_drain_per_rot: float = 0.0
    heal_per_rot_pct: float = 0.0
    shield_strength_hp_ratio: float = 0.0
    innate_dmg_bonus: float = 0.0
    innate_crit_rate: float = 0.0
    innate_crit_dmg: float = 0.0
    reaction_dmg_bonus: float = 0.0
    aoe_radius_rating: float = 0.7
    team_restriction: str = "none"
    damage_pipeline: str = "standard"  # standard, direct_lunar, additive_quicken, transformative
    nightsoul_spent_per_rot: float = 0.0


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
    substats: Dict[str, float] = field(default_factory=dict)
    owner: Optional[str] = None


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
    members: List[str]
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
    substat_marginal_gains: Dict[str, float]
    ml_stat_weights: Dict[str, float]
    weakest_slot: Optional[str] = None
    set_bonus_active: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
