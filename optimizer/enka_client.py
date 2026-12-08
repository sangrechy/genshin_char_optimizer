"""Enka.Network live API client and GOOD (Genshin Optimizer Object Description) parser."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from .data_loader import build_enka_id_map
from .models import Artifact, CharacterKit, UserCharacterState

ENKA_API_URL = "https://enka.network/api/uid/{uid}/"
USER_AGENT = "genshin_char_optimizer/1.0 (+https://github.com/sangrechy/genshin_char_optimizer)"

# Enka appendPropId / mainPropId -> internal stat keys
ENKA_PROP_MAP: Dict[str, Tuple[str, float]] = {
    "FIGHT_PROP_HP": ("flat_hp", 1.0),
    "FIGHT_PROP_HP_PERCENT": ("hp_pct", 0.01),
    "FIGHT_PROP_ATTACK": ("flat_atk", 1.0),
    "FIGHT_PROP_ATTACK_PERCENT": ("atk_pct", 0.01),
    "FIGHT_PROP_DEFENSE": ("flat_def", 1.0),
    "FIGHT_PROP_DEFENSE_PERCENT": ("def_pct", 0.01),
    "FIGHT_PROP_CRITICAL": ("crit_rate", 0.01),
    "FIGHT_PROP_CRITICAL_HURT": ("crit_dmg", 0.01),
    "FIGHT_PROP_CHARGE_EFFICIENCY": ("er", 0.01),
    "FIGHT_PROP_ELEMENT_MASTERY": ("em", 1.0),
    "FIGHT_PROP_FIRE_ADD_HURT": ("pyro_dmg_pct", 0.01),
    "FIGHT_PROP_WATER_ADD_HURT": ("hydro_dmg_pct", 0.01),
    "FIGHT_PROP_ICE_ADD_HURT": ("cryo_dmg_pct", 0.01),
    "FIGHT_PROP_ELEC_ADD_HURT": ("electro_dmg_pct", 0.01),
    "FIGHT_PROP_GRASS_ADD_HURT": ("dendro_dmg_pct", 0.01),
    "FIGHT_PROP_WIND_ADD_HURT": ("anemo_dmg_pct", 0.01),
    "FIGHT_PROP_ROCK_ADD_HURT": ("geo_dmg_pct", 0.01),
    "FIGHT_PROP_HEAL_ADD": ("healing_bonus", 0.01),
}

ENKA_SLOT_MAP: Dict[str, str] = {
    "EQUIP_BRACER": "flower",
    "EQUIP_NECKLACE": "plume",
    "EQUIP_SHOES": "sands",
    "EQUIP_RING": "goblet",
    "EQUIP_DRESS": "circlet",
}

GOOD_STAT_MAP: Dict[str, Tuple[str, float]] = {
    "hp": ("flat_hp", 1.0),
    "hp_": ("hp_pct", 0.01),
    "atk": ("flat_atk", 1.0),
    "atk_": ("atk_pct", 0.01),
    "def": ("flat_def", 1.0),
    "def_": ("def_pct", 0.01),
    "critRate_": ("crit_rate", 0.01),
    "critDMG_": ("crit_dmg", 0.01),
    "enerRech_": ("er", 0.01),
    "eleMas": ("em", 1.0),
    "pyro_dmg_": ("pyro_dmg_pct", 0.01),
    "hydro_dmg_": ("hydro_dmg_pct", 0.01),
    "cryo_dmg_": ("cryo_dmg_pct", 0.01),
    "electro_dmg_": ("electro_dmg_pct", 0.01),
    "dendro_dmg_": ("dendro_dmg_pct", 0.01),
    "anemo_dmg_": ("anemo_dmg_pct", 0.01),
    "geo_dmg_": ("geo_dmg_pct", 0.01),
    "heal_": ("healing_bonus", 0.01),
}


def fetch_enka_profile(uid: str | int, timeout: int = 15) -> dict:
    """Fetch raw player showcase JSON from Enka.Network API."""
    url = ENKA_API_URL.format(uid=str(uid).strip())
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def parse_enka_profile(
    raw: dict,
    kits: Dict[str, CharacterKit],
) -> Tuple[str, Dict[str, UserCharacterState], List[Artifact]]:
    """Parse Enka.Network JSON into UserCharacterStates and equipped Artifact pool."""
    nickname = raw.get("playerInfo", {}).get("nickname", "Traveler")
    id_map = build_enka_id_map(kits)
    states: Dict[str, UserCharacterState] = {}
    all_artifacts: List[Artifact] = []

    for avatar in raw.get("avatarInfoList", []):
        enka_id = int(avatar.get("avatarId", 0))
        cid = id_map.get(enka_id)
        if not cid:
            continue

        prop_map = avatar.get("propMap", {})
        level = int(prop_map.get("4001", {}).get("val", 90))
        constellation = len(avatar.get("talentIdList", []))
        skill_levels = list(avatar.get("skillLevelMap", {}).values())
        t_na = int(skill_levels[0]) if len(skill_levels) > 0 else 9
        t_sk = int(skill_levels[1]) if len(skill_levels) > 1 else 9
        t_bu = int(skill_levels[2]) if len(skill_levels) > 2 else 9

        weapon_base_atk = 565.0
        weapon_sub = "crit_rate"
        weapon_subval = 0.0
        weapon_name = "Equipped Weapon"
        char_arts: List[Artifact] = []

        for idx, eq in enumerate(avatar.get("equipList", [])):
            flat = eq.get("flat", {})
            item_type = flat.get("itemType")
            if item_type == "ITEM_WEAPON":
                weapon_name = str(flat.get("nameTextMapHash", "Equipped Weapon"))
                for ws in flat.get("weaponStats", []):
                    ap = ws.get("appendPropId")
                    val = float(ws.get("statValue", 0.0))
                    if ap == "FIGHT_PROP_BASE_ATTACK":
                        weapon_base_atk = val
                    elif ap in ENKA_PROP_MAP:
                        weapon_sub, scale = ENKA_PROP_MAP[ap]
                        weapon_subval = val * scale
            elif item_type == "ITEM_RELIQUARY":
                slot = ENKA_SLOT_MAP.get(flat.get("equipType", ""), "flower")
                mstat_raw = flat.get("reliquaryMainstat", {})
                mp_id = mstat_raw.get("mainPropId", "")
                m_key, m_scale = ENKA_PROP_MAP.get(mp_id, ("flat_hp", 1.0))
                m_val = float(mstat_raw.get("statValue", 0.0)) * m_scale
                subs: Dict[str, float] = {}
                for sub in flat.get("reliquarySubstats", []):
                    sp_id = sub.get("appendPropId", "")
                    if sp_id in ENKA_PROP_MAP:
                        sk, sscale = ENKA_PROP_MAP[sp_id]
                        subs[sk] = subs.get(sk, 0.0) + float(sub.get("statValue", 0.0)) * sscale
                set_key = _normalize_set_key(str(flat.get("setNameTextMapHash", "unknown")))
                art = Artifact(
                    id=f"enka_{cid}_{slot}_{idx}",
                    set_key=set_key,
                    slot=slot,
                    level=int(eq.get("reliquary", {}).get("level", 21)) - 1,
                    rarity=int(flat.get("rankLevel", 5)),
                    main_stat=m_key,
                    main_value=m_val,
                    substats=subs,
                    owner=cid,
                )
                char_arts.append(art)
                all_artifacts.append(art)

        fp = avatar.get("fightPropMap", {})
        elem_props = [float(fp.get(str(code), 0.0)) for code in (40, 41, 42, 43, 44, 45, 46)]
        states[cid] = UserCharacterState(
            char_id=cid,
            level=level,
            constellation=constellation,
            talent_na=t_na,
            talent_skill=t_sk,
            talent_burst=t_bu,
            weapon_name=weapon_name,
            weapon_base_atk=weapon_base_atk,
            weapon_substat=weapon_sub,
            weapon_subvalue=weapon_subval,
            weapon_favonius="favonius" in weapon_name.lower(),
            artifacts=char_arts,
            total_hp=float(fp.get("2000", 0.0)) or None,
            total_atk=float(fp.get("2001", 0.0)) or None,
            total_def=float(fp.get("2002", 0.0)) or None,
            total_em=float(fp.get("28", 0.0)) or None,
            crit_rate=float(fp.get("20", 0.0)) or None,
            crit_dmg=float(fp.get("22", 0.0)) or None,
            er=float(fp.get("23", 1.0)) or None,
            elem_dmg_bonus=max(elem_props) if elem_props else 0.0,
        )

    return nickname, states, all_artifacts


def load_roster_file(
    path: Path,
    kits: Dict[str, CharacterKit],
) -> Tuple[Dict[str, UserCharacterState], List[Artifact]]:
    """Load either a local custom roster JSON or a standard GOOD v2/v3 export JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("format") == "GOOD":
        return _parse_good_json(raw, kits)
    return _parse_custom_roster_json(raw, kits)


def _parse_good_json(
    raw: dict,
    kits: Dict[str, CharacterKit],
) -> Tuple[Dict[str, UserCharacterState], List[Artifact]]:
    """Parse Genshin Optimizer Object Description (GOOD) JSON."""
    name_to_id = {k.name.lower().replace(" ", ""): cid for cid, k in kits.items()}
    for cid in kits:
        name_to_id[cid.lower()] = cid

    artifacts: List[Artifact] = []
    arts_by_owner: Dict[str, List[Artifact]] = {}

    for idx, a in enumerate(raw.get("artifacts", [])):
        owner_raw = str(a.get("location", "")).lower().replace(" ", "")
        owner = name_to_id.get(owner_raw)
        m_key, m_scale = GOOD_STAT_MAP.get(a.get("mainStatKey", ""), ("flat_hp", 1.0))
        # GOOD stores main stat keys without values; derive standard Lv20 5* main stat value
        m_val = _default_main_stat_value(m_key, int(a.get("level", 20)))
        subs: Dict[str, float] = {}
        for sub in a.get("substats", []):
            sk_raw = sub.get("key", "")
            if sk_raw in GOOD_STAT_MAP:
                sk, sc = GOOD_STAT_MAP[sk_raw]
                subs[sk] = subs.get(sk, 0.0) + float(sub.get("value", 0.0)) * sc
        art = Artifact(
            id=str(a.get("id", f"good_{idx}")),
            set_key=_normalize_set_key(str(a.get("setKey", "unknown"))),
            slot=str(a.get("slotKey", "flower")).lower(),
            level=int(a.get("level", 20)),
            rarity=int(a.get("rarity", 5)),
            main_stat=m_key,
            main_value=m_val,
            substats=subs,
            owner=owner,
        )
        artifacts.append(art)
        if owner:
            arts_by_owner.setdefault(owner, []).append(art)

    states: Dict[str, UserCharacterState] = {}
    for ch in raw.get("characters", []):
        key = str(ch.get("key", "")).lower().replace(" ", "")
        cid = name_to_id.get(key)
        if not cid:
            continue
        tal = ch.get("talent", {})
        states[cid] = UserCharacterState(
            char_id=cid,
            level=int(ch.get("level", 90)),
            constellation=int(ch.get("constellation", 0)),
            talent_na=int(tal.get("auto", 9)),
            talent_skill=int(tal.get("skill", 9)),
            talent_burst=int(tal.get("burst", 9)),
            artifacts=arts_by_owner.get(cid, []),
        )
    return states, artifacts


def _parse_custom_roster_json(
    raw: dict,
    kits: Dict[str, CharacterKit],
) -> Tuple[Dict[str, UserCharacterState], List[Artifact]]:
    """Parse this project's clean roster + artifact bag JSON format."""
    artifacts: List[Artifact] = []
    arts_by_owner: Dict[str, List[Artifact]] = {}

    for a in raw.get("artifacts", []):
        art = Artifact(
            id=str(a["id"]),
            set_key=str(a["set_key"]),
            slot=str(a["slot"]),
            level=int(a.get("level", 20)),
            rarity=int(a.get("rarity", 5)),
            main_stat=str(a["main_stat"]),
            main_value=float(a["main_value"]),
            substats={k: float(v) for k, v in a.get("substats", {}).items()},
            owner=a.get("owner"),
        )
        artifacts.append(art)
        if art.owner:
            arts_by_owner.setdefault(art.owner, []).append(art)

    states: Dict[str, UserCharacterState] = {}
    for cid, c in raw.get("characters", {}).items():
        if cid not in kits:
            continue
        states[cid] = UserCharacterState(
            char_id=cid,
            level=int(c.get("level", 90)),
            constellation=int(c.get("constellation", 0)),
            talent_na=int(c.get("talent_na", 9)),
            talent_skill=int(c.get("talent_skill", 9)),
            talent_burst=int(c.get("talent_burst", 9)),
            weapon_name=str(c.get("weapon_name", "Equipped Weapon")),
            weapon_base_atk=float(c.get("weapon_base_atk", 565.0)),
            weapon_substat=str(c.get("weapon_substat", "crit_rate")),
            weapon_subvalue=float(c.get("weapon_subvalue", 0.221)),
            weapon_dmg_bonus=float(c.get("weapon_dmg_bonus", 0.20)),
            weapon_favonius=bool(c.get("weapon_favonius", False)),
            artifacts=arts_by_owner.get(cid, []),
        )
    return states, artifacts


def _normalize_set_key(name: str) -> str:
    """Convert PascalCase / display artifact set names to our snake_case keys."""
    s = name.strip().lower().replace("'", "").replace("-", "_").replace(" ", "_")
    aliases = {
        "obsidiancodex": "obsidian_codex",
        "scrolloftheheroofcindercity": "cinder_city",
        "finaleofthedeepgalleries": "finale_of_the_deep_galleries",
        "marechausseehunter": "marechaussee_hunter",
        "fragmentofharmonicwhimsy": "fragment_of_harmonic_whimsy",
        "gladiatorsfinale": "gladiators_finale",
        "nightoftheskysunveiling": "night_of_the_skys_unveiling",
        "silkenmoonsserenade": "silken_moons_serenade",
        "gildeddreams": "gilded_dreams",
        "deepwoodmemories": "deepwood_memories",
        "goldentroupe": "golden_troupe",
        "emblemofseveredfate": "emblem_of_severed_fate",
        "viridescentvenerer": "viridescent_venerer",
        "noblesseoblige": "noblesse_oblige",
        "tenacityofthemillelith": "tenacity_of_the_millelith",
        "instructor": "instructor",
        "blizzardstrayer": "blizzard_strayer",
        "crimsonwitchofflames": "crimson_witch",
        "songofdayspast": "song_of_days_past",
    }
    compact = s.replace("_", "")
    return aliases.get(compact, s)


def _default_main_stat_value(stat_key: str, level: int = 20) -> float:
    scale = 0.25 + 0.75 * (max(0, min(20, level)) / 20.0)
    defaults = {
        "flat_hp": 4780.0,
        "flat_atk": 311.0,
        "hp_pct": 0.466,
        "atk_pct": 0.466,
        "def_pct": 0.583,
        "em": 187.0,
        "er": 0.518,
        "crit_rate": 0.311,
        "crit_dmg": 0.622,
        "healing_bonus": 0.359,
    }
    if stat_key.endswith("_dmg_pct"):
        return 0.466 * scale
    return defaults.get(stat_key, 0.466) * scale
