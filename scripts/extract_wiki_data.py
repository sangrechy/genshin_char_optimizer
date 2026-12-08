#!/usr/bin/env python3
"""Extract character metadata from Genshin Impact Wiki (Fandom MediaWiki API) & Enka API-docs.

Usage:
    python3 scripts/extract_wiki_data.py Mavuika Skirk Nefer Arlecchino
    python3 scripts/extract_wiki_data.py "Escoffier" --out /tmp/escoffier_draft.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

import requests

WIKI_API = "https://genshin-impact.fandom.com/api.php"
ENKA_CHARS_URL = "https://raw.githubusercontent.com/EnkaNetwork/API-docs/master/store/characters.json"
HEADERS = {"User-Agent": "genshin_char_optimizer/1.0 (wiki-extractor)"}


def fetch_wiki_wikitext(character_name: str, timeout: int = 15) -> str:
    """Fetch raw wikitext for a character page via Fandom MediaWiki API."""
    params = {
        "action": "parse",
        "page": character_name,
        "prop": "wikitext",
        "format": "json",
    }
    resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise ValueError(f"Wiki API error for '{character_name}': {data['error'].get('info')}")
    return data["parse"]["wikitext"]["*"]


def _extract_infobox_field(wikitext: str, key: str) -> Optional[str]:
    m = re.search(rf"^\|\s*{re.escape(key)}\s*=\s*(.+)$", wikitext, flags=re.MULTILINE | re.IGNORECASE)
    if not m:
        return None
    val = re.sub(r"\[\[([^|\]]+\|)?([^\]]+)\]\]", r"\2", m.group(1)).strip()
    return re.sub(r"<[^>]+>", "", val).strip()


def draft_character_entry(character_name: str) -> Dict[str, Any]:
    """Parse official wiki fields into a CharacterKit JSON draft."""
    wt = fetch_wiki_wikitext(character_name)
    element = _extract_infobox_field(wt, "element") or "Pyro"
    weapon = _extract_infobox_field(wt, "weapon") or "Sword"
    quality = _extract_infobox_field(wt, "quality") or "5"
    rarity = 5 if "5" in quality else 4

    # Detect scaling stat & special keywords from talent text
    lower = wt.lower()
    scaling = "atk"
    if "elemental mastery" in lower and ("lunar-bloom" in lower or "seeds of deceit" in lower):
        scaling = "em"
    elif "max hp" in lower and "scales with" in lower:
        scaling = "hp"
    elif "def" in lower and "source sample" in lower:
        scaling = "def"

    tags = []
    if "nightsoul" in lower:
        tags.append("nightsoul")
    if "fighting spirit" in lower:
        tags.extend(["fighting_spirit", "no_energy"])
    if "bond of life" in lower:
        tags.append("bond_of_life")
    if "serpent's subtlety" in lower:
        tags.extend(["serpents_subtlety", "no_energy"])
    if "lunar-bloom" in lower or "moonsign" in lower:
        tags.extend(["moonsign", "lunar_bloom"])

    cid = re.sub(r"[^a-z0-9]+", "_", character_name.lower()).strip("_")
    return {
        "id": cid,
        "name": character_name,
        "enka_id": 0,
        "element": element,
        "weapon": weapon,
        "rarity": rarity,
        "role": "main_dps",
        "scaling_stat": scaling,
        "base_hp": 12500,
        "base_atk": 340,
        "base_def": 780,
        "ascension_stat": "crit_dmg",
        "ascension_value": 0.384,
        "field_time": 9.0,
        "skill_cd": 12.0,
        "skill_duration": 12.0,
        "burst_cd": 18.0,
        "burst_duration": 8.0,
        "burst_cost": 0 if "no_energy" in tags else 60,
        "particles_per_rot": 4.5,
        "er_base_req": 1.0 if "no_energy" in tags else 1.4,
        "dmg_split": {"na": 0.3, "ca": 0.3, "skill": 0.15, "burst": 0.25, "reaction": 0.0},
        "rot_mv": 48.0,
        "icd_reactable_ratio": 0.45,
        "primary_reaction": "lunar_bloom" if "lunar_bloom" in tags else "melt",
        "tags": tags,
        "recommended_sets": [],
        "wiki_summary": f"Auto-extracted draft for {character_name} ({element} {weapon}, {rarity}*). Verify hidden mechanics (ICD, particles, hit counts).",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Genshin character draft configs from Fandom Wiki")
    parser.add_argument("names", nargs="+", help="Character names as titled on Genshin Impact Wiki")
    parser.add_argument("--out", help="Optional path to write drafted JSON")
    args = parser.parse_args()

    drafts: Dict[str, Any] = {}
    for name in args.names:
        try:
            entry = draft_character_entry(name)
            drafts[entry["id"]] = entry
            print(f"[OK] Extracted {name} -> {entry['element']} {entry['weapon']} ({entry['rarity']}*) tags={entry['tags']}")
        except Exception as exc:
            print(f"[WARN] Could not extract '{name}': {exc}")

    output = json.dumps(drafts, indent=2)
    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
        print(f"Wrote drafts to {args.out}")
    else:
        print(output)


if __name__ == "__main__":
    main()
