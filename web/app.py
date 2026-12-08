"""FastAPI backend serving the Genshin Character & Team Optimizer Web UI and JSON API."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from optimizer.artifact_switcher import optimize_team_artifact_swaps
from optimizer.cli import analyze_character
from optimizer.data_loader import (
    DATA_DIR,
    load_artifact_sets,
    load_characters,
    load_player_teams,
    load_teams,
    make_baseline_build,
    save_player_team,
)
from optimizer.enka_client import fetch_enka_profile, load_roster_file, parse_enka_profile
from optimizer.ml_model import load_or_train_model
from optimizer.models import Artifact, TeamComp, UserCharacterState
from optimizer.simulator import simulate_team_dps
from optimizer.team_ai import ai_design_teams, extract_team_feature_vector, load_or_train_team_model
from optimizer.team_recommender import rank_curated_teams_by_mechanics, rank_teams_personalized
from scripts.extract_wiki_data import draft_character_entry

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Genshin Character & Team Optimizer", version="3.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Loaded once at startup
KITS = load_characters()
ARTIFACT_SETS = load_artifact_sets()
TEAMS = load_teams()
MECH_MLP = load_or_train_model(KITS, ARTIFACT_SETS)
TEAM_NET = load_or_train_team_model(KITS, ARTIFACT_SETS)

ROSTER_CACHE: Dict[str, Dict[str, Any]] = {}


def _get_sample_roster() -> tuple[Dict[str, UserCharacterState], List[Artifact]]:
    return load_roster_file(DATA_DIR / "sample_roster.json", KITS)


def _resolve_user_source(
    source_id: Optional[str],
    use_sample: bool = False,
) -> tuple[Optional[str], Dict[str, UserCharacterState], List[Artifact]]:
    if source_id and source_id in ROSTER_CACHE:
        entry = ROSTER_CACHE[source_id]
        return entry["label"], entry["states"], entry["artifacts"]
    if use_sample:
        states, arts = _get_sample_roster()
        return "Sample Roster", states, arts
    return None, {}, []


class AnalyzeRequest(BaseModel):
    char_id: str
    team_id: Optional[str] = None
    source_id: Optional[str] = None
    use_sample: bool = False
    level: Optional[int] = None
    constellation: Optional[int] = None
    talent_level: Optional[int] = None


class SwapRequest(BaseModel):
    team_id: str
    source_id: Optional[str] = None
    use_sample: bool = True


class RosterUploadRequest(BaseModel):
    label: str = "Uploaded Roster"
    data: Dict[str, Any]


class WikiDraftRequest(BaseModel):
    character_name: str


class PlayerTeamRequest(BaseModel):
    name: str
    carry_id: str
    members: List[str]
    notes: str = "Player-recommended custom team."


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/meta")
def api_meta() -> Dict[str, Any]:
    chars = []
    for _, kit in sorted(KITS.items(), key=lambda kv: (kv[1].role != "main_dps", kv[1].name)):
        chars.append(asdict(kit))
    main_dps = [c["id"] for c in chars if c["role"] == "main_dps"]
    return {
        "characters": chars,
        "main_dps_ids": main_dps,
        "artifact_sets": ARTIFACT_SETS,
        "teams": [asdict(t) for t in TEAMS],
        "player_teams": [asdict(t) for t in load_player_teams()],
        "models": {
            "mechanics_mlp": MECH_MLP.metrics,
            "team_synergy_net": TEAM_NET.metrics,
        },
    }


@app.get("/api/player-teams")
def api_get_player_teams(carry: Optional[str] = None) -> Dict[str, Any]:
    pts = load_player_teams()
    if carry and carry.lower() != "all":
        pts = [t for t in pts if t.carry_id == carry.lower()]
    rows = []
    for t in pts:
        members = [KITS[m] for m in t.members if m in KITS]
        if len(members) != 4:
            continue
        states = {m.id: make_baseline_build(m) for m in members}
        sim = simulate_team_dps(t, KITS, states, ARTIFACT_SETS)
        feat = extract_team_feature_vector(members, ARTIFACT_SETS)
        ai_dps, ai_rot, ai_syn = TEAM_NET.predict(feat)
        sim["ai_predicted_dps"] = ai_dps
        sim["ai_rotation_time"] = ai_rot
        sim["ai_synergy_score"] = ai_syn
        sim["source"] = "player"
        rows.append(sim)
    rows.sort(key=lambda r: float(r["total_dps"]), reverse=True)
    return {"teams": rows}


@app.post("/api/player-teams")
def api_save_player_team(req: PlayerTeamRequest) -> Dict[str, Any]:
    m_ids = [m.strip().lower() for m in req.members]
    if len(m_ids) != 4 or len(set(m_ids)) != 4:
        raise HTTPException(status_code=400, detail="A team must have 4 distinct characters.")
    for cid in m_ids:
        if cid not in KITS:
            raise HTTPException(status_code=404, detail=f"Unknown character: {cid}")
    carry = req.carry_id.lower()
    if carry not in m_ids:
        m_ids = [carry] + [x for x in m_ids if x != carry][:3]
    members = [KITS[m] for m in m_ids]
    feat = extract_team_feature_vector(members, ARTIFACT_SETS)
    _, ai_rot, _ = TEAM_NET.predict(feat)
    tid = f"player_{'_'.join(m_ids)}"
    team = TeamComp(
        id=tid,
        name=req.name.strip() or f"{KITS[carry].name} Player Team",
        carry_id=carry,
        members=m_ids,
        archetype="Player Custom",
        rotation_length=ai_rot,
        notes=req.notes.strip() or "Player-recommended custom team.",
    )
    save_player_team(team)
    return api_get_player_teams(carry=carry)


@app.post("/api/enka/{uid}")
def api_fetch_enka(uid: str) -> Dict[str, Any]:
    try:
        raw = fetch_enka_profile(uid)
        nickname, states, arts = parse_enka_profile(raw, KITS)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Enka fetch failed: {exc}") from exc

    sid = f"enka_{uid.strip()}"
    ROSTER_CACHE[sid] = {
        "label": f"{nickname} (UID {uid.strip()})",
        "states": states,
        "artifacts": arts,
    }
    return {
        "source_id": sid,
        "label": ROSTER_CACHE[sid]["label"],
        "characters_found": list(states.keys()),
        "artifact_count": len(arts),
    }


@app.post("/api/roster/upload")
def api_upload_roster(req: RosterUploadRequest) -> Dict[str, Any]:
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump(req.data, tmp)
            tmp_path = Path(tmp.name)
        states, arts = load_roster_file(tmp_path, KITS)
        tmp_path.unlink(missing_ok=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid roster/GOOD JSON: {exc}") from exc

    sid = f"upload_{len(ROSTER_CACHE) + 1}"
    ROSTER_CACHE[sid] = {"label": req.label, "states": states, "artifacts": arts}
    return {
        "source_id": sid,
        "label": req.label,
        "characters_found": list(states.keys()),
        "artifact_count": len(arts),
    }


@app.get("/api/teams")
def api_teams(
    carry: Optional[str] = None,
    mode: str = "curated",
    source_id: Optional[str] = None,
    use_sample: bool = False,
) -> Dict[str, Any]:
    cid = carry.lower() if carry and carry.lower() != "all" else None
    if cid and cid not in KITS:
        raise HTTPException(status_code=404, detail=f"Unknown character: {cid}")

    if mode == "ai":
        target_carry = cid or "mavuika"
        label, roster, _ = _resolve_user_source(source_id, use_sample)
        allowed = list(roster.keys()) if (roster and len(roster) >= 4) else None
        ai_rows = ai_design_teams(target_carry, KITS, ARTIFACT_SETS, TEAM_NET, allowed_roster=allowed, top_k=7)
        return {"mode": "ai", "carry": target_carry, "source_label": label, "teams": ai_rows}

    if mode == "personalized":
        label, roster, _ = _resolve_user_source(source_id, use_sample or (source_id is None))
        ranked = rank_teams_personalized(cid, KITS, TEAMS, ARTIFACT_SETS, roster)
        return {
            "mode": "personalized",
            "carry": cid or "all",
            "source_label": label or "Sample Roster",
            "best_right_now": ranked["best_right_now"][:14],
            "highest_ceiling": ranked["highest_ceiling"][:14],
        }

    # Default: curated teams enriched with AI Synergy Score & AI Rotation Time
    rows = rank_curated_teams_by_mechanics(cid, KITS, TEAMS, ARTIFACT_SETS)
    for r in rows:
        members = [KITS[m] for m in r["members"]]
        feat = extract_team_feature_vector(members, ARTIFACT_SETS)
        ai_dps, ai_rot, ai_syn = TEAM_NET.predict(feat)
        r["ai_predicted_dps"] = ai_dps
        r["ai_rotation_time"] = ai_rot
        r["ai_synergy_score"] = ai_syn
        r["source"] = "curated"
    return {"mode": "curated", "carry": cid or "all", "teams": rows}


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest) -> Dict[str, Any]:
    cid = req.char_id.lower()
    if cid not in KITS:
        raise HTTPException(status_code=404, detail=f"Unknown character: {cid}")

    _, roster, _ = _resolve_user_source(req.source_id, req.use_sample)
    working_roster = dict(roster)

    # Apply optional interactive overrides (level / constellation / talent level)
    if req.level is not None or req.constellation is not None or req.talent_level is not None:
        base = working_roster.get(cid) or make_baseline_build(KITS[cid])
        base = UserCharacterState(
            char_id=base.char_id,
            level=req.level if req.level is not None else base.level,
            constellation=req.constellation if req.constellation is not None else base.constellation,
            talent_na=req.talent_level if req.talent_level is not None else base.talent_na,
            talent_skill=req.talent_level if req.talent_level is not None else base.talent_skill,
            talent_burst=req.talent_level if req.talent_level is not None else base.talent_burst,
            weapon_name=base.weapon_name,
            weapon_base_atk=base.weapon_base_atk,
            weapon_substat=base.weapon_substat,
            weapon_subvalue=base.weapon_subvalue,
            weapon_dmg_bonus=base.weapon_dmg_bonus,
            weapon_favonius=base.weapon_favonius,
            artifacts=list(base.artifacts),
        )
        working_roster[cid] = base

    analysis = analyze_character(cid, req.team_id, KITS, TEAMS, ARTIFACT_SETS, working_roster)
    return asdict(analysis)


@app.post("/api/swap")
def api_swap(req: SwapRequest) -> Dict[str, Any]:
    all_teams = TEAMS + load_player_teams()
    team = next((t for t in all_teams if t.id == req.team_id), None)
    if team is None:
        raise HTTPException(status_code=404, detail=f"Unknown team_id: {req.team_id}")

    label, roster, pool = _resolve_user_source(req.source_id, req.use_sample or (req.source_id is None))
    working_roster = dict(roster)
    for cid in team.members:
        rec_set = team.recommended_artifact_sets.get(cid)
        if cid not in working_roster:
            working_roster[cid] = make_baseline_build(KITS[cid], set_key=rec_set)
        elif not working_roster[cid].artifacts and working_roster[cid].total_atk is None:
            st = working_roster[cid]
            base = make_baseline_build(KITS[cid], set_key=rec_set, level=st.level, constellation=st.constellation)
            base.talent_na, base.talent_skill, base.talent_burst = st.talent_na, st.talent_skill, st.talent_burst
            working_roster[cid] = base

    res = optimize_team_artifact_swaps(team, KITS, working_roster, pool, ARTIFACT_SETS)
    res["source_label"] = label or "Sample Roster"
    return res


@app.post("/api/wiki-draft")
def api_wiki_draft(req: WikiDraftRequest) -> Dict[str, Any]:
    try:
        return draft_character_entry(req.character_name.strip())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
