"""Command-line interface for genshin_char_optimizer."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

from .artifact_switcher import optimize_team_artifact_swaps
from .data_loader import (
    DATA_DIR,
    load_artifact_sets,
    load_characters,
    load_teams,
    make_baseline_build,
)
from .enka_client import fetch_enka_profile, load_roster_file, parse_enka_profile
from .ml_model import extract_feature_vector, load_or_train_model, train_and_save_model
from .models import Artifact, BuildAnalysis, CharacterKit, TeamComp, UserCharacterState
from .simulator import (
    compute_substat_marginal_gains,
    compute_team_context,
    simulate_character_rotation_dps,
)
from .team_recommender import (
    discover_teams_from_mechanics,
    rank_curated_teams_by_mechanics,
    rank_teams_personalized,
)


def _load_user_source(
    uid: Optional[str],
    roster_path: Optional[str],
    kits: Dict[str, CharacterKit],
) -> tuple[Optional[str], Dict[str, UserCharacterState], List[Artifact]]:
    if uid:
        raw = fetch_enka_profile(uid)
        return parse_enka_profile(raw, kits)
    if roster_path:
        states, arts = load_roster_file(Path(roster_path), kits)
        return Path(roster_path).stem, states, arts
    return None, {}, []


def analyze_character(
    char_id: str,
    team_id: Optional[str],
    kits: Dict[str, CharacterKit],
    teams: List[TeamComp],
    artifact_sets: Dict[str, dict],
    user_roster: Dict[str, UserCharacterState],
) -> BuildAnalysis:
    """Run full exact + pre-trained ML analysis on a character inside a team context."""
    kit = kits[char_id]
    team = next((t for t in teams if t.id == team_id), None) if team_id else None
    if team is None:
        team = next((t for t in teams if t.carry_id == char_id or char_id in t.members), None)

    members = [kits[cid] for cid in team.members] if team else [kit]
    states: Dict[str, UserCharacterState] = {}
    for m in members:
        rec_set = team.recommended_artifact_sets.get(m.id) if team else None
        if m.id in user_roster:
            st = user_roster[m.id]
            if not st.artifacts and st.total_atk is None:
                base = make_baseline_build(m, set_key=rec_set, level=st.level, constellation=st.constellation)
                base.talent_na, base.talent_skill, base.talent_burst = st.talent_na, st.talent_skill, st.talent_burst
                base.weapon_name = st.weapon_name
                base.weapon_base_atk = st.weapon_base_atk
                base.weapon_substat = st.weapon_substat
                base.weapon_subvalue = st.weapon_subvalue
                base.weapon_dmg_bonus = st.weapon_dmg_bonus
                base.weapon_favonius = st.weapon_favonius
                states[m.id] = base
            else:
                states[m.id] = st
        else:
            states[m.id] = make_baseline_build(m, set_key=rec_set)

    team_ctx = compute_team_context(members, states, artifact_sets)
    rot_len = team.rotation_length if team else 20.0
    state = states[char_id]
    dps, stats, er_req, er_uptime, active_sets = simulate_character_rotation_dps(
        kit, state, artifact_sets, team_ctx, rot_len
    )
    gains = compute_substat_marginal_gains(kit, state, artifact_sets, team_ctx, rot_len)

    mlp = load_or_train_model(kits, artifact_sets)
    feat = extract_feature_vector(
        kit,
        stats,
        er_req,
        has_cryo_or_hydro=bool(team_ctx["has_cryo_aura"] or team_ctx["has_hydro_app"]),
        moonsign_active=bool(int(team_ctx["moonsign_count"]) >= 2),
    )
    ml_dps, ml_weights = mlp.predict(feat)

    # Identify weakest artifact slot by total weighted substat value
    weakest_slot: Optional[str] = None
    if state.artifacts:
        slot_scores: Dict[str, float] = {}
        for a in state.artifacts:
            sc = sum(a.substats.get(k, 0.0) * (100.0 if k != "em" else 0.2) * ml_weights.get(k, 0.0) for k in ml_weights)
            slot_scores[a.slot] = sc
        weakest_slot = min(slot_scores, key=slot_scores.get)

    recs: List[str] = []
    if stats["er"] < er_req and kit.burst_cost > 0:
        recs.append(f"ER shortfall: {stats['er']*100:.1f}% < {er_req*100:.1f}% required (uptime {er_uptime*100:.0f}%).")
    top_stat = max(gains, key=gains.get)
    recs.append(f"Highest-value next substat roll: {top_stat} (+{gains[top_stat]:.2f}% DPS per roll).")
    if weakest_slot:
        recs.append(f"Weakest equipped artifact slot to upgrade first: {weakest_slot}.")
    if kit.recommended_sets:
        recs.append(f"Best artifact set(s) for {kit.name}: {', '.join(kit.recommended_sets)}.")

    return BuildAnalysis(
        char_id=char_id,
        char_name=kit.name,
        estimated_rot_dps=round(dps, 1),
        ml_predicted_dps=ml_dps,
        er_actual=round(stats["er"], 3),
        er_required=er_req,
        er_uptime_factor=round(er_uptime, 3),
        effective_stats={k: round(v, 3) for k, v in stats.items() if k in ("hp", "atk", "def", "em", "crit_rate", "crit_dmg", "er", "dmg_pct")},
        substat_marginal_gains=gains,
        ml_stat_weights=ml_weights,
        weakest_slot=weakest_slot,
        set_bonus_active=active_sets,
        recommendations=recs,
    )


def _print_teams_table(title: str, rows: List[Dict[str, object]], personalized: bool = False) -> None:
    print(f"\n=== {title} ===")
    for idx, r in enumerate(rows, 1):
        members = ", ".join(r["members"])
        extra = ""
        if personalized:
            own = "OWNED" if r.get("fully_owned") else f"missing: {','.join(r.get('missing_members', []))}"
            extra = f" | [{own}]"
        print(
            f"  {idx:2d}. {r['team_name']:52s} | {r['archetype']:11s} | "
            f"DPS: {r['total_dps']:8.1f} | [{members}]{extra}"
        )


def cmd_teams(args: argparse.Namespace) -> None:
    kits = load_characters()
    teams = load_teams()
    artifact_sets = load_artifact_sets()
    carry = args.carry.lower() if args.carry else None

    if args.discover:
        if not carry or carry not in kits:
            raise SystemExit("Please pass --carry <char_id> when using --discover.")
        rows = discover_teams_from_mechanics(carry, kits, artifact_sets, top_k=7)
        _print_teams_table(f"Auto-Discovered Top 7 Teams for {kits[carry].name} (Mechanics Only)", rows)
        return

    if args.uid or args.roster:
        label, roster, _ = _load_user_source(args.uid, args.roster, kits)
        ranked = rank_teams_personalized(carry, kits, teams, artifact_sets, roster)
        _print_teams_table(f"Personalized: Best Right Now ({label})", ranked["best_right_now"][:10], personalized=True)
        _print_teams_table(f"Personalized: Highest Ceiling ({label})", ranked["highest_ceiling"][:10], personalized=True)
    else:
        carries = [carry] if carry else ["mavuika", "skirk", "nefer", "arlecchino"]
        for cid in carries:
            rows = rank_curated_teams_by_mechanics(cid, kits, teams, artifact_sets)
            _print_teams_table(f"Top 7 Teams for {kits[cid].name} (Stage 1: Pure Mechanics)", rows)


def cmd_analyze(args: argparse.Namespace) -> None:
    kits = load_characters()
    teams = load_teams()
    artifact_sets = load_artifact_sets()
    cid = args.char_id.lower()
    if cid not in kits:
        raise SystemExit(f"Unknown character '{cid}'. Available: {', '.join(sorted(kits))}")

    _, roster, _ = _load_user_source(args.uid, args.roster, kits)
    res = analyze_character(cid, args.team, kits, teams, artifact_sets, roster)

    print(f"\n=== Build Analysis: {res.char_name} ===")
    print(f"  Exact Sim Rotation DPS : {res.estimated_rot_dps:,.1f}")
    print(f"  Pre-trained MLP DPS    : {res.ml_predicted_dps:,.1f}")
    print(f"  Energy Recharge        : {res.er_actual*100:.1f}% (required {res.er_required*100:.1f}%, uptime {res.er_uptime_factor*100:.0f}%)")
    print(f"  Active Set Bonuses     : {', '.join(res.set_bonus_active) or 'None'}")
    print(f"  Effective Stats        : ATK={res.effective_stats['atk']:.0f}, HP={res.effective_stats['hp']:.0f}, EM={res.effective_stats['em']:.0f}, CR={res.effective_stats['crit_rate']*100:.1f}%, CD={res.effective_stats['crit_dmg']*100:.1f}%, DMG%={res.effective_stats['dmg_pct']*100:.1f}%")
    print("  Substat Priority (Exact %DPS/roll | ML Weight):")
    for k in sorted(res.substat_marginal_gains, key=res.substat_marginal_gains.get, reverse=True):
        print(f"    - {k:10s}: +{res.substat_marginal_gains[k]:5.2f}% / roll | ML weight={res.ml_stat_weights.get(k, 0.0):.3f}")
    print("  Recommendations:")
    for rec in res.recommendations:
        print(f"    * {rec}")


def cmd_swap(args: argparse.Namespace) -> None:
    kits = load_characters()
    teams = load_teams()
    artifact_sets = load_artifact_sets()
    team = next((t for t in teams if t.id == args.team_id), None)
    if team is None:
        raise SystemExit(f"Unknown team_id '{args.team_id}'. Run 'teams' to list team IDs.")

    roster_path = args.roster or (None if args.uid else str(DATA_DIR / "sample_roster.json"))
    _, roster, pool = _load_user_source(args.uid, roster_path, kits)

    # Ensure all 4 team members have a state
    for cid in team.members:
        if cid not in roster:
            roster[cid] = make_baseline_build(kits[cid], set_key=team.recommended_artifact_sets.get(cid))

    res = optimize_team_artifact_swaps(team, kits, roster, pool, artifact_sets)
    print(f"\n=== Stage 3 Artifact Switching: {res['team_name']} ===")
    print(f"  Team DPS Before : {res['before_dps']:,.1f}")
    print(f"  Team DPS After  : {res['after_dps']:,.1f} ({res['gain_pct']:+.2f}%)")
    if res["swaps"]:
        print("  Recommended Swaps:")
        for sw in res["swaps"]:
            print(
                f"    - [{sw['slot']:7s}] {sw['artifact_id']} ({sw['set_key']} / {sw['main_stat']}): "
                f"{sw['from']} -> {sw['to']}"
            )
    else:
        print("  Current artifact assignment is already optimal for this pool.")


def cmd_train(args: argparse.Namespace) -> None:
    from .team_ai import train_and_save_team_model

    kits = load_characters()
    artifact_sets = load_artifact_sets()
    print(f"Training MechanicsMLP on {args.samples} synthetic simulations ({args.epochs} epochs)...")
    model, metrics = train_and_save_model(kits, artifact_sets, n_samples=args.samples, epochs=args.epochs)
    print(f"Saved MechanicsMLP -> {model.save()} | Metrics: {metrics}")

    t_samples = max(2000, args.samples // 2)
    print(f"Training TeamSynergyNet on {t_samples} team compositions ({args.epochs} epochs)...")
    t_model, t_metrics = train_and_save_team_model(kits, artifact_sets, n_samples=t_samples, epochs=args.epochs)
    print(f"Saved TeamSynergyNet -> {t_model.save()} | Metrics: {t_metrics}")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    print(f"Starting Genshin Char Optimizer Web UI at http://{args.host}:{args.port}")
    uvicorn.run("web.app:app", host=args.host, port=args.port, reload=args.reload)


def cmd_demo(_: argparse.Namespace) -> None:
    kits = load_characters()
    teams = load_teams()
    artifact_sets = load_artifact_sets()

    # 1. Stage 1: All 4 carries x 7 top teams
    for cid in ("mavuika", "skirk", "nefer", "arlecchino"):
        rows = rank_curated_teams_by_mechanics(cid, kits, teams, artifact_sets)
        _print_teams_table(f"Stage 1 — Top 7 Teams: {kits[cid].name}", rows)

    # 2. Pre-trained ML + Exact Analysis on flagship carries
    sample_path = DATA_DIR / "sample_roster.json"
    roster, pool = load_roster_file(sample_path, kits)
    for cid in ("mavuika", "skirk", "nefer", "arlecchino"):
        res = analyze_character(cid, None, kits, teams, artifact_sets, roster)
        print(
            f"\n[Analyze {res.char_name}] Exact DPS={res.estimated_rot_dps:,.1f} | "
            f"MLP DPS={res.ml_predicted_dps:,.1f} | Top Roll={max(res.substat_marginal_gains, key=res.substat_marginal_gains.get)} | "
            f"Weakest Slot={res.weakest_slot}"
        )

    # 3. Stage 2: Personalized Team Ranking
    ranked = rank_teams_personalized(None, kits, teams, artifact_sets, roster)
    _print_teams_table("Stage 2 — Personalized Best Right Now (sample_roster.json)", ranked["best_right_now"][:5], personalized=True)

    # 4. Stage 3: Artifact Switching on Mavuika Premium Melt
    mav_team = next(t for t in teams if t.id == "mavuika_1_premium_melt")
    swap_res = optimize_team_artifact_swaps(mav_team, kits, roster, pool, artifact_sets)
    print(
        f"\n[Stage 3 Artifact Switching] {swap_res['team_name']}: "
        f"{swap_res['before_dps']:,.1f} -> {swap_res['after_dps']:,.1f} ({swap_res['gain_pct']:+.2f}%), "
        f"{len(swap_res['swaps'])} swap(s)"
    )
    for sw in swap_res["swaps"]:
        print(f"  - [{sw['slot']:7s}] {sw['artifact_id']} ({sw['set_key']}): {sw['from']} -> {sw['to']}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="genshin-opt", description="Genshin Impact Mechanics-Aware Optimizer")
    sub = p.add_subparsers(dest="command", required=True)

    p_teams = sub.add_parser("teams", help="Rank top 7 teams per carry (Stage 1 mechanics or Stage 2 personalized)")
    p_teams.add_argument("--carry", help="Filter by carry id (mavuika, skirk, nefer, arlecchino)")
    p_teams.add_argument("--uid", help="Live Enka.Network UID for personalized ranking")
    p_teams.add_argument("--roster", help="Path to local roster JSON or GOOD export JSON")
    p_teams.add_argument("--discover", action="store_true", help="Auto-discover teams from character mechanics")
    p_teams.set_defaults(func=cmd_teams)

    p_ana = sub.add_parser("analyze", help="Analyze a character build with exact simulator + pre-trained MLP")
    p_ana.add_argument("char_id", help="Character id (e.g. mavuika, skirk, nefer, arlecchino)")
    p_ana.add_argument("--team", help="Optional team_id context")
    p_ana.add_argument("--uid", help="Live Enka.Network UID")
    p_ana.add_argument("--roster", help="Path to local roster JSON or GOOD export JSON")
    p_ana.set_defaults(func=cmd_analyze)

    p_swap = sub.add_parser("swap", help="Stage 3: Optimize artifact swaps across a 4-character team")
    p_swap.add_argument("team_id", help="Team id (e.g. mavuika_1_premium_melt, skirk_1_premium_shenhe)")
    p_swap.add_argument("--uid", help="Live Enka.Network UID")
    p_swap.add_argument("--roster", help="Path to local roster JSON or GOOD export JSON")
    p_swap.set_defaults(func=cmd_swap)

    p_train = sub.add_parser("train", help="Pre-train & save MechanicsMLP and TeamSynergyNet models")
    p_train.add_argument("--samples", type=int, default=8000)
    p_train.add_argument("--epochs", type=int, default=180)
    p_train.set_defaults(func=cmd_train)

    p_serve = sub.add_parser("serve", help="Launch the FastAPI Web UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    p_demo = sub.add_parser("demo", help="Run full end-to-end demo (28 teams + MLP + personalized + artifact swaps)")
    p_demo.set_defaults(func=cmd_demo)

    return p


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
