"""Unit tests for genshin_char_optimizer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from optimizer.artifact_switcher import optimize_team_artifact_swaps
from optimizer.data_loader import (
    DATA_DIR,
    load_artifact_sets,
    load_characters,
    load_teams,
    make_baseline_build,
)
from optimizer.enka_client import load_roster_file, parse_enka_profile
from optimizer.ml_model import MechanicsMLP, extract_feature_vector, train_and_save_model
from optimizer.models import TeamComp
from optimizer.simulator import compute_team_context, simulate_character_rotation_dps, simulate_team_dps
from optimizer.team_recommender import (
    discover_teams_from_mechanics,
    rank_curated_teams_by_mechanics,
    rank_teams_personalized,
)


class TestGenshinCharOptimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kits = load_characters()
        cls.artifact_sets = load_artifact_sets()
        cls.teams = load_teams()

    def test_four_carries_seven_teams_each(self) -> None:
        self.assertEqual(len(self.teams), 108)
        for carry in ("mavuika", "skirk", "nefer", "arlecchino"):
            carry_teams = [t for t in self.teams if t.carry_id == carry]
            self.assertEqual(len(carry_teams), 7, f"Expected 7 teams for {carry}")
            for t in carry_teams:
                self.assertEqual(len(t.members), 4)
                for cid in t.members:
                    self.assertIn(cid, self.kits, f"Missing character {cid} in {t.id}")
        # All 20 main DPS carries must have at least 5 curated teams
        main_dps = [cid for cid, k in self.kits.items() if k.role == "main_dps"]
        self.assertEqual(len(main_dps), 20)
        for cid in main_dps:
            cnt = sum(1 for t in self.teams if t.carry_id == cid)
            self.assertGreaterEqual(cnt, 5, f"Expected >=5 net teams for {cid}")

    def test_skirk_hydro_cryo_restriction(self) -> None:
        pure_team = TeamComp("pure", "Pure", "skirk", ["skirk", "escoffier", "furina", "shenhe"], "Freeze")
        broken_team = TeamComp("broken", "Broken", "skirk", ["skirk", "escoffier", "furina", "bennett"], "Freeze")

        pure_states = {cid: make_baseline_build(self.kits[cid]) for cid in pure_team.members}
        broken_states = {cid: make_baseline_build(self.kits[cid]) for cid in broken_team.members}

        pure_res = simulate_team_dps(pure_team, self.kits, pure_states, self.artifact_sets)
        broken_res = simulate_team_dps(broken_team, self.kits, broken_states, self.artifact_sets)
        self.assertGreater(pure_res["member_dps"]["skirk"], broken_res["member_dps"]["skirk"])

    def test_nefer_moonsign_lunar_bloom_synergy(self) -> None:
        good_team = TeamComp("good", "Good", "nefer", ["nefer", "lauma", "columbina", "sucrose"], "Lunar-Bloom")
        bad_team = TeamComp("bad", "Bad", "nefer", ["nefer", "bennett", "xilonen", "zhongli"], "None")

        good_states = {cid: make_baseline_build(self.kits[cid]) for cid in good_team.members}
        bad_states = {cid: make_baseline_build(self.kits[cid]) for cid in bad_team.members}

        good_res = simulate_team_dps(good_team, self.kits, good_states, self.artifact_sets)
        bad_res = simulate_team_dps(bad_team, self.kits, bad_states, self.artifact_sets)
        self.assertGreater(good_res["member_dps"]["nefer"], bad_res["member_dps"]["nefer"] * 1.8)

    def test_mavuika_fighting_spirit_nightsoul_scaling(self) -> None:
        ns_team = TeamComp("ns", "NS", "mavuika", ["mavuika", "citlali", "xilonen", "bennett"], "Melt")
        non_ns_team = TeamComp("no_ns", "NoNS", "mavuika", ["mavuika", "rosaria", "kazuha", "bennett"], "Melt")

        ns_states = {cid: make_baseline_build(self.kits[cid]) for cid in ns_team.members}
        non_ns_states = {cid: make_baseline_build(self.kits[cid]) for cid in non_ns_team.members}

        ns_res = simulate_team_dps(ns_team, self.kits, ns_states, self.artifact_sets)
        non_ns_res = simulate_team_dps(non_ns_team, self.kits, non_ns_states, self.artifact_sets)
        self.assertGreater(ns_res["total_dps"], non_ns_res["total_dps"])

    def test_pretrained_mlp_trains_and_predicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "test_mlp.npz"
            model, metrics = train_and_save_model(
                self.kits, self.artifact_sets, n_samples=1000, epochs=120, path=model_path
            )
            self.assertGreater(metrics["val_dps_r2"], 0.90)
            self.assertGreater(metrics["val_weights_r2"], 0.75)

            reloaded = MechanicsMLP.load(model_path)
            kit = self.kits["mavuika"]
            st = make_baseline_build(kit)
            ctx = compute_team_context([kit], {"mavuika": st}, self.artifact_sets)
            _, stats, er_req, _, _ = simulate_character_rotation_dps(kit, st, self.artifact_sets, ctx)
            feat = extract_feature_vector(kit, stats, er_req, has_cryo_or_hydro=True)
            pred_dps, weights = reloaded.predict(feat)
            self.assertGreater(pred_dps, 1000.0)
            self.assertAlmostEqual(sum(weights.values()), 1.0, places=2)

    def test_stage1_stage2_and_dynamic_discovery(self) -> None:
        s1 = rank_curated_teams_by_mechanics("arlecchino", self.kits, self.teams, self.artifact_sets)
        self.assertEqual(len(s1), 7)
        self.assertGreaterEqual(s1[0]["total_dps"], s1[-1]["total_dps"])

        dyn = discover_teams_from_mechanics("skirk", self.kits, self.artifact_sets, top_k=5)
        self.assertEqual(len(dyn), 5)

        roster, _ = load_roster_file(DATA_DIR / "sample_roster.json", self.kits)
        s2 = rank_teams_personalized("mavuika", self.kits, self.teams, self.artifact_sets, roster)
        self.assertTrue(s2["best_right_now"][0]["fully_owned"])

    def test_stage3_artifact_switching_improves_dps(self) -> None:
        roster, pool = load_roster_file(DATA_DIR / "sample_roster.json", self.kits)
        mav_team = next(t for t in self.teams if t.id == "mavuika_1_premium_melt")
        res = optimize_team_artifact_swaps(mav_team, self.kits, roster, pool, self.artifact_sets)
        self.assertGreater(res["after_dps"], res["before_dps"])
        self.assertGreater(len(res["swaps"]), 0)
        # Ensure bag_em_sands_god was equipped onto Mavuika
        moved_ids = {sw["artifact_id"] for sw in res["swaps"]}
        self.assertIn("bag_em_sands_god", moved_ids)

    def test_enka_profile_parser(self) -> None:
        mock_enka = {
            "playerInfo": {"nickname": "TestTraveler"},
            "avatarInfoList": [
                {
                    "avatarId": 10000106,
                    "propMap": {"4001": {"val": "90"}},
                    "talentIdList": [1, 2],
                    "skillLevelMap": {"1": 9, "2": 10, "3": 10},
                    "fightPropMap": {"2000": 18000, "2001": 2400, "20": 0.65, "22": 2.1, "23": 1.0, "28": 220, "40": 0.466},
                    "equipList": [],
                }
            ],
        }
        nick, states, _ = parse_enka_profile(mock_enka, self.kits)
        self.assertEqual(nick, "TestTraveler")
        self.assertIn("mavuika", states)
        self.assertEqual(states["mavuika"].constellation, 2)

    def test_60_characters_64_params_and_ai_team_design(self) -> None:
        from dataclasses import asdict
        from optimizer.team_ai import ai_design_teams, load_or_train_team_model

        self.assertEqual(len(self.kits), 60)
        self.assertGreaterEqual(len(asdict(self.kits["mavuika"])), 64)
        t_net = load_or_train_team_model(self.kits, self.artifact_sets)
        self.assertGreater(t_net.metrics.get("val_team_dps_r2", 0.0), 0.80)
        ai_teams = ai_design_teams("neuvillette", self.kits, self.artifact_sets, t_net, top_k=5)
        self.assertEqual(len(ai_teams), 5)
        self.assertGreaterEqual(ai_teams[0]["ai_rotation_time"], 15.0)
        self.assertGreater(ai_teams[0]["ai_synergy_score"], 0.0)

    def test_fastapi_endpoints(self) -> None:
        from web.app import AnalyzeRequest, SwapRequest, api_analyze, api_meta, api_swap, api_teams

        meta = api_meta()
        self.assertEqual(len(meta["characters"]), 60)
        self.assertEqual(len(meta["teams"]), 108)

        curated = api_teams(carry="mavuika", mode="curated")
        self.assertEqual(len(curated["teams"]), 7)

        ai_res = api_teams(carry="skirk", mode="ai")
        self.assertEqual(len(ai_res["teams"]), 7)

        ana = api_analyze(AnalyzeRequest(char_id="nefer", use_sample=True))
        self.assertGreater(ana["estimated_rot_dps"], 0.0)

        sw = api_swap(SwapRequest(team_id="mavuika_1_premium_melt", use_sample=True))
        self.assertGreater(sw["after_dps"], sw["before_dps"])


if __name__ == "__main__":
    unittest.main()
