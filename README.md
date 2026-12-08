# Genshin Character & Team Optimizer (`genshin_char_optimizer`)

A **mechanics-aware Genshin Impact character, team, and artifact optimizer** combining:
1. **Exact Rotation & Game Mechanics Simulator** — models skill/burst cooldowns & durations, Energy/ER uptime cliffs, Nightsoul/Fighting Spirit, Serpent's Subtlety (Hydro/Cryo restriction), Moonsign Lunar-Bloom, Bond of Life, ICD/reactions, RES/DEF shred, and unique team artifact buffs (Cinder City, Noblesse, Deepwood, Silken Moon).
2. **Pre-trained Lightweight ML Model (`MechanicsMLP`)** — a pure-NumPy 2-hidden-layer neural network pre-trained on synthetic rotation simulations (zero heavy GPU/framework dependencies) that predicts rotation DPS and normalized substat importance weights for any character kit.
3. **3-Stage Optimization Pipeline**:
   - **Stage 1 (Pure Mechanics):** Ranks the **Top 7 Teams each** for **Mavuika**, **Skirk**, **Nefer**, and **Arlecchino** (28 curated meta teams + dynamic team discovery from kit mechanics).
   - **Stage 2 (User-Personalized):** Connects live to **Enka.Network API** (via UID) or a local roster / **GOOD** JSON export to rank **"Best Right Now"** (actual levels, constellations, talents, weapons) vs **"Highest Ceiling"**.
   - **Stage 3 (Personalized Artifact Switching):** Coordinate-ascent multi-character artifact swapper across showcase characters and/or full GOOD artifact bags to maximize **total 4-character team DPS**.

---

## Covered Flagship Carries (7 Top Teams Each = 28 Teams)

| Carry | Element / Weapon | Core Mechanic | Archetypes Covered |
|---|---|---|---|
| **Mavuika** | Pyro Claymore | Fighting Spirit / Nightsoul (`0 Energy`) | Premium Melt (Citlali/Xilonen), Iansan Melt, Double Cryo Melt, Furina Vape, Ororon/Iansan Chevreuse Overload, Kazuha Vape |
| **Skirk** | Cryo Sword | Serpent's Subtlety (`0 Energy`, Pure Hydro/Cryo) | Escoffier+Furina (Shenhe / Yelan / Mona / Citlali / Xingqiu), Triple Cryo Rosaria, F2P Charlotte Freeze |
| **Nefer** | Dendro Catalyst | Nod-Krai Moonsign & Lunar-Bloom (`Seeds of Deceit`) | Lauma+Columbina (Sucrose / Nahida / Nilou), Furina+Kokomi, Yelan+Zhongli, Aino Ascendant, Budget Xingqiu+Barbara |
| **Arlecchino** | Pyro Polearm | Bond of Life (`Masque of the Red Death`) | Citlali Melt (Xilonen / Kazuha), Yelan Vape (Xilonen / Kazuha), Chevreuse Overload, Mono-Pyro, Zhongli Comfort Vape |

---

## Quick Start

```bash
pip install -r requirements.txt

# Run the complete end-to-end demo (28 teams + MLP + personalized ranking + Stage 3 artifact swaps)
python3 -m optimizer.cli demo
```

### CLI Commands

```bash
# Stage 1: Rank all 7 top teams per carry purely on game mechanics
python3 -m optimizer.cli teams
python3 -m optimizer.cli teams --carry mavuika

# Auto-discover top teams dynamically from kit mechanics alone
python3 -m optimizer.cli teams --carry skirk --discover

# Stage 2: Personalized team ranking from live Enka.Network UID or local roster / GOOD JSON
python3 -m optimizer.cli teams --uid 800000001
python3 -m optimizer.cli teams --roster data/sample_roster.json

# Character build analysis (Exact Sim + Pre-trained MLP + Substat %DPS/roll + Weakest Slot)
python3 -m optimizer.cli analyze mavuika --roster data/sample_roster.json
python3 -m optimizer.cli analyze nefer --team nefer_1_premium_sucrose

# Stage 3: Personalized multi-character artifact switching
python3 -m optimizer.cli swap mavuika_1_premium_melt --roster data/sample_roster.json
python3 -m optimizer.cli swap arlecchino_1_citlali_xilonen_melt --uid 800000001

# Retrain the lightweight NumPy MechanicsMLP model on fresh synthetic simulations
python3 -m optimizer.cli train --samples 2400 --epochs 160
```

### Adding a New Character (Wiki Extractor)

Use the built-in Fandom MediaWiki API extractor to draft a new character config automatically, then verify hidden mechanics (`particles_per_rot`, `icd_reactable_ratio`, `rot_mv`) and drop it into [`data/characters.json`](data/characters.json):

```bash
python3 scripts/extract_wiki_data.py "Mavuika" "Skirk" "Nefer" "Arlecchino"
```

---

## Project Structure

```text
genshin_char_optimizer/
├── data/
│   ├── characters.json          # 29 characters with full rotation & kit mechanics
│   ├── artifacts.json           # 19 artifact sets (Natlan, Fontaine, Nod-Krai, Classic)
│   ├── teams.json               # 28 top teams (7 each for Mavuika, Skirk, Nefer, Arlecchino)
│   └── sample_roster.json       # Sample user roster + artifact bag for offline demos
├── models/
│   └── mechanics_mlp.npz        # Pre-trained lightweight pure-NumPy MLP
├── optimizer/
│   ├── models.py                # Dataclasses for kits, artifacts, builds, teams
│   ├── data_loader.py           # JSON loaders + KQM baseline builder
│   ├── simulator.py             # Exact Genshin rotation & team mechanics engine
│   ├── ml_model.py              # Pure-NumPy MLP + synthetic mechanics trainer
│   ├── enka_client.py           # Live Enka.Network API + GOOD JSON parser
│   ├── team_recommender.py      # Stage 1 (Mechanics) + Stage 2 (Personalized)
│   ├── artifact_switcher.py     # Stage 3 multi-character artifact swapper
│   └── cli.py                   # CLI entrypoint
├── scripts/
│   └── extract_wiki_data.py     # Genshin Wiki API draft extractor
└── tests/
    └── test_optimizer.py        # Unit test suite
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
