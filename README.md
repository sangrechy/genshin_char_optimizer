# Genshin Character & Team Optimizer (`genshin_char_optimizer`)

A **mechanics-aware Genshin Impact character, team, and artifact optimizer** with a clean dark-slate **Web UI (FastAPI)** and **two pre-trained neural networks**:

1. **Exact Rotation & Game Mechanics Simulator** — models skill/burst cooldowns & durations, Energy/ER uptime cliffs, Nightsoul / Fighting Spirit, Serpent's Subtlety (Hydro/Cryo restriction), Nod-Krai Moonsign Lunar-Bloom, Bond of Life, ICD/reactions, RES/DEF shred, and unique team artifact buffs (Cinder City, Noblesse, Deepwood, Silken Moon).
2. **Dual Pre-trained AI Models (Pure-NumPy Deep Residual Networks, zero GPU needed)**:
   - **`MechanicsMLP`** (`models/mechanics_mlp.npz`, 24 → 128 → 64 → 64(res) → 32 → 8, SiLU + AdamW + Cosine LR, trained on 8,000 rotation simulations):
     - Validation Rotation DPS **$R^2 = 0.980$**
     - Validation Substat Importance Weights **$R^2 = 0.978$**
   - **`TeamSynergyNet`** (`models/team_synergy_net.npz`, 36 → 128 → 64 → 32 → 3, trained on 5,000 4-character comps):
     - Autonomously designs teams for **any of the 30 characters** from component mechanics alone
     - Predicts **Team DPS** ($R^2 = 0.964$), **AI Optimal Rotation Time** ($R^2 = 0.855$), and **AI Synergy Score (0–100)** ($R^2 = 0.956$)
3. **3-Stage Optimization Pipeline + Clean Web UI**:
   - **Stage 1 (Pre-defined + AI-Designed Teams):** 28 curated meta teams (**7 each for Mavuika, Skirk, Nefer, Arlecchino**) + autonomous AI team & rotation designer for all 30 characters.
   - **Stage 2 (User-Personalized):** Live **Enka.Network UID** fetch, **GOOD JSON** upload, or sample roster → ranks **"Best Right Now"** vs **"Highest Ceiling"**.
   - **Stage 3 (Personalized Artifact Switching):** Coordinate-ascent multi-character artifact swapper across showcase + bag artifacts to maximize total 4-character team DPS.

---

## Launch the Web UI

```bash
pip install -r requirements.txt
python3 -m optimizer.cli serve --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser:
- **Teams Tab:** Switch between **Curated Top 7**, **AI-Designed Teams** (with AI rotation time & synergy score), and **Personalized** rankings.
- **Character Analyzer Tab:** Inspect any of the 30 characters with live Level/Constellation/Talent controls, Exact vs AI DPS, ER uptime, substat priority bars, and weakest artifact slot.
- **Artifact Switcher Tab:** Optimize all 20 artifact slots across a 4-character team from your Enka UID, uploaded GOOD JSON, or Sample Roster.
- **Characters & Mechanics Tab (30):** Filter all 30 characters' exact kit mechanics and draft new characters live from the Genshin Impact Wiki.

---

## CLI Commands

```bash
# Run end-to-end CLI demo
python3 -m optimizer.cli demo

# Stage 1 & 2 Teams
python3 -m optimizer.cli teams --carry mavuika
python3 -m optimizer.cli teams --uid 800000001

# Character Build Analysis & Stage 3 Artifact Swaps
python3 -m optimizer.cli analyze mavuika --roster data/sample_roster.json
python3 -m optimizer.cli swap mavuika_1_premium_melt --roster data/sample_roster.json

# Retrain both AI models (MechanicsMLP + TeamSynergyNet)
python3 -m optimizer.cli train --samples 8000 --epochs 180

# Draft a new character from Genshin Impact Wiki
python3 scripts/extract_wiki_data.py "Mavuika" "Skirk" "Nefer" "Arlecchino"
```

---

## Project Structure

```text
genshin_char_optimizer/
├── data/
│   ├── characters.json          # 30 characters with full rotation & kit mechanics
│   ├── artifacts.json           # 19 artifact sets (Natlan, Fontaine, Nod-Krai, Classic)
│   ├── teams.json               # 28 curated top teams (7 each for Mavuika, Skirk, Nefer, Arlecchino)
│   └── sample_roster.json       # Sample user roster + artifact bag for instant demo
├── models/
│   ├── mechanics_mlp.npz        # Pre-trained deep residual character mechanics model
│   └── team_synergy_net.npz     # Pre-trained AI team synergy & rotation time model
├── optimizer/
│   ├── models.py                # Dataclasses for kits, artifacts, builds, teams
│   ├── data_loader.py           # JSON loaders + KQM baseline builder
│   ├── simulator.py             # Exact Genshin rotation & team mechanics engine
│   ├── ml_model.py              # Deep Residual MechanicsMLP + synthetic trainer
│   ├── team_ai.py               # TeamSynergyNet + autonomous AI team designer
│   ├── enka_client.py           # Live Enka.Network API + GOOD JSON parser
│   ├── team_recommender.py      # Stage 1 (Mechanics) + Stage 2 (Personalized)
│   ├── artifact_switcher.py     # Stage 3 multi-character artifact swapper
│   └── cli.py                   # CLI entrypoint (teams, analyze, swap, train, serve, demo)
├── web/
│   ├── app.py                   # FastAPI backend
│   └── static/
│       ├── index.html           # Clean dark-slate dashboard
│       ├── styles.css           # Flat tabular-numeral styling
│       └── app.js               # Frontend controller
├── scripts/
│   └── extract_wiki_data.py     # Live Genshin Wiki MediaWiki API extractor
└── tests/
    └── test_optimizer.py        # Full unit + API test suite
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
