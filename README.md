# Genshin Character & Team Optimizer (`genshin_char_optimizer`)

A **mechanics-aware Genshin Impact character, team, and artifact optimizer** with a clean dark-slate **Web UI (FastAPI)** and **two pre-trained neural networks**:

1. **Exact 64-Parameter Rotation & Game Mechanics Simulator** — models **60 characters** (20 Main DPS + 40 supports/sub-DPS/sustains) with **64 real combat parameters each**: Elemental Gauge Units (1U/1.5U/2U), ICD hits & seconds, hits/rotation, NA/CA/Skill/Burst MV split, additive base damage (quills/plunge/Pale Hymn), DEF shred/ignore, buff uptime, off-field uptime, infusion-on-swap, external-heal flag, flat/team energy refunds, HP drain/heal flux, interruption resistance, innate passives, Nightsoul / Fighting Spirit, Serpent's Subtlety, Nod-Krai Moonsign Lunar-Bloom & Lunar-Charged, Bond of Life, Burning, and Overload restrictions.
2. **Dual Pre-trained AI Models (Pure-NumPy Deep Residual Networks, zero GPU needed)**:
   - **`MechanicsMLP`** (`models/mechanics_mlp.npz`, 34 → 128 → 64 → 64(res) → 32 → 8, SiLU + AdamW + Cosine LR, trained on 10,000 rotation simulations across all 60 characters):
     - Validation Rotation DPS **$R^2 = 0.981$**
     - Validation Substat Importance Weights **$R^2 = 0.982$**
   - **`TeamSynergyNet`** (`models/team_synergy_net.npz`, 44 → 128 → 64 → 32 → 3, trained on 5,000+ 4-character comps across all 60 characters):
     - Autonomously detects **Max-DPS teams** from component mechanics, buffs, reactions, and restrictions for **all 20 Main DPS carries**
     - Predicts **Team DPS**, **AI Optimal Rotation Time (s)** ($R^2 = 0.880$), and **AI Synergy Score (0–100)** ($R^2 = 0.872$)
3. **4-Mode Team System + Clean Web UI**:
   - **Net Recommended (108 curated meta teams):** 7 top teams each for **Mavuika, Skirk, Nefer, Arlecchino**, plus 5 curated meta teams each for the other **16 Main DPS carries** (Neuvillette, Clorinde, Navia, Kinich, Mualani, Chasca, Varesa, Alhaitham, Hu Tao, Raiden Shogun, Ayaka, Xiao, Wanderer, Lyney, Wriothesley, Flins).
   - **AI-Detected Max Teams:** Neural net + fast mechanic-affinity search detects max-DPS comps + optimal rotation times across all 60 characters in ~120ms.
   - **Player Recommended:** Build, save, and AI-score your own custom 4-character teams right in the Web UI (`data/player_teams.json`).
   - **My Roster + Stage 3 Artifact Switcher:** Live **Enka.Network UID** fetch or **GOOD JSON** upload → personalized "Best Right Now" vs "Highest Ceiling" + multi-character artifact swapper.

---

## Launch the Web UI

```bash
pip install -r requirements.txt
python3 -m optimizer.cli serve --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser:
- **Teams Tab:** Switch between **Net Recommended (108)**, **AI-Detected Max**, **Player Recommended** (custom team builder), and **My Roster** across all 20 Main DPS carries.
- **Character Analyzer Tab:** Inspect any of the 60 characters with live Level/Constellation/Talent controls, Exact vs AI DPS, ER uptime, substat priority bars, and weakest artifact slot.
- **Artifact Switcher Tab:** Optimize all 20 artifact slots across any 4-character team from your Enka UID, uploaded GOOD JSON, or Sample Roster.
- **Characters & Mechanics Tab (60):** Click any character row to inspect all **64 combat mechanics parameters**, plus draft new characters live from the Genshin Impact Wiki.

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
