const state = {
  meta: null,
  charMap: {},
  sourceId: null,
  useSample: false,
  teamMode: "curated",
};

const $ = (id) => document.getElementById(id);
const fmtNum = (n) => Number(n || 0).toLocaleString("en-US", { maximumFractionDigits: 1 });

function charPill(cid) {
  const c = state.charMap[cid];
  if (!c) return `<span class="pill">${cid}</span>`;
  return `<span class="pill"><span class="dot el-${c.element}"></span>${c.name}</span>`;
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || "Request failed");
  return data;
}

function updateSourcePill(text) {
  $("active-source").textContent = text;
}

async function init() {
  state.meta = await api("/api/meta");
  state.meta.characters.forEach((c) => { state.charMap[c.id] = c; });

  const m1 = state.meta.models.mechanics_mlp || {};
  const m2 = state.meta.models.team_synergy_net || {};
  $("model-status").textContent =
    `30 chars · 28 curated teams · MechanicsMLP R²=${m1.val_dps_r2 ?? "?"} · TeamSynergyNet R²=${m2.val_team_dps_r2 ?? "?"}`;

  // Populate character & team dropdowns
  const anaChar = $("ana-char");
  const anaTeam = $("ana-team");
  const swapTeam = $("swap-team");

  state.meta.characters.forEach((c) => {
    const opt = document.createElement("option");
    opt.value = c.id;
    opt.textContent = `${c.name} (${c.element} ${c.weapon})`;
    anaChar.appendChild(opt);
  });

  state.meta.teams.forEach((t) => {
    const o1 = document.createElement("option");
    o1.value = t.id;
    o1.textContent = t.name;
    anaTeam.appendChild(o1);

    const o2 = document.createElement("option");
    o2.value = t.id;
    o2.textContent = t.name;
    swapTeam.appendChild(o2);
  });

  bindEvents();
  await loadTeams();
  await runAnalyze();
  renderRoster();
}

function bindEvents() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  document.querySelectorAll("#team-mode-group .seg").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#team-mode-group .seg").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.teamMode = btn.dataset.mode;
      loadTeams();
    });
  });

  $("team-carry").addEventListener("change", loadTeams);
  $("btn-run-analyze").addEventListener("click", runAnalyze);
  $("btn-run-swap").addEventListener("click", runSwap);
  $("roster-search").addEventListener("input", renderRoster);
  $("roster-elem").addEventListener("change", renderRoster);

  $("btn-sample").addEventListener("click", () => {
    state.sourceId = null;
    state.useSample = true;
    updateSourcePill("Mode: Sample Roster");
    loadTeams();
    runAnalyze();
  });

  $("btn-fetch-enka").addEventListener("click", async () => {
    const uid = $("enka-uid").value.trim();
    if (!uid) return;
    updateSourcePill("Fetching Enka UID...");
    try {
      const data = await api(`/api/enka/${encodeURIComponent(uid)}`, { method: "POST" });
      state.sourceId = data.source_id;
      state.useSample = false;
      updateSourcePill(`${data.label} (${data.characters_found.length} chars)`);
      loadTeams();
      runAnalyze();
    } catch (err) {
      updateSourcePill(`Error: ${err.message}`);
    }
  });

  $("good-file").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      const json = JSON.parse(await file.text());
      const data = await api("/api/roster/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label: file.name, data: json }),
      });
      state.sourceId = data.source_id;
      state.useSample = false;
      updateSourcePill(`${data.label} (${data.characters_found.length} chars, ${data.artifact_count} arts)`);
      loadTeams();
      runAnalyze();
    } catch (err) {
      updateSourcePill(`Upload error: ${err.message}`);
    }
  });

  $("btn-wiki-draft").addEventListener("click", async () => {
    const name = $("wiki-name").value.trim();
    if (!name) return;
    const out = $("wiki-output");
    out.classList.remove("hidden");
    out.textContent = `Fetching ${name} from Genshin Impact Wiki...`;
    try {
      const draft = await api("/api/wiki-draft", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ character_name: name }),
      });
      out.textContent = JSON.stringify(draft, null, 2);
    } catch (err) {
      out.textContent = `Error: ${err.message}`;
    }
  });
}

function renderTeamTable(rows, personalized = false) {
  if (!rows || !rows.length) return `<p class="hint">No teams matched.</p>`;
  const trs = rows.map((r, i) => {
    const membersHtml = r.members.map(charPill).join("");
    const rot = r.ai_rotation_time || r.rotation_length;
    const syn = r.ai_synergy_score !== undefined ? `${r.ai_synergy_score}/100` : "—";
    const ownCol = personalized
      ? `<td>${r.fully_owned ? '<span class="badge-ok">Owned</span>' : `<span class="badge-warn">Missing: ${(r.missing_members || []).join(", ")}</span>`}</td>`
      : `<td class="num">${syn}</td>`;

    const sets = r.recommended_sets
      ? Object.entries(r.recommended_sets).map(([c, s]) => `${c}: ${s}`).join(" · ")
      : "";
    const memberDps = Object.entries(r.member_dps || {})
      .map(([c, d]) => `${c}: ${fmtNum(d)}`)
      .join(" | ");

    return `
      <tr>
        <td class="num">${i + 1}</td>
        <td>
          <strong>${r.team_name}</strong>
          <div class="team-note">${r.notes || ""}</div>
          <div class="team-note num">${memberDps}${sets ? ` — Sets: ${sets}` : ""}</div>
        </td>
        <td>${membersHtml}</td>
        <td>${r.archetype}</td>
        <td class="num">${rot}s</td>
        ${ownCol}
        <td class="num"><strong>${fmtNum(r.total_dps)}</strong></td>
      </tr>
    `;
  }).join("");

  return `
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Team &amp; Rotation Breakdown</th>
          <th>Members</th>
          <th>Archetype</th>
          <th>Rot. Time</th>
          <th>${personalized ? "Roster Status" : "AI Synergy"}</th>
          <th>Team DPS</th>
        </tr>
      </thead>
      <tbody>${trs}</tbody>
    </table>
  `;
}

async function loadTeams() {
  const carry = $("team-carry").value;
  const params = new URLSearchParams({
    carry,
    mode: state.teamMode,
    use_sample: String(state.useSample),
  });
  if (state.sourceId) params.set("source_id", state.sourceId);

  const out = $("teams-output");
  out.innerHTML = `<p class="hint">Simulating teams...</p>`;
  try {
    const data = await api(`/api/teams?${params.toString()}`);
    if (data.mode === "personalized") {
      out.innerHTML = `
        <h3 class="section-title">Best Right Now (${data.source_label})</h3>
        ${renderTeamTable(data.best_right_now, true)}
        <h3 class="section-title">Highest Ceiling (Projected Lv90 Talent 9/9/9)</h3>
        ${renderTeamTable(data.highest_ceiling, true)}
      `;
    } else {
      const label = data.mode === "ai"
        ? `AI-Designed Teams & Rotation Timings for ${state.charMap[data.carry]?.name || data.carry}`
        : `Curated Top Teams (${data.teams.length})`;
      out.innerHTML = `<h3 class="section-title">${label}</h3>${renderTeamTable(data.teams, false)}`;
    }
  } catch (err) {
    out.innerHTML = `<p class="badge-bad">${err.message}</p>`;
  }
}

async function runAnalyze() {
  const body = {
    char_id: $("ana-char").value,
    team_id: $("ana-team").value || null,
    source_id: state.sourceId,
    use_sample: state.useSample,
    level: Number($("ana-level").value),
    constellation: Number($("ana-const").value),
    talent_level: Number($("ana-talent").value),
  };
  const out = $("analyze-output");
  try {
    const d = await api("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    const erOk = d.er_actual >= d.er_required;
    const maxGain = Math.max(0.1, ...Object.values(d.substat_marginal_gains));
    const bars = Object.entries(d.substat_marginal_gains)
      .sort((a, b) => b[1] - a[1])
      .map(([k, gain]) => {
        const w = d.ml_stat_weights[k] ?? 0;
        const pct = Math.min(100, (Math.max(0, gain) / maxGain) * 100);
        return `
          <div class="bar-row">
            <span class="num">${k}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span class="num">+${gain.toFixed(2)}% · AI ${w.toFixed(2)}</span>
          </div>
        `;
      }).join("");

    const s = d.effective_stats;
    out.innerHTML = `
      <div class="cards-grid">
        <div class="metric-card">
          <div class="k">Exact Sim Rotation DPS</div>
          <div class="v">${fmtNum(d.estimated_rot_dps)}</div>
          <div class="sub">Full rotation math</div>
        </div>
        <div class="metric-card">
          <div class="k">AI Predicted DPS (MechanicsMLP)</div>
          <div class="v">${fmtNum(d.ml_predicted_dps)}</div>
          <div class="sub">Pre-trained neural surrogate</div>
        </div>
        <div class="metric-card">
          <div class="k">Energy Recharge</div>
          <div class="v ${erOk ? "badge-ok" : "badge-warn"}">${(d.er_actual * 100).toFixed(1)}%</div>
          <div class="sub">Required ${(d.er_required * 100).toFixed(1)}% · Uptime ${(d.er_uptime_factor * 100).toFixed(0)}%</div>
        </div>
        <div class="metric-card">
          <div class="k">Weakest Artifact Slot</div>
          <div class="v">${d.weakest_slot || "N/A"}</div>
          <div class="sub">${(d.set_bonus_active || []).join(", ") || "Baseline"}</div>
        </div>
      </div>

      <div class="two-col">
        <div class="box">
          <h3 class="section-title" style="margin-top:0">Substat Priority (% DPS per Roll &amp; AI Weight)</h3>
          ${bars}
        </div>
        <div class="box">
          <h3 class="section-title" style="margin-top:0">Effective Combat Stats</h3>
          <p class="num">
            ATK ${Math.round(s.atk)} · HP ${Math.round(s.hp)} · DEF ${Math.round(s.def)}<br/>
            CR ${(s.crit_rate * 100).toFixed(1)}% · CD ${(s.crit_dmg * 100).toFixed(1)}% · EM ${Math.round(s.em)} · DMG% ${(s.dmg_pct * 100).toFixed(1)}%
          </p>
          <h3 class="section-title">Recommendations</h3>
          <ul class="rec-list">${d.recommendations.map((r) => `<li>${r}</li>`).join("")}</ul>
        </div>
      </div>
    `;
  } catch (err) {
    out.innerHTML = `<p class="badge-bad">${err.message}</p>`;
  }
}

async function runSwap() {
  const out = $("swap-output");
  out.innerHTML = `<p class="hint">Optimizing multi-character artifact swaps...</p>`;
  try {
    const d = await api("/api/swap", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        team_id: $("swap-team").value,
        source_id: state.sourceId,
        use_sample: state.useSample || !state.sourceId,
      }),
    });

    const rows = d.swaps.length
      ? d.swaps.map((sw) => `
          <tr>
            <td>${sw.slot}</td>
            <td class="num">${sw.artifact_id}</td>
            <td>${sw.set_key}</td>
            <td class="num">${sw.main_stat}</td>
            <td>${sw.from} → <strong>${sw.to}</strong></td>
          </tr>
        `).join("")
      : `<tr><td colspan="5">Current artifact assignment is already optimal for this pool.</td></tr>`;

    out.innerHTML = `
      <div class="cards-grid">
        <div class="metric-card">
          <div class="k">Before Team DPS</div>
          <div class="v">${fmtNum(d.before_dps)}</div>
          <div class="sub">Source: ${d.source_label}</div>
        </div>
        <div class="metric-card">
          <div class="k">After Team DPS</div>
          <div class="v badge-ok">${fmtNum(d.after_dps)}</div>
          <div class="sub">${d.gain_pct >= 0 ? "+" : ""}${d.gain_pct.toFixed(2)}% improvement</div>
        </div>
        <div class="metric-card">
          <div class="k">Swaps Suggested</div>
          <div class="v">${d.swaps.length}</div>
          <div class="sub">Zero duplicate artifact conflicts</div>
        </div>
      </div>
      <table>
        <thead>
          <tr><th>Slot</th><th>Artifact ID</th><th>Set</th><th>Main Stat</th><th>Move</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  } catch (err) {
    out.innerHTML = `<p class="badge-bad">${err.message}</p>`;
  }
}

function renderRoster() {
  const q = $("roster-search").value.trim().toLowerCase();
  const el = $("roster-elem").value;
  const list = state.meta.characters.filter((c) => {
    if (el && c.element !== el) return false;
    if (!q) return true;
    return c.name.toLowerCase().includes(q) || c.tags.join(" ").includes(q) || c.role.includes(q);
  });

  const rows = list.map((c) => `
    <tr>
      <td>${charPill(c.id)}</td>
      <td>${c.role}</td>
      <td class="num">${c.scaling_stat.toUpperCase()}</td>
      <td class="num">${c.field_time}s</td>
      <td class="num">${c.skill_cd}s / ${c.burst_cd}s</td>
      <td class="num">${c.burst_cost === 0 ? "Special" : c.burst_cost}</td>
      <td class="num">${c.particles_per_rot}</td>
      <td class="num">${Math.round(c.icd_reactable_ratio * 100)}%</td>
      <td><span class="team-note">${c.tags.join(", ")}</span></td>
    </tr>
  `).join("");

  $("roster-output").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Character</th><th>Role</th><th>Scale</th><th>Field</th>
          <th>E / Q CD</th><th>Burst Cost</th><th>Particles</th><th>ICD React</th><th>Mechanic Tags</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

init();
