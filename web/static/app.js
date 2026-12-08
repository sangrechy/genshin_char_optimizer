const state = {
  meta: null,
  charMap: {},
  sourceId: null,
  useSample: false,
  teamMode: "curated",
};

const $ = (id) => document.getElementById(id);
const fmt = (n) => Math.round(Number(n || 0)).toLocaleString("en-US");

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

async function init() {
  state.meta = await api("/api/meta");
  state.meta.characters.forEach((c) => { state.charMap[c.id] = c; });

  const m1 = state.meta.models.mechanics_mlp || {};
  $("model-status").textContent = `${state.meta.characters.length} chars · AI R²=${m1.val_dps_r2 ?? "?"}`;

  // Global character selector: 4 flagship carries first, then other 16 main DPS, then supports
  const flagship = ["mavuika", "skirk", "nefer", "arlecchino"];
  const ordered = [
    ...flagship.filter((id) => state.charMap[id]),
    ...state.meta.characters.filter((c) => c.role === "main_dps" && !flagship.includes(c.id)).map((c) => c.id),
    ...state.meta.characters.filter((c) => c.role !== "main_dps").map((c) => c.id),
  ];

  const activeSel = $("active-char");
  const ptSels = [$("pt-m2"), $("pt-m3"), $("pt-m4")];
  ordered.forEach((cid) => {
    const c = state.charMap[cid];
    const o = document.createElement("option");
    o.value = cid;
    o.textContent = `${c.name} · ${c.element} ${c.weapon}`;
    activeSel.appendChild(o);

    ptSels.forEach((s) => {
      const po = document.createElement("option");
      po.value = cid;
      po.textContent = `${c.name} (${c.element})`;
      s.appendChild(po);
    });
  });

  $("pt-m2").value = "citlali";
  $("pt-m3").value = "xilonen";
  $("pt-m4").value = "bennett";

  const swapSel = $("swap-team");
  state.meta.teams.forEach((t) => {
    const o = document.createElement("option");
    o.value = t.id;
    o.textContent = t.name;
    swapSel.appendChild(o);
  });

  bindEvents();
  await refreshAll();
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

  $("active-char").addEventListener("change", refreshAll);
  $("btn-run-analyze").addEventListener("click", runAnalyze);
  $("btn-run-swap").addEventListener("click", runSwap);
  $("roster-search").addEventListener("input", renderRoster);
  $("roster-elem").addEventListener("change", renderRoster);

  $("btn-sample").addEventListener("click", () => {
    state.sourceId = null;
    state.useSample = true;
    $("active-source").textContent = "Demo Roster";
    refreshAll();
  });

  $("btn-fetch-enka").addEventListener("click", async () => {
    const uid = $("enka-uid").value.trim();
    if (!uid) return;
    $("active-source").textContent = "Loading UID...";
    try {
      const d = await api(`/api/enka/${encodeURIComponent(uid)}`, { method: "POST" });
      state.sourceId = d.source_id;
      state.useSample = false;
      $("active-source").textContent = d.label;
      refreshAll();
    } catch (err) {
      $("active-source").textContent = `Error: ${err.message}`;
    }
  });

  $("good-file").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      const d = await api("/api/roster/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label: file.name, data: JSON.parse(await file.text()) }),
      });
      state.sourceId = d.source_id;
      state.useSample = false;
      $("active-source").textContent = `${d.label} (${d.artifact_count} arts)`;
      refreshAll();
    } catch (err) {
      $("active-source").textContent = `Error: ${err.message}`;
    }
  });

  $("btn-save-player-team").addEventListener("click", async () => {
    const carry = $("active-char").value;
    const members = [carry, $("pt-m2").value, $("pt-m3").value, $("pt-m4").value];
    const name = $("pt-name").value.trim() || `${state.charMap[carry].name} Custom`;
    try {
      await api("/api/player-teams", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, carry_id: carry, members }),
      });
      $("pt-name").value = "";
      loadTeams();
    } catch (err) {
      $("teams-output").innerHTML = `<p class="bad">${err.message}</p>`;
    }
  });

  $("btn-wiki-draft").addEventListener("click", async () => {
    const name = $("wiki-name").value.trim();
    if (!name) return;
    const out = $("wiki-output");
    out.classList.remove("hidden");
    out.textContent = `Fetching ${name}...`;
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

async function refreshAll() {
  const cid = $("active-char").value;
  // Sync swap team dropdown to the first matching team for this carry
  const match = state.meta.teams.find((t) => t.carry_id === cid || t.members.includes(cid));
  if (match) $("swap-team").value = match.id;
  await Promise.all([loadTeams(), runAnalyze()]);
}

function jumpToSwap(teamId) {
  $("swap-team").value = teamId;
  document.querySelector('.tab[data-tab="build"]').click();
  runSwap();
}

function renderTeamCards(rows, personalized = false) {
  if (!rows || !rows.length) {
    return `<div class="card"><span class="meta-text">No teams yet for this character in this view. Try "AI Best Teams" or save a custom team.</span></div>`;
  }
  return rows.map((r, i) => {
    const rot = r.ai_rotation_time || r.rotation_length;
    const membersHtml = r.members.map(charPill).join("");
    const memberDps = Object.entries(r.member_dps || {}).map(([c, d]) => `${c}: ${fmt(d)}`).join(" · ");
    const erText = Object.entries(r.member_er || {}).map(([c, [a, req]]) => `${c}: ${a}%/${req}%`).join(" · ");
    const statusBadge = personalized
      ? (r.fully_owned ? `<span class="ok">Owned</span>` : `<span class="warn">Missing: ${(r.missing_members || []).join(", ")}</span>`)
      : (r.ai_synergy_score ? `<span class="rot-val">Synergy ${r.ai_synergy_score}/100</span>` : "");
    const canSwap = state.meta.teams.some((t) => t.id === r.team_id) || r.source === "player";

    return `
      <div class="team-card">
        <div class="team-top">
          <div class="team-title-row">
            <span class="rank-num">#${i + 1}</span>
            <span class="team-name">${r.team_name}</span>
            <span class="arch-tag">${r.archetype}</span>
          </div>
          <div class="team-metrics">
            ${statusBadge}
            <span class="rot-val">${rot}s rot</span>
            <span class="dps-val">${fmt(r.total_dps)} DPS</span>
          </div>
        </div>
        <div class="team-mid">
          <div>${membersHtml}</div>
          ${canSwap ? `<button class="btn sm" onclick="jumpToSwap('${r.team_id}')">Optimize Artifacts</button>` : ""}
        </div>
        <div class="team-note">${r.notes || ""}</div>
        <details class="team-details">
          <summary>Rotation breakdown &amp; ER</summary>
          <div class="details-body num">
            <div>DPS Split: ${memberDps}</div>
            <div>ER (Actual / Req): ${erText}</div>
          </div>
        </details>
      </div>
    `;
  }).join("");
}

async function loadTeams() {
  const cid = $("active-char").value;
  $("player-team-builder").classList.toggle("hidden", state.teamMode !== "player");
  const out = $("teams-output");
  out.innerHTML = `<span class="meta-text">Calculating...</span>`;

  try {
    if (state.teamMode === "player") {
      const d = await api(`/api/player-teams?carry=${encodeURIComponent(cid)}`);
      $("teams-caption").textContent = `${d.teams.length} saved`;
      out.innerHTML = renderTeamCards(d.teams, false);
      return;
    }

    const params = new URLSearchParams({ carry: cid, mode: state.teamMode, use_sample: String(state.useSample) });
    if (state.sourceId) params.set("source_id", state.sourceId);
    const d = await api(`/api/teams?${params.toString()}`);

    if (d.mode === "personalized") {
      $("teams-caption").textContent = d.source_label;
      out.innerHTML = `
        <div class="meta-text" style="margin-bottom:6px">BEST RIGHT NOW</div>
        ${renderTeamCards(d.best_right_now.slice(0, 5), true)}
        <div class="meta-text" style="margin:14px 0 6px">HIGHEST CEILING (LV90)</div>
        ${renderTeamCards(d.highest_ceiling.slice(0, 5), true)}
      `;
    } else {
      $("teams-caption").textContent = `${d.teams.length} teams`;
      out.innerHTML = renderTeamCards(d.teams, false);
    }
  } catch (err) {
    out.innerHTML = `<p class="bad">${err.message}</p>`;
  }
}

async function runAnalyze() {
  const cid = $("active-char").value;
  const out = $("analyze-output");
  try {
    const d = await api("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        char_id: cid,
        source_id: state.sourceId,
        use_sample: state.useSample,
        level: Number($("ana-level").value),
        constellation: Number($("ana-const").value),
        talent_level: Number($("ana-talent").value),
      }),
    });

    const erOk = d.er_actual >= d.er_required;
    const sortedGains = Object.entries(d.substat_marginal_gains).sort((a, b) => b[1] - a[1]);
    const maxG = Math.max(0.1, sortedGains[0][1]);
    const bars = sortedGains.slice(0, 5).map(([k, g]) => `
      <div class="bar-row">
        <span class="num">${k}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, (Math.max(0, g) / maxG) * 100).toFixed(0)}%"></div></div>
        <span class="num">+${g.toFixed(2)}% / roll</span>
      </div>
    `).join("");

    out.innerHTML = `
      <div class="stat-row">
        <div class="mini-stat"><div class="k">Rotation DPS</div><div class="v">${fmt(d.estimated_rot_dps)}</div></div>
        <div class="mini-stat"><div class="k">ER Status</div><div class="v ${erOk ? "ok" : "warn"}">${(d.er_actual * 100).toFixed(0)}% / ${(d.er_required * 100).toFixed(0)}%</div></div>
        <div class="mini-stat"><div class="k">Weakest Slot</div><div class="v">${d.weakest_slot || "—"}</div></div>
      </div>
      <div class="meta-text" style="margin-bottom:8px">SUBSTAT PRIORITY (NEXT ROLL)</div>
      ${bars}
      <div class="team-note" style="margin-top:12px">${d.recommendations.join(" · ")}</div>
    `;
  } catch (err) {
    out.innerHTML = `<p class="bad">${err.message}</p>`;
  }
}

async function runSwap() {
  const out = $("swap-output");
  out.innerHTML = `<span class="meta-text">Optimizing swaps...</span>`;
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

    const items = d.swaps.length
      ? d.swaps.map((sw) => `
          <div class="swap-item">
            <span><strong>${sw.slot}</strong> · ${sw.set_key} (${sw.main_stat})</span>
            <span class="num">${sw.from} → <strong>${sw.to}</strong></span>
          </div>
        `).join("")
      : `<div class="meta-text">Already optimal for this artifact pool.</div>`;

    out.innerHTML = `
      <div class="stat-row">
        <div class="mini-stat"><div class="k">Before</div><div class="v">${fmt(d.before_dps)}</div></div>
        <div class="mini-stat"><div class="k">After</div><div class="v ok">${fmt(d.after_dps)}</div></div>
        <div class="mini-stat"><div class="k">Gain</div><div class="v ok">+${d.gain_pct.toFixed(1)}%</div></div>
      </div>
      ${items}
    `;
  } catch (err) {
    out.innerHTML = `<p class="bad">${err.message}</p>`;
  }
}

function showCharDetail(cid) {
  const c = state.charMap[cid];
  if (!c) return;
  const d = $("char-detail-drawer");
  d.classList.remove("hidden");
  d.innerHTML = `
    <div class="card-head">
      <div>${charPill(c.id)} <strong>${c.weapon}</strong> · ${c.role} · Restriction: <span class="num">${c.team_restriction}</span></div>
      <button class="btn sm" onclick="document.getElementById('char-detail-drawer').classList.add('hidden')">Close</button>
    </div>
    <p class="team-note" style="margin-top:0">${c.wiki_summary}</p>
    <div class="stat-row">
      <div class="mini-stat">
        <div class="k">Gauge &amp; ICD</div>
        <div class="meta-text num">${c.elemental_gauge_units}U · ${c.icd_hits === 0 ? "No ICD" : `${c.icd_hits}h/${c.icd_seconds}s`} · ${c.hits_per_rotation} hits</div>
      </div>
      <div class="mini-stat">
        <div class="k">Motion Values</div>
        <div class="meta-text num">NA ${c.na_combo_mv} · CA ${c.ca_combo_mv} · E ${c.skill_rot_mv} · Q ${c.burst_rot_mv}</div>
      </div>
      <div class="mini-stat">
        <div class="k">Energy &amp; Defense</div>
        <div class="meta-text num">Cost ${c.burst_cost} (${c.special_resource_name}) · ${c.particles_per_rot}p · Poise ${c.interruption_res}</div>
      </div>
    </div>
  `;
}

function renderRoster() {
  const q = $("roster-search").value.trim().toLowerCase();
  const el = $("roster-elem").value;
  const list = state.meta.characters.filter((c) => {
    if (el && c.element !== el) return false;
    if (!q) return true;
    return c.name.toLowerCase().includes(q) || c.tags.join(" ").includes(q);
  });

  const rows = list.map((c) => `
    <tr style="cursor:pointer" onclick="showCharDetail('${c.id}')">
      <td>${charPill(c.id)}</td>
      <td>${c.role}</td>
      <td class="num">${c.scaling_stat.toUpperCase()}</td>
      <td class="num">${c.field_time}s</td>
      <td class="num">${c.burst_cost === 0 ? c.special_resource_name : c.burst_cost}</td>
      <td class="num">${c.icd_hits === 0 ? "No ICD" : `${c.icd_hits}h/${c.icd_seconds}s`}</td>
      <td class="meta-text">${c.team_restriction !== "none" ? c.team_restriction : "—"}</td>
    </tr>
  `).join("");

  $("roster-output").innerHTML = `
    <table>
      <thead><tr><th>Character</th><th>Role</th><th>Scale</th><th>Field</th><th>Resource</th><th>ICD</th><th>Restriction</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

window.jumpToSwap = jumpToSwap;
window.showCharDetail = showCharDetail;
init();
