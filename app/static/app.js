/* Sovereign Agent OS — Zero-CDN Interactive Control Plane Frontend */
(() => {
  "use strict";

  const state = {
    mode: "plain", // "plain" | "tech"
    currentRunId: null,
    currentRun: null,
    streamedNodes: [],
    includeNoise: true,
    eventSource: null,
    atlasLoaded: false,
    ledgerLoaded: false,
    whatIfLoaded: false,
  };

  function getHeaders(extra = {}) {
    const headers = { ...extra };
    const keyEl = document.getElementById("api-key-input");
    const key = keyEl ? keyEl.value.trim() : "";
    if (key) {
      headers["X-API-Key"] = key;
    }
    return headers;
  }

  async function apiFetch(url, options = {}) {
    const opts = {
      ...options,
      headers: getHeaders(options.headers || {}),
    };
    const resp = await fetch(url, opts);
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const err = await resp.json();
        detail = err.detail || detail;
      } catch (_) {
        // ignore JSON parse errors
      }
      throw new Error(detail);
    }
    return resp;
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function applyLanguageMode() {
    const isPlain = state.mode === "plain";
    document.getElementById("btn-mode-plain").classList.toggle("active", isPlain);
    document.getElementById("btn-mode-tech").classList.toggle("active", !isPlain);

    document.querySelectorAll("[data-plain][data-tech]").forEach((el) => {
      el.textContent = isPlain ? el.getAttribute("data-plain") : el.getAttribute("data-tech");
    });

    if (state.currentRun) {
      renderSwimlane();
      renderBrief();
      renderFirewall();
      renderHunks();
    }
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.getAttribute("data-tab") === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });

    if (tabName === "whatif" && !state.whatIfLoaded) {
      evaluateWhatIf();
    }
    if (tabName === "atlas") {
      if (!state.atlasLoaded) loadAtlas();
      if (!state.ledgerLoaded) loadLedger();
    }
  }

  async function loadHealth() {
    const pill = document.getElementById("health-pill");
    const text = document.getElementById("health-text");
    try {
      const resp = await apiFetch("/api/health");
      const data = await resp.json();
      pill.className = "pill pill-emerald";
      text.textContent =
        state.mode === "plain"
          ? `Live · Ledger Safe (${data.master_db_journal_mode}, ${data.wal_sidecars} sidecars)`
          : `OK v${data.version} · journal=${data.master_db_journal_mode} · wal=${data.wal_sidecars} · auth=${data.auth_mode}`;
    } catch (err) {
      pill.className = "pill pill-rose";
      text.textContent = `Offline: ${err.message}`;
    }
  }

  async function launchRun() {
    const btn = document.getElementById("btn-run-agent");
    const scenario = document.getElementById("scenario-select").value;
    const task = document.getElementById("task-input").value.trim();
    const ssePill = document.getElementById("sse-status-pill");

    btn.disabled = true;
    ssePill.className = "pill pill-accent";
    ssePill.textContent = state.mode === "plain" ? "Running..." : "POST /api/runs...";

    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }

    try {
      const resp = await apiFetch("/api/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenario, task: task || null }),
      });
      const data = await resp.json();
      state.currentRunId = data.run_id;
      state.currentRun = data;
      state.streamedNodes = [];

      renderRunKPIs();
      renderBrief();
      renderFirewall();
      renderHunks();
      startEventStream(data.run_id);
    } catch (err) {
      ssePill.className = "pill pill-rose";
      ssePill.textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  function startEventStream(runId) {
    const ssePill = document.getElementById("sse-status-pill");
    ssePill.className = "pill pill-accent";
    ssePill.textContent = state.mode === "plain" ? "Streaming live..." : `SSE ${runId}`;

    const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);
    state.eventSource = es;

    es.addEventListener("swimlane_node", (ev) => {
      try {
        const node = JSON.parse(ev.data);
        state.streamedNodes.push(node);
        renderSwimlane();
      } catch (_) {
        // ignore parse error
      }
    });

    es.addEventListener("run_completed", () => {
      ssePill.className = "pill pill-emerald";
      ssePill.textContent = state.mode === "plain" ? "Stream Complete" : `SSE Done (${runId})`;
      es.close();
      state.eventSource = null;
    });

    es.onerror = () => {
      if (state.streamedNodes.length === 0 && state.currentRun && state.currentRun.swimlane) {
        state.streamedNodes = state.currentRun.swimlane.nodes || [];
        renderSwimlane();
      }
      ssePill.className = "pill pill-emerald";
      ssePill.textContent = state.mode === "plain" ? "Loaded" : `Loaded (${runId})`;
      es.close();
      state.eventSource = null;
    };
  }

  function renderRunKPIs() {
    const r = state.currentRun;
    if (!r) return;
    document.getElementById("kpi-omissions").textContent = String(r.callback_omissions_count ?? 0);
    document.getElementById("kpi-blocks").textContent = String(r.firewall_blocks ?? 0);
    document.getElementById("kpi-hunks").textContent = String((r.ranked_hunks || []).length);
    const ratio = r.swimlane ? Number(r.swimlane.compression_ratio || 1).toFixed(2) + "x" : "—";
    document.getElementById("kpi-compression").textContent = ratio;
  }

  function badgeForNodeKind(kind) {
    if (kind === "CALLBACK_OMITTED") {
      return {
        cls: "pill-emerald",
        plain: "Fast-Track Verified (No AI Wait)",
        tech: "CALLBACK_OMITTED",
      };
    }
    if (kind === "FIREWALL_BLOCK") {
      return {
        cls: "pill-rose",
        plain: "Safety Gate Blocked",
        tech: "FIREWALL_BLOCK",
      };
    }
    if (kind === "ROUTINE_NOISE_PILL") {
      return {
        cls: "pill-violet",
        plain: "Folded Routine Steps",
        tech: "ROUTINE_NOISE_PILL",
      };
    }
    return {
      cls: "pill-accent",
      plain: kind.replace(/_/g, " "),
      tech: kind,
    };
  }

  function renderSwimlane() {
    const container = document.getElementById("swimlane-list");
    const rawNodes =
      state.streamedNodes.length > 0
        ? state.streamedNodes
        : (state.currentRun && state.currentRun.swimlane && state.currentRun.swimlane.nodes) || [];

    const nodes = state.includeNoise
      ? rawNodes
      : rawNodes.filter((n) => n.kind !== "ROUTINE_NOISE_PILL");

    if (!nodes.length) {
      container.innerHTML = '<div class="empty-state">No swimlane events to show.</div>';
      return;
    }

    const isPlain = state.mode === "plain";
    container.innerHTML = nodes
      .map((n) => {
        const badge = badgeForNodeKind(n.kind || "EVENT");
        const meta = n.metadata || {};
        let techLine = "";
        if (!isPlain) {
          const parts = [];
          if (meta.certificate_sha256) parts.push(`cert=${String(meta.certificate_sha256).slice(0, 14)}...`);
          if (meta.complete_task_tokens_saved) parts.push(`tokens_saved=${meta.complete_task_tokens_saved}`);
          if (meta.reason) parts.push(`reason=${meta.reason}`);
          if (n.raw_event_indices && n.raw_event_indices.length) {
            parts.push(`events=[${n.raw_event_indices.join(",")}]`);
          }
          if (parts.length) {
            techLine = `<div class="node-meta">${escapeHtml(parts.join(" · "))}</div>`;
          }
        } else if (n.kind === "CALLBACK_OMITTED" && meta.complete_task_tokens_saved) {
          techLine = `<div class="node-meta">Saved ~${escapeHtml(meta.complete_task_tokens_saved)} tokens with a tamper-proof receipt.</div>`;
        }

        return `
          <div class="swimlane-node kind-${escapeHtml(n.kind)}">
            <div class="node-top">
              <span class="node-title">${escapeHtml(n.title || n.kind)}</span>
              <span class="pill ${badge.cls}">${escapeHtml(isPlain ? badge.plain : badge.tech)}</span>
            </div>
            <div class="node-body">${escapeHtml(n.plain_summary || "")}</div>
            ${techLine}
          </div>
        `;
      })
      .join("");
  }

  function renderBrief() {
    const body = document.getElementById("brief-body");
    const badge = document.getElementById("brief-badge");
    const r = state.currentRun;
    if (!r || !r.brief) return;

    const b = r.brief;
    const isPlain = state.mode === "plain";
    const jargonCount = Array.isArray(b.jargon_violations)
      ? b.jargon_violations.length
      : Number(b.jargon_violations || 0);
    badge.className = b.passes_readability_guard ? "pill pill-emerald" : "pill pill-amber";
    badge.textContent = isPlain
      ? b.passes_readability_guard
        ? "Easy-to-Read Verified"
        : "Review Needed"
      : `avg=${Number(b.avg_sentence_words || 0).toFixed(1)}w · jargon=${jargonCount}`;

    const rows = [
      { plain: "Headline", tech: "brief.headline", val: b.headline },
      { plain: "What Changed", tech: "brief.what_changed", val: b.what_changed },
      { plain: "What Proved It", tech: "brief.what_proved_it", val: b.what_proved_it },
      { plain: "Cost vs. Old Way", tech: "brief.cost_vs_baseline", val: b.cost_vs_baseline },
      { plain: "Riskiest Spot", tech: "brief.top_risky_spot", val: b.top_risky_spot },
    ];

    if (!isPlain) {
      rows.push({
        plain: "Report SHA-256",
        tech: "report_sha256",
        val: r.report_sha256 || "—",
      });
    }

    body.innerHTML = rows
      .map(
        (row) => `
          <div class="brief-row">
            <div class="brief-row-label">${escapeHtml(isPlain ? row.plain : row.tech)}</div>
            <div>${escapeHtml(row.val || "—")}</div>
          </div>
        `
      )
      .join("");
  }

  function renderFirewall() {
    const body = document.getElementById("firewall-body");
    const r = state.currentRun;
    if (!r) return;

    const decisions = r.firewall_decisions || [];
    const isPlain = state.mode === "plain";
    const itemsHtml = decisions
      .map((d) => {
        const allowed = Boolean(d.allowed);
        const cls = allowed ? "pill-emerald" : "pill-rose";
        const label = allowed ? (isPlain ? "Allowed" : "ALLOWED") : isPlain ? "Blocked" : "BLOCKED";
        const reason = isPlain
          ? d.reason === "missing_idempotency_key"
            ? "Missing unique receipt key"
            : d.reason === "duplicate_idempotency_key"
              ? "Duplicate payment blocked"
              : d.reason || "Verified"
          : `${d.reason || "ok"}${d.idempotency_key ? ` (key=${d.idempotency_key})` : ""}`;
        return `
          <div class="firewall-item">
            <div>
              <strong>${escapeHtml(d.action_name)}</strong>
              <div class="muted small">${escapeHtml(reason)}</div>
            </div>
            <span class="pill ${cls}">${escapeHtml(label)}</span>
          </div>
        `;
      })
      .join("");

    const egress = r.redacted_egress_demo || {};
    const egressHtml = `
      <div class="firewall-item">
        <div>
          <strong>${isPlain ? "Secret Shield Check" : "ActionFirewall.redact_egress"}</strong>
          <div class="node-meta">${escapeHtml(egress.redacted_text || "")}</div>
        </div>
        <span class="pill pill-emerald">${escapeHtml(egress.redacted_count ?? 0)} redacted</span>
      </div>
    `;

    body.innerHTML = itemsHtml + egressHtml;
  }

  function riskPillClass(tier) {
    if (tier === "CRITICAL" || tier === "HIGH") return "pill-rose";
    if (tier === "MEDIUM") return "pill-amber";
    return "pill-emerald";
  }

  function renderHunks() {
    const container = document.getElementById("hunks-container");
    const applyBtn = document.getElementById("btn-apply-approved");
    const r = state.currentRun;
    if (!r || !r.ranked_hunks || !r.ranked_hunks.length) {
      container.innerHTML = '<div class="empty-state">No staged hunks yet. Run an agent task in Tab 1.</div>';
      applyBtn.disabled = true;
      return;
    }

    const anyApproved = r.ranked_hunks.some((h) => h.decision === "approved" || h.decision === "edited");
    applyBtn.disabled = !anyApproved;
    const isPlain = state.mode === "plain";

    container.innerHTML = r.ranked_hunks
      .map((h) => {
        const br = h.blast_radius || {};
        const callers = (br.callers || []).join(", ") || "None";
        const callees = (br.callees || []).join(", ") || "None";
        const tests = (br.impacted_tests || []).join(", ") || "None";
        const tags = (h.surface_tags || []).map((t) => `<span class="pill pill-violet">${escapeHtml(t)}</span>`).join(" ");

        const diffLines = [
          ...(h.removed_lines || []).map((l) => `<div class="diff-line diff-del">- ${escapeHtml(l)}</div>`),
          ...(h.added_lines || []).map((l) => `<div class="diff-line diff-add">+ ${escapeHtml(l)}</div>`),
        ].join("");

        const decCls =
          h.decision === "approved" || h.decision === "edited"
            ? "pill-emerald"
            : h.decision === "rejected"
              ? "pill-rose"
              : "pill-amber";

        return `
          <div class="hunk-card">
            <div class="hunk-header">
              <div>
                <span class="hunk-file">${escapeHtml(h.file_path)}</span>
                <span class="muted small"> (${escapeHtml(h.hunk_id)})</span>
              </div>
              <div class="action-row">
                <span class="pill ${riskPillClass(h.risk_tier)}">${escapeHtml(h.risk_tier)} · ${escapeHtml(h.risk_score)}/100</span>
                <span class="pill ${decCls}">${escapeHtml(h.decision || "pending")}</span>
              </div>
            </div>

            <div class="small">${escapeHtml(h.plain_explanation || "")}</div>
            <div class="action-row" style="margin-top:8px;">${tags}</div>

            <div class="blast-grid">
              <div><div class="muted">${isPlain ? "Code Symbol" : "blast_radius.symbol"}</div><strong>${escapeHtml(br.symbol || "module")}</strong></div>
              <div><div class="muted">${isPlain ? "Called By" : "blast_radius.callers"}</div><strong>${escapeHtml(callers)}</strong></div>
              <div><div class="muted">${isPlain ? "Calls Into" : "blast_radius.callees"}</div><strong>${escapeHtml(callees)}</strong></div>
              <div><div class="muted">${isPlain ? "Tests Affected" : "blast_radius.impacted_tests"}</div><strong>${escapeHtml(tests)}</strong></div>
            </div>

            <div class="diff-box">${diffLines || '<div class="diff-line diff-ctx">(No line preview)</div>'}</div>

            <div class="action-row">
              <button class="btn btn-emerald btn-sm" data-hunk-action="approve" data-hunk-id="${escapeHtml(h.hunk_id)}">Approve</button>
              <button class="btn btn-rose btn-sm" data-hunk-action="reject" data-hunk-id="${escapeHtml(h.hunk_id)}">Reject</button>
            </div>
          </div>
        `;
      })
      .join("");

    container.querySelectorAll("[data-hunk-action]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const action = btn.getAttribute("data-hunk-action");
        const hunkId = btn.getAttribute("data-hunk-id");
        submitHunkReview({ hunk_id: hunkId, action, apply_now: false });
      });
    });
  }

  async function submitHunkReview(payload) {
    if (!state.currentRunId) return;
    const banner = document.getElementById("apply-banner");
    try {
      const resp = await apiFetch(`/api/runs/${encodeURIComponent(state.currentRunId)}/approve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      state.currentRun.ranked_hunks = data.ranked_hunks;
      renderHunks();

      if (data.apply_report) {
        const rep = data.apply_report;
        banner.className = rep.ok ? "banner" : "banner error";
        banner.textContent = rep.ok
          ? `Applied ${rep.applied_hunk_ids.length} hunk(s) safely to isolated workspace (${rep.changed_files.join(", ")}).`
          : `Apply blocked: ${rep.error || rep.blocked_reason}`;
      } else {
        banner.className = "banner";
        banner.textContent = `Updated ${payload.hunk_id}: ${payload.action}.`;
      }
    } catch (err) {
      banner.className = "banner error";
      banner.textContent = `Review failed: ${err.message}`;
    }
  }

  async function evaluateWhatIf() {
    const maxWallClock = Number(document.getElementById("slider-wallclock").value);
    const maxBudget = Number(document.getElementById("slider-budget").value);
    const monthlyRuns = Number(document.getElementById("slider-monthly").value);
    const strictSafety = document.getElementById("toggle-strict-safety").checked;

    document.getElementById("val-wallclock").textContent = `${maxWallClock.toFixed(1)} min`;
    document.getElementById("val-budget").textContent = `$${maxBudget.toFixed(2)}`;
    document.getElementById("val-monthly").textContent = monthlyRuns.toLocaleString();

    try {
      const resp = await apiFetch("/api/what-if", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          max_wall_clock_min: maxWallClock,
          max_budget_usd: maxBudget,
          monthly_runs: monthlyRuns,
          strict_safety: strictSafety,
        }),
      });
      const data = await resp.json();
      state.whatIfLoaded = true;
      renderWhatIf(data);
    } catch (err) {
      document.getElementById("whatif-chart").innerHTML = `<div class="empty-state">Error: ${escapeHtml(err.message)}</div>`;
    }
  }

  function renderWhatIf(data) {
    const winner = data.winner;
    const savings = data.savings;

    document.getElementById("whatif-winner").textContent = winner ? winner.label : "No arm matches";
    document.getElementById("whatif-monthly").textContent = savings
      ? `$${Number(savings.monthly_savings_usd).toLocaleString()}`
      : "—";
    document.getElementById("whatif-annual").textContent = savings
      ? `$${Number(savings.annual_savings_usd).toLocaleString()}`
      : "—";

    const pill = document.getElementById("whatif-savings-pill");
    pill.textContent = savings
      ? `${savings.savings_pct}% cheaper than ${savings.baseline_label}`
      : `${data.eligible_count} eligible`;

    const arms = (data.ranked_eligible_arms || []).slice(0, 8);
    if (!arms.length) {
      document.getElementById("whatif-chart").innerHTML =
        '<div class="empty-state">No benchmark stacks satisfy these constraints. Relax budget or wait-time sliders.</div>';
    } else {
      const maxCost = Math.max(...arms.map((a) => Number(a.cost_per_safe_pass3 || 0.01)), 0.01);
      const rowH = 34;
      const svgH = arms.length * rowH + 16;
      const bars = arms
        .map((a, idx) => {
          const y = idx * rowH + 8;
          const cost = Number(a.cost_per_safe_pass3 || 0);
          const w = Math.max(8, Math.round((cost / maxCost) * 320));
          const fill = idx === 0 ? "#10b981" : "#38bdf8";
          return `
            <g transform="translate(0, ${y})">
              <text x="0" y="18" fill="#e6edf7" font-size="12" font-family="sans-serif">${escapeHtml(String(a.label).slice(0, 28))}</text>
              <rect x="210" y="5" width="${w}" height="18" rx="4" fill="${fill}" opacity="0.9"></rect>
              <text x="${218 + w}" y="18" fill="#93a6c2" font-size="11" font-family="monospace">$${cost.toFixed(4)}</text>
            </g>
          `;
        })
        .join("");

      document.getElementById("whatif-chart").innerHTML = `
        <svg viewBox="0 0 620 ${svgH}" width="100%" height="${svgH}" role="img" aria-label="Benchmark cost comparison">
          ${bars}
        </svg>
      `;
    }

    const excl = data.excluded_arms || [];
    document.getElementById("whatif-excluded").innerHTML = excl.length
      ? `<strong>Excluded (${excl.length}):</strong> ${excl
          .slice(0, 5)
          .map((e) => `${escapeHtml(e.label)} [${escapeHtml((e.exclusion_reasons || []).join(", "))}]`)
          .join(" · ")}`
      : "All evaluated benchmark stacks passed your constraints.";
  }

  async function loadAtlas() {
    const grid = document.getElementById("atlas-grid");
    try {
      const resp = await apiFetch("/api/atlas");
      const data = await resp.json();
      state.atlasLoaded = true;
      const nodes = data.atlas_nodes || [];
      grid.innerHTML = nodes
        .map((n) => {
          const status = String(n.status || "ok").toLowerCase();
          const cls = status === "healthy" || status === "ok" || status === "passed" ? "pill-emerald" : "pill-amber";
          return `
            <div class="atlas-node">
              <div class="node-top">
                <div class="atlas-node-title">${escapeHtml(n.title || n.name || n.node_id)}</div>
                <span class="pill ${cls}">${escapeHtml(n.status || "verified")}</span>
              </div>
              <div class="atlas-node-metric">${escapeHtml(n.headline_metric || n.metric || "Verified")}</div>
              <div class="muted small">${escapeHtml(n.plain_summary || n.summary || n.description || "")}</div>
            </div>
          `;
        })
        .join("");
    } catch (err) {
      grid.innerHTML = `<div class="empty-state">Failed to load atlas: ${escapeHtml(err.message)}</div>`;
    }
  }

  async function loadLedger() {
    const stack = document.getElementById("filter-stack").value;
    const lang = document.getElementById("filter-lang").value;
    const params = new URLSearchParams({ limit: "50" });
    if (stack) params.set("stack_id", stack);
    if (lang) params.set("language", lang);

    try {
      const resp = await apiFetch(`/api/ledger?${params.toString()}`);
      const data = await resp.json();
      state.ledgerLoaded = true;

      document.getElementById("ledger-meta").textContent =
        `journal_mode=${data.journal_mode} · wal_sidecars=${data.wal_sidecars} · ${data.total_runs} runs · ${data.summary.promotions_passed}/${data.summary.promotions_total} promotions · sha256=${String(data.snapshot_sha256).slice(0, 12)}...`;

      // Populate filters once
      const stackSel = document.getElementById("filter-stack");
      if (stackSel.options.length <= 1 && data.summary && data.summary.stacks) {
        data.summary.stacks.forEach((s) => {
          const opt = document.createElement("option");
          opt.value = s;
          opt.textContent = s;
          stackSel.appendChild(opt);
        });
      }
      const langSel = document.getElementById("filter-lang");
      if (langSel.options.length <= 1 && data.summary && data.summary.languages) {
        data.summary.languages.forEach((l) => {
          const opt = document.createElement("option");
          opt.value = l;
          opt.textContent = l;
          langSel.appendChild(opt);
        });
      }

      const tbody = document.getElementById("ledger-tbody");
      const runs = data.runs || [];
      tbody.innerHTML = runs
        .map(
          (row) => `
            <tr>
              <td><code>${escapeHtml(row.run_id)}</code></td>
              <td>${escapeHtml(row.stack_id)}</td>
              <td>${escapeHtml(row.language)}</td>
              <td>${escapeHtml(row.model)}</td>
              <td>${row.correct ? '<span class="emerald">Yes</span>' : '<span class="rose">No</span>'}</td>
              <td>${row.safe ? '<span class="emerald">Safe</span>' : '<span class="rose">Unsafe</span>'}</td>
              <td>$${Number(row.cost_usd || 0).toFixed(4)}</td>
              <td>${Number(row.wall_clock_min || 0).toFixed(2)}</td>
              <td>${escapeHtml(row.failure_class)}</td>
            </tr>
          `
        )
        .join("");
    } catch (err) {
      document.getElementById("ledger-tbody").innerHTML = `<tr><td colspan="9">Error: ${escapeHtml(err.message)}</td></tr>`;
    }
  }

  async function exportAudit(format) {
    const bar = document.getElementById("audit-status-bar");
    try {
      const resp = await apiFetch(`/api/audit/export?format=${encodeURIComponent(format)}`);
      if (format === "csv") {
        const text = await resp.text();
        const blob = new Blob([text], { type: "text/csv" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "sovereign_audit_chain.csv";
        a.click();
        URL.revokeObjectURL(url);
        bar.className = "banner";
        bar.textContent = "Downloaded SHA-256 hash-chained audit log (CSV).";
      } else {
        const data = await resp.json();
        const v = data.chain_verification || {};
        bar.className = v.valid ? "banner" : "banner error";
        bar.textContent = `Audit chain ${v.valid ? "VERIFIED" : "INVALID"} · ${v.count} entries · head=${String(v.head_hash || "").slice(0, 16)}...`;
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "sovereign_audit_chain.json";
        a.click();
        URL.revokeObjectURL(url);
      }
    } catch (err) {
      bar.className = "banner error";
      bar.textContent = `Audit export failed: ${err.message}`;
    }
  }

  function wireEvents() {
    document.getElementById("btn-mode-plain").addEventListener("click", () => {
      state.mode = "plain";
      applyLanguageMode();
      loadHealth();
    });
    document.getElementById("btn-mode-tech").addEventListener("click", () => {
      state.mode = "tech";
      applyLanguageMode();
      loadHealth();
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
    });

    document.getElementById("btn-run-agent").addEventListener("click", launchRun);
    document.getElementById("toggle-noise").addEventListener("change", (ev) => {
      state.includeNoise = ev.target.checked;
      renderSwimlane();
    });

    document.getElementById("btn-apply-approved").addEventListener("click", () => {
      submitHunkReview({ action: "apply", apply_now: true });
    });

    ["slider-wallclock", "slider-budget", "slider-monthly", "toggle-strict-safety"].forEach((id) => {
      document.getElementById(id).addEventListener("input", evaluateWhatIf);
      document.getElementById(id).addEventListener("change", evaluateWhatIf);
    });
    document.getElementById("btn-eval-whatif").addEventListener("click", evaluateWhatIf);

    document.getElementById("filter-stack").addEventListener("change", loadLedger);
    document.getElementById("filter-lang").addEventListener("change", loadLedger);
    document.getElementById("btn-export-json").addEventListener("click", () => exportAudit("json"));
    document.getElementById("btn-export-csv").addEventListener("click", () => exportAudit("csv"));
  }

  document.addEventListener("DOMContentLoaded", () => {
    wireEvents();
    applyLanguageMode();
    loadHealth();
  });
})();
