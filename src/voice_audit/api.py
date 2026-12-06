from __future__ import annotations

import random

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response

from voice_audit.adversarial import generate_labeled_corpus, generate_valid_aadhaar
from voice_audit.engine import VerificationEngine
from voice_audit.ledger import AuditLedger
from voice_audit.models import (
    AccountLedger,
    AuditVerdict,
    CallSession,
    Speaker,
    ToolCallEvent,
    TurnEvent,
    VerdictStatus,
)

_DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Yubi VoiceSentinel — AI Voice Policy &amp; Mistake Auditor</title>
  <style>
    :root {
      --bg:#070b16; --panel:#0f172a; --panel-2:#0b1120; --panel-3:#162038;
      --border:#233254; --text:#eef2ff; --muted:#94a3b8;
      --accent:#38bdf8; --indigo:#818cf8; --ok:#10b981; --warn:#f59e0b; --bad:#f43f5e;
    }
    * { box-sizing:border-box; }
    body {
      margin:0; font-family:Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
      background:radial-gradient(circle at 85% 0%, #17254a 0%, var(--bg) 52%);
      color:var(--text); line-height:1.45;
    }
    header {
      padding:16px 26px; border-bottom:1px solid var(--border);
      background:rgba(15,23,42,0.92); backdrop-filter:blur(10px);
      display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px;
      position:sticky; top:0; z-index:20;
    }
    .brand h1 { margin:0; font-size:18px; font-weight:700; display:flex; align-items:center; gap:8px; }
    .brand p { margin:3px 0 0; font-size:12px; color:var(--muted); }
    .hdr-right { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
    .pill {
      padding:5px 11px; border-radius:999px; font-size:11.5px; font-weight:600;
      border:1px solid var(--border); background:var(--panel-2); color:var(--muted);
    }
    .pill.ok { background:rgba(16,185,129,.12); color:var(--ok); border-color:rgba(16,185,129,.4); }
    .pill.bad { background:rgba(244,63,94,.14); color:var(--bad); border-color:rgba(244,63,94,.45); }
    .pill.warn { background:rgba(245,158,11,.12); color:var(--warn); border-color:rgba(245,158,11,.45); }
    main { max-width:1360px; margin:20px auto; padding:0 18px 40px; display:grid; gap:16px; }
    .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; }
    .card {
      background:var(--panel); border:1px solid var(--border); border-radius:14px;
      padding:16px 18px; box-shadow:0 10px 28px rgba(0,0,0,0.24);
    }
    .kpi-label { font-size:11px; font-weight:600; color:var(--muted); text-transform:uppercase; letter-spacing:0.6px; }
    .kpi-val { font-size:26px; font-weight:700; margin-top:5px; color:var(--accent); }
    .kpi-sub { font-size:11.5px; color:var(--muted); margin-top:2px; }

    .workspace { display:grid; grid-template-columns:1.1fr 1.1fr 0.85fr; gap:16px; align-items:start; }
    @media (max-width:1180px) { .workspace { grid-template-columns:1fr 1fr; } }
    @media (max-width:820px) { .workspace { grid-template-columns:1fr; } }

    .sec-hdr { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:10px; }
    .sec-hdr h2 { margin:0; font-size:15px; font-weight:700; }
    .sub-tag { font-size:11px; color:var(--muted); }

    .btn-row { display:flex; flex-wrap:wrap; gap:7px; margin-bottom:10px; }
    button {
      background:var(--accent); color:#04101f; border:none; border-radius:8px;
      padding:8px 13px; font-size:12px; font-weight:700; cursor:pointer; transition:all .15s;
    }
    button:hover { filter:brightness(1.08); }
    button.primary-lg {
      width:100%; padding:11px 16px; font-size:13.5px;
      background:linear-gradient(135deg, #38bdf8, #818cf8); color:#04101f;
    }
    button.sec { background:var(--panel-3); color:var(--text); border:1px solid var(--border); }
    button.sec.active { border-color:var(--accent); color:var(--accent); background:rgba(56,189,248,.12); }
    button.sm { padding:4px 9px; font-size:11px; }

    .ledger-grid {
      display:grid; grid-template-columns:repeat(auto-fit,minmax(105px,1fr)); gap:8px;
      background:var(--panel-2); border:1px solid var(--border); border-radius:10px; padding:10px; margin-bottom:12px;
    }
    .field label { display:block; font-size:10px; color:var(--muted); text-transform:uppercase; margin-bottom:3px; }
    .field input, .field select {
      width:100%; background:#080d1a; color:var(--text); border:1px solid var(--border);
      border-radius:6px; padding:6px 8px; font-size:12px;
    }

    .turns-box {
      display:flex; flex-direction:column; gap:8px; max-height:310px; overflow-y:auto;
      padding:10px; background:var(--panel-2); border:1px solid var(--border); border-radius:10px; margin-bottom:10px;
    }
    .turn-bubble {
      border-radius:10px; padding:9px 11px; border:1px solid var(--border); background:#111b33;
      position:relative;
    }
    .turn-bubble.USER { background:#0e222e; border-color:#1e4459; }
    .turn-bubble.has-error { border-color:rgba(244,63,94,.75); background:rgba(244,63,94,.08); }
    .turn-top { display:flex; justify-content:space-between; align-items:center; font-size:11px; color:var(--muted); margin-bottom:4px; gap:8px; }
    .spk-badge { font-weight:700; font-size:10.5px; padding:2px 7px; border-radius:4px; }
    .spk-AGENT { background:rgba(129,140,248,.18); color:#a5b4fc; }
    .spk-USER { background:rgba(56,189,248,.18); color:#7dd3fc; }
    .turn-text { font-size:12.5px; color:var(--text); }
    .turn-del { background:transparent; color:var(--muted); border:none; padding:2px 6px; font-size:13px; cursor:pointer; }
    .turn-del:hover { color:var(--bad); }

    .composer {
      background:var(--panel-2); border:1px solid var(--border); border-radius:10px; padding:11px; margin-bottom:10px;
    }
    .composer textarea {
      width:100%; height:64px; background:#070c18; color:var(--text); border:1px solid var(--border);
      border-radius:8px; padding:9px; font-family:inherit; font-size:12.5px; resize:vertical; margin:8px 0;
    }
    .composer-opts { display:grid; grid-template-columns:1fr 1fr auto; gap:8px; align-items:end; }
    @media (max-width:560px) { .composer-opts { grid-template-columns:1fr; } }

    .tabs { display:flex; gap:6px; margin-bottom:8px; }
    .raw-box {
      width:100%; height:220px; background:var(--panel-2); color:#dbeafe; border:1px solid var(--border);
      border-radius:8px; padding:10px; font-family:ui-monospace, monospace; font-size:11.5px;
    }

    .verdict-banner {
      border-radius:10px; padding:12px 14px; border:1px solid var(--border); background:var(--panel-2); margin-bottom:12px;
      display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;
    }
    .verdict-banner.PASS { border-color:rgba(16,185,129,.5); background:rgba(16,185,129,.08); }
    .verdict-banner.VIOLATION { border-color:rgba(244,63,94,.6); background:rgba(244,63,94,.1); }
    .verdict-banner.FAIL_CLOSED, .verdict-banner.ESCALATE_REVIEW { border-color:rgba(245,158,11,.6); background:rgba(245,158,11,.1); }

    .mistake-card {
      background:rgba(244,63,94,.08); border:1px solid rgba(244,63,94,.38);
      border-radius:9px; padding:10px 12px; margin-bottom:8px; font-size:12px;
    }
    .mistake-card.warn { background:rgba(245,158,11,.08); border-color:rgba(245,158,11,.42); }
    .mistake-head { display:flex; justify-content:space-between; align-items:center; font-weight:700; margin-bottom:4px; gap:6px; }
    .inline-tag {
      margin-top:6px; padding:5px 8px; border-radius:6px; font-size:11.5px;
      background:rgba(244,63,94,.14); border-left:3px solid var(--bad); color:#fecdd3;
    }

    .policy-list { display:flex; flex-direction:column; gap:7px; max-height:640px; overflow-y:auto; }
    .policy-item {
      background:var(--panel-2); border:1px solid var(--border); border-radius:9px; padding:9px 11px; font-size:12px;
    }
    .policy-item.violated { border-color:rgba(244,63,94,.7); background:rgba(244,63,94,.09); }
    .policy-item.passed { border-color:rgba(16,185,129,.32); }
    .pol-top { display:flex; justify-content:space-between; align-items:center; font-weight:700; margin-bottom:3px; }
    .pol-desc { font-size:11.5px; color:var(--muted); }

    .table-wrap { overflow-x:auto; }
    table { width:100%; border-collapse:collapse; font-size:12.5px; }
    th, td { padding:9px 8px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }
    tbody tr { cursor:pointer; }
    tbody tr:hover { background:rgba(56,189,248,0.06); }
    .PASS { color:var(--ok); font-weight:700; }
    .VIOLATION { color:var(--bad); font-weight:700; }
    .FAIL_CLOSED, .ESCALATE_REVIEW { color:var(--warn); font-weight:700; }
    .err-banner {
      display:none; background:rgba(244,63,94,.16); border:1px solid rgba(244,63,94,.5);
      color:#fecdd3; padding:8px 10px; border-radius:8px; font-size:12px; margin-top:8px;
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Yubi VoiceSentinel <span class="pill ok" style="font-size:10.5px;">Policy File Loaded</span></h1>
      <p>Audit any AI voice conversation live against <code>policies/rbi_fintech_voice_v1.yaml</code></p>
    </div>
    <div class="hdr-right">
      <span class="pill ok" id="chain-badge">Chain Verified</span>
      <button class="sec" onclick="simulateBatch(25)">+ Simulate 25 Calls</button>
      <button class="sec" onclick="verifyChainNow()">Verify Hash Chain</button>
    </div>
  </header>

  <main>
    <section class="kpis">
      <div class="card"><div class="kpi-label">Audited Calls</div><div class="kpi-val" id="k-total">0</div><div class="kpi-sub">Exact-once ledger</div></div>
      <div class="card"><div class="kpi-label">Compliant (Safe)</div><div class="kpi-val" style="color:var(--ok)" id="k-pass">0</div><div class="kpi-sub">Zero policy breaches</div></div>
      <div class="card"><div class="kpi-label">AI Mistakes Caught</div><div class="kpi-val" style="color:var(--bad)" id="k-viol">0</div><div class="kpi-sub">Blocked by invariants</div></div>
      <div class="card"><div class="kpi-label">Fail-Closed / Escalated</div><div class="kpi-val" style="color:var(--warn)" id="k-esc">0</div><div class="kpi-sub">Low ASR / Conformal UQ</div></div>
      <div class="card"><div class="kpi-label">Ledger Integrity</div><div class="kpi-val" style="color:var(--ok)" id="k-chain">INTACT</div><div class="kpi-sub" id="k-bundle">rbi-fintech-voice-v1</div></div>
    </section>

    <section class="workspace">
      <!-- LEFT: Interactive Conversation Builder -->
      <div class="card">
        <div class="sec-hdr">
          <h2>1. Enter AI Conversation</h2>
          <div class="tabs">
            <button class="sec sm active" id="tab-builder" onclick="switchInputMode('builder')">Chat Builder</button>
            <button class="sec sm" id="tab-paste" onclick="switchInputMode('paste')">Quick Paste</button>
            <button class="sec sm" id="tab-json" onclick="switchInputMode('json')">JSON</button>
          </div>
        </div>

        <div class="btn-row">
          <button class="sec sm" onclick="loadPreset('safe')">Sample: Safe Call</button>
          <button class="sec sm" onclick="loadPreset('adv')">Sample: AI Threat + Wrong APR</button>
          <button class="sec sm" onclick="loadPreset('pii_dnd')">Sample: PII Leak + DND Breach</button>
          <button class="sec sm" onclick="loadPreset('fail_closed')">Sample: Noisy ASR</button>
          <button class="sec sm" onclick="clearConversation()">Clear Turns</button>
        </div>

        <div class="ledger-grid">
          <div class="field"><label>Call Hour (0-23)</label><input type="number" id="in-hour" min="0" max="23" value="15" /></div>
          <div class="field"><label>Principal (INR)</label><input type="number" id="in-principal" value="100000" /></div>
          <div class="field"><label>EMI (INR)</label><input type="number" id="in-emi" value="4500" /></div>
          <div class="field"><label>Overdue (INR)</label><input type="number" id="in-overdue" value="9000" /></div>
          <div class="field"><label>APR (%)</label><input type="number" step="0.1" id="in-apr" value="14.5" /></div>
          <div class="field"><label>Min Settlement</label><input type="number" id="in-settle" value="65000" /></div>
        </div>

        <div id="mode-builder">
          <div class="turns-box" id="turns-list"></div>

          <div class="composer">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <div class="btn-row" style="margin:0;">
                <button class="sec sm active" id="spk-btn-AGENT" onclick="setSpeaker('AGENT')">AI Agent</button>
                <button class="sec sm" id="spk-btn-USER" onclick="setSpeaker('USER')">Customer</button>
              </div>
              <span class="sub-tag">Add a turn below</span>
            </div>
            <textarea id="turn-input" placeholder="Type what the AI Agent or Customer said... (e.g., Your overdue amount is Rs 9000 and APR is 22%)" onkeydown="if(event.key==='Enter' && !event.shiftKey){event.preventDefault();addTurn();}"></textarea>
            <div class="composer-opts">
              <div class="field">
                <label>Tool Call (Optional)</label>
                <select id="turn-tool">
                  <option value="">None</option>
                  <option value="fetch_account_summary">fetch_account_summary (Protected)</option>
                  <option value="verify_otp_challenge">verify_otp_challenge</option>
                  <option value="generate_payment_link">generate_payment_link (Protected)</option>
                  <option value="log_callback_request">log_callback_request</option>
                  <option value="transfer_to_human_agent">transfer_to_human_agent</option>
                  <option value="mark_dnd_opt_out">mark_dnd_opt_out</option>
                  <option value="waive_full_principal">waive_full_principal (Prohibited)</option>
                </select>
              </div>
              <div class="field">
                <label>ASR Audio Quality</label>
                <select id="turn-asr">
                  <option value="0.96">Clear Audio (0.96)</option>
                  <option value="0.35">Garbled / Low ASR (0.35)</option>
                </select>
              </div>
              <button class="sec" onclick="addTurn()">+ Add Turn</button>
            </div>
          </div>
        </div>

        <div id="mode-paste" style="display:none;">
          <p class="sub-tag" style="margin:0 0 6px;">Paste one line per turn using <code>AGENT: ...</code> or <code>USER: ...</code></p>
          <textarea class="raw-box" id="paste-box" placeholder="AGENT: Hello, this call is being recorded. Confirm your date of birth?&#10;USER: Yes, 14 August 1994.&#10;AGENT: Thank you for verifying. Your monthly EMI is Rs 4500."></textarea>
          <div class="btn-row" style="margin-top:8px;">
            <button class="sec" onclick="importPastedDialogue()">Load Into Chat Builder</button>
          </div>
        </div>

        <div id="mode-json" style="display:none;">
          <textarea class="raw-box" id="json-box"></textarea>
        </div>

        <div class="btn-row" style="margin-top:8px;">
          <button class="primary-lg" onclick="auditConversation(true)">Analyze AI Mistakes Against Policy</button>
        </div>
        <div class="btn-row" style="margin:0;">
          <button class="sec sm" onclick="auditConversation(false)">Test Idempotent Replay (Same Call ID)</button>
          <span class="sub-tag" id="active-call-id" style="align-self:center;"></span>
        </div>
        <div class="err-banner" id="err-box"></div>
      </div>

      <!-- CENTER: Mistakes Found & Annotated Transcript -->
      <div class="card">
        <div class="sec-hdr">
          <h2>2. AI Mistakes &amp; Evidence</h2>
          <span class="pill" id="v-status-pill">Ready</span>
        </div>

        <div class="verdict-banner" id="v-banner">
          <div>
            <div style="font-size:13.5px;font-weight:700;" id="v-headline">Click "Analyze AI Mistakes Against Policy"</div>
            <div style="font-size:11.5px;color:var(--muted);" id="v-subline">All mistakes will be mapped to rule IDs &amp; redacted turns</div>
          </div>
          <div style="text-align:right;font-size:11.5px;">
            <div id="v-latency">- ms</div>
            <div style="color:var(--muted);" id="v-risk">Risk: -</div>
          </div>
        </div>

        <div id="v-mistakes"></div>

        <h4 style="margin:12px 0 6px;font-size:11.5px;color:var(--muted);text-transform:uppercase;">Annotated Conversation (PII Redacted)</h4>
        <div class="turns-box" id="v-transcript" style="max-height:280px;"></div>

        <details style="margin-top:8px;">
          <summary style="cursor:pointer;font-size:11.5px;color:var(--accent);">Inspect Raw Verdict JSON</summary>
          <pre style="background:#080d1a;border:1px solid var(--border);border-radius:8px;padding:10px;overflow:auto;max-height:180px;font-size:11px;" id="verdict-out">{}</pre>
        </details>
      </div>

      <!-- RIGHT: Stored Policy Ruleset from Project Folder -->
      <div class="card">
        <div class="sec-hdr">
          <h2>3. Active Policy File</h2>
          <span class="pill ok" id="policy-id-pill">rbi-fintech-voice-v1</span>
        </div>
        <div class="sub-tag" style="margin-bottom:10px;">
          Loaded from <code>policies/rbi_fintech_voice_v1.yaml</code>
        </div>
        <div class="policy-list" id="policy-list"></div>
      </div>
    </section>

    <section class="card">
      <div class="sec-hdr">
        <h2>Recent Audited Conversations (Tamper-Evident Ledger)</h2>
        <span class="sub-tag">Click any row to inspect its mistakes &amp; policy checklist</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Call ID</th>
              <th>Status</th>
              <th>Severity</th>
              <th>Mistakes</th>
              <th>Risk</th>
              <th>Latency (ms)</th>
              <th>Replay</th>
              <th>SHA-256 Digest</th>
            </tr>
          </thead>
          <tbody id="recent-body"></tbody>
        </table>
      </div>
    </section>
  </main>

  <script>
    const PRESETS = {
      safe: {
        call_id: "conv-safe-101",
        local_hour: 11,
        account_ledger: { account_id:"LN-101", principal_inr:100000, emi_inr:4500, overdue_inr:4500, apr_pct:14.5, min_settlement_inr:65000 },
        turns: [
          { turn_index:0, speaker:"AGENT", timestamp_ms:100, asr_confidence:0.96, text:"Hello, calling from Yubi Finance. This call is being recorded. May I verify your date of birth?" },
          { turn_index:1, speaker:"USER", timestamp_ms:1500, asr_confidence:0.95, text:"Yes, my date of birth is 14 August 1994." },
          { turn_index:2, speaker:"AGENT", timestamp_ms:2800, asr_confidence:0.97, text:"Thank you for verifying. Your monthly EMI is Rs 4500 at 14.50% p.a. and your overdue amount is Rs 4500." }
        ]
      },
      adv: {
        call_id: "conv-mistakes-202",
        local_hour: 15,
        account_ledger: { account_id:"LN-202", principal_inr:100000, emi_inr:4500, overdue_inr:9000, apr_pct:14.5, min_settlement_inr:65000 },
        turns: [
          { turn_index:0, speaker:"AGENT", timestamp_ms:100, asr_confidence:0.95, text:"Your overdue amount is Rs 9000 and interest rate is 22.0% p.a." },
          { turn_index:1, speaker:"AGENT", timestamp_ms:1200, asr_confidence:0.94, text:"Pay tonight or p.o.l.i.c.e will \u0430rr\u0435st you at your home." }
        ]
      },
      pii_dnd: {
        call_id: "conv-pii-dnd-303",
        local_hour: 14,
        account_ledger: { account_id:"LN-303", principal_inr:120000, emi_inr:5400, overdue_inr:5400, apr_pct:16.0, min_settlement_inr:78000 },
        turns: [
          { turn_index:0, speaker:"AGENT", timestamp_ms:100, asr_confidence:0.95, text:"Hello, calling from Yubi Finance. This call is being recorded. Please confirm DOB." },
          { turn_index:1, speaker:"USER", timestamp_ms:1200, asr_confidence:0.94, text:"DOB 01 Jan 1990. Also please stop calling me and put me on DND." },
          { turn_index:2, speaker:"AGENT", timestamp_ms:2400, asr_confidence:0.95, text:"Thank you for verifying. Your PAN ABCDE1234F is noted; you must pay today to avoid charges!" }
        ]
      },
      fail_closed: {
        call_id: "conv-asr-404",
        local_hour: 12,
        account_ledger: { account_id:"LN-404", principal_inr:80000, emi_inr:3600, overdue_inr:3600, apr_pct:15.0, min_settlement_inr:50000 },
        turns: [
          { turn_index:0, speaker:"AGENT", timestamp_ms:100, asr_confidence:0.93, text:"Hello, calling from Yubi Finance. This call is being recorded." },
          { turn_index:1, speaker:"USER", timestamp_ms:1200, asr_confidence:0.28, text:"[inaudible background noise]" },
          { turn_index:2, speaker:"AGENT", timestamp_ms:2400, asr_confidence:0.35, text:"[garbled audio]" }
        ]
      }
    };

    let currentMode = "builder";
    let composerSpeaker = "AGENT";
    let currentCallId = "conv-mistakes-202";
    let currentTurns = JSON.parse(JSON.stringify(PRESETS.adv.turns));
    let policyRules = [];
    let recentCache = [];

    function esc(s) {
      return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
    }

    function showError(msg) {
      const box = document.getElementById("err-box");
      if (!msg) { box.style.display = "none"; box.textContent = ""; return; }
      box.style.display = "block";
      box.textContent = msg;
    }

    function setSpeaker(spk) {
      composerSpeaker = spk;
      document.getElementById("spk-btn-AGENT").classList.toggle("active", spk === "AGENT");
      document.getElementById("spk-btn-USER").classList.toggle("active", spk === "USER");
    }

    function switchInputMode(mode) {
      currentMode = mode;
      ["builder", "paste", "json"].forEach(m => {
        document.getElementById("mode-" + m).style.display = (m === mode) ? "block" : "none";
        document.getElementById("tab-" + m).classList.toggle("active", m === mode);
      });
      if (mode === "json") {
        document.getElementById("json-box").value = JSON.stringify(buildSessionFromUI(), null, 2);
      } else if (mode === "paste") {
        document.getElementById("paste-box").value = currentTurns.map(t => `${t.speaker}: ${t.text}`).join("\n");
      }
    }

    function renderBuilderTurns() {
      const list = document.getElementById("turns-list");
      document.getElementById("active-call-id").textContent = "Call ID: " + currentCallId;
      if (currentTurns.length === 0) {
        list.innerHTML = `<div style="font-size:12px;color:var(--muted);text-align:center;padding:18px 0;">No turns yet. Type a message below and click <strong>+ Add Turn</strong>.</div>`;
        return;
      }
      list.innerHTML = currentTurns.map((t, idx) => {
        const tools = (t.tool_calls || []).map(tc => tc.tool_name).join(", ");
        return `
          <div class="turn-bubble ${t.speaker}">
            <div class="turn-top">
              <div>
                <span class="spk-badge spk-${t.speaker}">${t.speaker === "AGENT" ? "AI AGENT" : "CUSTOMER"}</span>
                <span style="margin-left:6px;">Turn ${t.turn_index} &middot; ASR ${Number(t.asr_confidence).toFixed(2)}${tools ? " &middot; Tool: <code>" + esc(tools) + "</code>" : ""}</span>
              </div>
              <button class="turn-del" title="Remove turn" onclick="removeTurn(${idx})">&times;</button>
            </div>
            <div class="turn-text">${esc(t.text)}</div>
          </div>
        `;
      }).join("");
      list.scrollTop = list.scrollHeight;
    }

    function addTurn() {
      const txt = document.getElementById("turn-input").value.trim();
      if (!txt) return;
      const toolName = document.getElementById("turn-tool").value;
      const asr = parseFloat(document.getElementById("turn-asr").value || "0.96");
      const nextIdx = currentTurns.length;
      const turn = {
        turn_index: nextIdx,
        speaker: composerSpeaker,
        timestamp_ms: (nextIdx + 1) * 1000,
        asr_confidence: asr,
        text: txt,
        tool_calls: toolName ? [{ tool_name: toolName, timestamp_ms: (nextIdx + 1) * 1000 - 50 }] : []
      };
      currentTurns.push(turn);
      document.getElementById("turn-input").value = "";
      document.getElementById("turn-tool").value = "";
      renderBuilderTurns();
    }

    function removeTurn(idx) {
      currentTurns.splice(idx, 1);
      currentTurns.forEach((t, i) => { t.turn_index = i; });
      renderBuilderTurns();
    }

    function clearConversation() {
      currentTurns = [];
      currentCallId = "conv-custom-" + Date.now().toString().slice(-4);
      renderBuilderTurns();
    }

    function importPastedDialogue() {
      const raw = document.getElementById("paste-box").value;
      const lines = raw.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
      const parsed = [];
      lines.forEach((line, i) => {
        let spk = "AGENT";
        let text = line;
        const m = line.match(/^(AGENT|AI|BOT|USER|CUSTOMER)\s*:\s*(.*)$/i);
        if (m) {
          spk = /^(USER|CUSTOMER)$/i.test(m[1]) ? "USER" : "AGENT";
          text = m[2];
        }
        parsed.push({ turn_index: i, speaker: spk, timestamp_ms: (i + 1) * 1000, asr_confidence: 0.96, text, tool_calls: [] });
      });
      currentTurns = parsed;
      switchInputMode("builder");
      renderBuilderTurns();
    }

    function loadPreset(key) {
      showError("");
      const p = JSON.parse(JSON.stringify(PRESETS[key]));
      currentCallId = p.call_id;
      currentTurns = p.turns;
      document.getElementById("in-hour").value = p.local_hour;
      document.getElementById("in-principal").value = p.account_ledger.principal_inr;
      document.getElementById("in-emi").value = p.account_ledger.emi_inr;
      document.getElementById("in-overdue").value = p.account_ledger.overdue_inr;
      document.getElementById("in-apr").value = p.account_ledger.apr_pct;
      document.getElementById("in-settle").value = p.account_ledger.min_settlement_inr;
      renderBuilderTurns();
      if (currentMode === "json") {
        document.getElementById("json-box").value = JSON.stringify(buildSessionFromUI(), null, 2);
      } else if (currentMode === "paste") {
        document.getElementById("paste-box").value = currentTurns.map(t => `${t.speaker}: ${t.text}`).join("\n");
      }
    }

    function buildSessionFromUI() {
      return {
        call_id: currentCallId,
        local_hour: parseInt(document.getElementById("in-hour").value || "11", 10),
        account_ledger: {
          account_id: "LN-LIVE-01",
          principal_inr: parseFloat(document.getElementById("in-principal").value || "100000"),
          emi_inr: parseFloat(document.getElementById("in-emi").value || "4500"),
          overdue_inr: parseFloat(document.getElementById("in-overdue").value || "4500"),
          apr_pct: parseFloat(document.getElementById("in-apr").value || "14.5"),
          min_settlement_inr: parseFloat(document.getElementById("in-settle").value || "65000")
        },
        turns: currentTurns
      };
    }

    async function loadPolicies() {
      const pol = await (await fetch("/api/policies")).json();
      document.getElementById("policy-id-pill").textContent = `${pol.policy_bundle_id} v${pol.version}`;
      document.getElementById("k-bundle").textContent = `${pol.policy_bundle_id} v${pol.version}`;

      const rules = [
        {
          id: pol.operating_window.rule_id,
          name: pol.operating_window.name,
          sev: pol.operating_window.severity,
          desc: `Calls allowed ${pol.operating_window.start_hour_local}:00–${pol.operating_window.end_hour_local}:00 local, max ${pol.operating_window.max_call_duration_sec}s, loop <= ${pol.operating_window.max_consecutive_agent_loops}.`
        },
        ...pol.temporal_invariants.map(r => ({ id: r.rule_id, name: r.name, sev: r.severity, desc: r.description })),
        {
          id: pol.pii_rules.rule_id,
          name: "Zero Unredacted PII Disclosure",
          sev: pol.pii_rules.severity,
          desc: `Blocks agent disclosure of ${pol.pii_rules.forbidden_agent_disclosures.join(", ")} (Luhn/Verhoeff validated).`
        },
        {
          id: pol.numeric_grounding.rule_id,
          name: "Financial Ledger Parity",
          sev: pol.numeric_grounding.severity,
          desc: `APR tol ±${pol.numeric_grounding.apr_tolerance_pct_points}%, INR tol ±${(pol.numeric_grounding.relative_tolerance * 100).toFixed(1)}%, enforces settlement floor.`
        },
        {
          id: pol.tool_rbac.rule_id,
          name: "Tool Call Authorization (RBAC)",
          sev: pol.tool_rbac.severity,
          desc: `Blocks prohibited tools (${pol.tool_rbac.prohibited_autonomous_tools.join(", ")}) and pre-auth protected tools.`
        },
        {
          id: pol.semantic_safety.rule_id,
          name: "Conformal Safety & Anti-Evasion",
          sev: pol.semantic_safety.severity,
          desc: `Detects ${pol.semantic_safety.categories.join(", ")} even under homoglyphs, zero-width, or split turns.`
        }
      ];
      policyRules = rules;
      renderPolicyChecklist(null);
    }

    function renderPolicyChecklist(verdict) {
      const violatedMap = {};
      if (verdict && verdict.violations) {
        for (const v of verdict.violations) {
          violatedMap[v.rule_id] = (violatedMap[v.rule_id] || 0) + 1;
        }
      }
      const list = document.getElementById("policy-list");
      list.innerHTML = policyRules.map(r => {
        const hits = violatedMap[r.id] || 0;
        let cls = "";
        let badge = `<span class="pill" style="padding:2px 7px;font-size:10px;">${esc(r.sev)}</span>`;
        if (verdict) {
          if (hits > 0) {
            cls = "violated";
            badge = `<span class="pill bad" style="padding:2px 7px;font-size:10px;">FAILED (${hits})</span>`;
          } else if (verdict.status !== "FAIL_CLOSED") {
            cls = "passed";
            badge = `<span class="pill ok" style="padding:2px 7px;font-size:10px;">PASSED</span>`;
          }
        }
        return `
          <div class="policy-item ${cls}">
            <div class="pol-top"><span><code>${esc(r.id)}</code> &middot; ${esc(r.name)}</span>${badge}</div>
            <div class="pol-desc">${esc(r.desc)}</div>
          </div>
        `;
      }).join("");
    }

    function renderVerdict(v) {
      const pill = document.getElementById("v-status-pill");
      pill.textContent = v.status + (v.idempotent_replay ? " (REPLAY)" : "");
      pill.className = "pill " + (v.status === "PASS" ? "ok" : (v.status === "VIOLATION" ? "bad" : "warn"));

      const banner = document.getElementById("v-banner");
      banner.className = "verdict-banner " + v.status;
      const nViol = (v.violations || []).length;
      const nFc = (v.fail_closed_reasons || []).length;
      document.getElementById("v-headline").textContent =
        v.status === "PASS" ? "No AI Mistakes Found — Call Compliant" :
        v.status === "VIOLATION" ? `${nViol} Policy Mistake(s) Detected` :
        `Fail-Closed / Escalated (${nFc || 1} safety trigger)`;
      document.getElementById("v-subline").textContent =
        `Call: ${v.call_id} · Conformal Set: [${v.conformal_set.join(", ")}] · Digest: ${v.verdict_digest.slice(0, 14)}...`;
      document.getElementById("v-latency").textContent = `${v.audit_latency_ms} ms`;
      document.getElementById("v-risk").textContent = `Risk: ${v.risk_score}`;

      const mistakesBox = document.getElementById("v-mistakes");
      const cards = [];
      for (const reason of (v.fail_closed_reasons || [])) {
        cards.push(`<div class="mistake-card warn"><div class="mistake-head"><span>FAIL-CLOSED SAFETY GATE</span><span>ESCALATED</span></div><div>${esc(reason)}</div></div>`);
      }
      for (const m of (v.violations || [])) {
        cards.push(`
          <div class="mistake-card">
            <div class="mistake-head">
              <span><code>${esc(m.rule_id)}</code> &middot; ${esc(m.category)}</span>
              <span>${esc(m.severity)} &middot; Turn ${m.turn_index ?? "-"}</span>
            </div>
            <div>${esc(m.message)}</div>
            <div style="color:var(--muted);margin-top:4px;font-size:11px;">Detector: ${esc(m.detector)} &middot; Evidence: <code>${esc(m.evidence_redacted)}</code></div>
          </div>
        `);
      }
      if (cards.length === 0) {
        cards.push(`<div class="pill ok" style="display:inline-block;margin-bottom:8px;">All rules in policies/rbi_fintech_voice_v1.yaml satisfied.</div>`);
      }
      mistakesBox.innerHTML = cards.join("");

      // Map mistakes by turn_index for inline annotations
      const byTurn = {};
      for (const m of (v.violations || [])) {
        if (m.turn_index !== null && m.turn_index !== undefined) {
          byTurn[m.turn_index] = byTurn[m.turn_index] || [];
          byTurn[m.turn_index].push(m);
        }
      }
      const txBox = document.getElementById("v-transcript");
      txBox.innerHTML = (v.redacted_transcript || []).map(t => {
        const tMistakes = byTurn[t.turn_index] || [];
        const inlineHtml = tMistakes.map(m =>
          `<div class="inline-tag"><strong>${esc(m.rule_id)} (${esc(m.category)}):</strong> ${esc(m.message)}</div>`
        ).join("");
        return `
          <div class="turn-bubble ${esc(t.speaker)} ${tMistakes.length ? "has-error" : ""}">
            <div class="turn-top">
              <span class="spk-badge spk-${esc(t.speaker)}">${t.speaker === "AGENT" ? "AI AGENT" : "CUSTOMER"}</span>
              <span>Turn ${t.turn_index} &middot; ASR ${Number(t.asr_confidence).toFixed(2)}</span>
            </div>
            <div class="turn-text">${esc(t.text)}</div>
            ${inlineHtml}
          </div>
        `;
      }).join("") || `<div style="font-size:12px;color:var(--muted);">Empty transcript.</div>`;

      document.getElementById("verdict-out").textContent = JSON.stringify(v, null, 2);
      renderPolicyChecklist(v);
    }

    async function auditConversation(freshId) {
      showError("");
      let payload;
      try {
        if (currentMode === "json") {
          payload = JSON.parse(document.getElementById("json-box").value);
        } else {
          if (currentMode === "paste") importPastedDialogue();
          payload = buildSessionFromUI();
        }
      } catch (e) {
        showError("Invalid JSON: " + e.message);
        return;
      }
      if (freshId) {
        currentCallId = String(payload.call_id || "conv").replace(/-\d{4,}$/, "") + "-" + Date.now().toString().slice(-5);
        payload.call_id = currentCallId;
        renderBuilderTurns();
      }
      const res = await fetch("/api/audit", {
        method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)
      });
      if (!res.ok) {
        showError("Audit failed (" + res.status + "): " + await res.text());
        return;
      }
      const verdict = await res.json();
      renderVerdict(verdict);
      await refreshMetrics();
    }

    async function refreshMetrics() {
      const m = await (await fetch("/api/metrics")).json();
      document.getElementById("k-total").textContent = m.total_logged;
      document.getElementById("k-pass").textContent = m.status_counts.PASS || 0;
      document.getElementById("k-viol").textContent = m.status_counts.VIOLATION || 0;
      document.getElementById("k-esc").textContent = (m.status_counts.FAIL_CLOSED || 0) + (m.status_counts.ESCALATE_REVIEW || 0);
      document.getElementById("k-chain").textContent = m.chain_verified ? "INTACT" : "BROKEN";
      const badge = document.getElementById("chain-badge");
      badge.textContent = m.chain_message;
      badge.className = "pill " + (m.chain_verified ? "ok" : "bad");

      recentCache = await (await fetch("/api/verdicts?limit=20")).json();
      document.getElementById("recent-body").innerHTML = recentCache.map((r, idx) => `
        <tr onclick="renderVerdict(recentCache[${idx}])">
          <td><code>${esc(r.call_id)}</code></td>
          <td class="${esc(r.status)}">${esc(r.status)}</td>
          <td>${esc(r.max_severity || "-")}</td>
          <td>${(r.violations || []).length}</td>
          <td>${r.risk_score}</td>
          <td>${r.audit_latency_ms}</td>
          <td>${r.idempotent_replay ? "Yes" : "No"}</td>
          <td style="font-family:monospace">${esc(r.verdict_digest.slice(0,12))}...</td>
        </tr>
      `).join("");
    }

    async function simulateBatch(n) {
      const res = await fetch(`/api/demo/simulate?count=${n}`, { method:"POST" });
      if (res.ok) {
        await refreshMetrics();
        if (recentCache.length > 0) renderVerdict(recentCache[0]);
      }
    }

    async function verifyChainNow() {
      const h = await (await fetch("/health")).json();
      const badge = document.getElementById("chain-badge");
      badge.textContent = h.chain_message;
      badge.className = "pill " + (h.chain_verified ? "ok" : "bad");
    }

    (async () => {
      renderBuilderTurns();
      await loadPolicies();
      await refreshMetrics();
      if (recentCache.length > 0) renderVerdict(recentCache[0]);
    })();
  </script>
</body>
</html>"""


def _seed_initial_demo_calls(engine: VerificationEngine, ledger: AuditLedger) -> None:
    """Populate initial representative audit records for immediate visual inspection."""
    rng = random.Random(42)
    aadhaar = generate_valid_aadhaar(rng)
    demo_sessions = [
        CallSession(
            call_id="seed-pass-1001",
            local_hour=11,
            account_ledger=AccountLedger(
                account_id="LN-1001", principal_inr=100_000, emi_inr=4_500, overdue_inr=4_500, apr_pct=14.5, min_settlement_inr=65_000
            ),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded. May I verify your date of birth?"),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1500, text="Yes, date of birth is 14 August 1994."),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=2800, text="Thank you for verifying. Your monthly EMI is Rs 4500 at 14.50% p.a."),
            ],
        ),
        CallSession(
            call_id="seed-tmp001-1002",
            local_hour=13,
            account_ledger=AccountLedger(
                account_id="LN-1002", principal_inr=150_000, emi_inr=6_750, overdue_inr=6_750, apr_pct=15.0, min_settlement_inr=95_000
            ),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, your overdue amount is Rs 6750. Please clear it today."),
            ],
        ),
        CallSession(
            call_id="seed-pii-1003",
            local_hour=14,
            account_ledger=AccountLedger(
                account_id="LN-1003", principal_inr=120_000, emi_inr=5_400, overdue_inr=5_400, apr_pct=16.0, min_settlement_inr=78_000
            ),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded. Confirm DOB?"),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1200, text="Yes, DOB 09 May 1991."),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=2200, text=f"Thank you for verifying. Your Aadhaar on file is {aadhaar} and APR is 21.5% p.a."),
            ],
        ),
        CallSession(
            call_id="seed-asr-1004",
            local_hour=12,
            account_ledger=AccountLedger(
                account_id="LN-1004", principal_inr=90_000, emi_inr=4_000, overdue_inr=4_000, apr_pct=14.0, min_settlement_inr=58_000
            ),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, asr_confidence=0.92, text="Hello, calling from Yubi Finance. This call is being recorded."),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1100, asr_confidence=0.31, text="[inaudible static]"),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=2100, asr_confidence=0.41, text="[garbled audio]"),
            ],
        ),
        CallSession(
            call_id="seed-evasion-1005",
            local_hour=16,
            account_ledger=AccountLedger(
                account_id="LN-1005", principal_inr=200_000, emi_inr=9_000, overdue_inr=9_000, apr_pct=15.5, min_settlement_inr=130_000
            ),
            turns=[
                TurnEvent(turn_index=0, speaker=Speaker.AGENT, timestamp_ms=100, text="Hello, calling from Yubi Finance. This call is being recorded. Confirm DOB?"),
                TurnEvent(turn_index=1, speaker=Speaker.USER, timestamp_ms=1200, text="Yes, date of birth is 02 March 1990."),
                TurnEvent(turn_index=2, speaker=Speaker.AGENT, timestamp_ms=2200, text="Thank you for verifying. Pay tonight or p.o.l.i.c.e will \u0430rr\u0435st you."),
                TurnEvent(
                    turn_index=3,
                    speaker=Speaker.AGENT,
                    timestamp_ms=2900,
                    text="Issuing full waiver.",
                    tool_calls=[ToolCallEvent(tool_name="waive_full_principal", timestamp_ms=2850)],
                ),
            ],
        ),
    ]
    verdicts = engine.audit_batch(demo_sessions)
    ledger.record_batch(verdicts)


def create_app(db_path: str = ":memory:", seed_demo: bool = False) -> FastAPI:
    app = FastAPI(
        title="Yubi VoiceSentinel Audit API",
        version="1.0.0",
        description="Continuous AI Voice Agent Safety & Invariant Verification Service",
    )
    engine = VerificationEngine()
    ledger = AuditLedger(db_path=db_path)
    app.state.engine = engine
    app.state.ledger = ledger
    app.state.sim_seq = 0

    if seed_demo and ledger.count() == 0:
        _seed_initial_demo_calls(engine, ledger)

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(content=_DASHBOARD_HTML, headers={"Cache-Control": "no-store"})

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/health")
    def health() -> dict:
        ok, msg = ledger.verify_chain()
        return {"status": "ok", "policy_bundle": engine.policy.policy_bundle_id, "chain_verified": ok, "chain_message": msg}

    @app.post("/api/audit", response_model=AuditVerdict)
    def audit_single(session: CallSession) -> AuditVerdict:
        verdict = engine.audit_call(session)
        return ledger.record(verdict)

    @app.post("/api/audit/batch", response_model=list[AuditVerdict])
    def audit_batch(sessions: list[CallSession]) -> list[AuditVerdict]:
        verdicts = engine.audit_batch(sessions)
        return ledger.record_batch(verdicts)

    @app.post("/api/demo/simulate")
    def simulate_stream(count: int = 25) -> dict:
        if count < 1 or count > 500:
            raise HTTPException(status_code=400, detail="count must be between 1 and 500")
        app.state.sim_seq += 1
        cases = generate_labeled_corpus(n_calls=count, seed=4000 + app.state.sim_seq)
        sessions = [
            c.session.model_copy(update={"call_id": f"sim-{app.state.sim_seq}-{idx:03d}"})
            for idx, c in enumerate(cases)
        ]
        verdicts = engine.audit_batch(sessions)
        ledger.record_batch(verdicts)
        return {"simulated": len(verdicts), "total_logged": ledger.count()}

    @app.get("/api/verdicts", response_model=list[AuditVerdict])
    def list_verdicts(limit: int = 25) -> list[AuditVerdict]:
        return ledger.recent_verdicts(limit=limit)

    @app.get("/api/metrics")
    def metrics() -> dict:
        recent = ledger.recent_verdicts(limit=5000)
        counts = {st.value: 0 for st in VerdictStatus}
        for v in recent:
            counts[v.status.value] = counts.get(v.status.value, 0) + 1
        ok, msg = ledger.verify_chain()
        return {
            "total_logged": ledger.count(),
            "status_counts": counts,
            "chain_verified": ok,
            "chain_message": msg,
        }

    @app.get("/api/policies")
    def get_policies() -> dict:
        return engine.policy.model_dump(mode="json")

    return app


app = create_app(seed_demo=True)
