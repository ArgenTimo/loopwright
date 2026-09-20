// Right drawer "Details" (§21.2): spec summary + palette, critic scores/issues, check.json and
// audio_qc.json tables, pending CC0 assets with approve, the LLM call log and any error.
//
// Everything is read out of `JobDetail` defensively: a job that stopped at SPEC has almost none
// of it, and the panel must still render without holes.

import { fileUrl } from "../api.js";
import { $, clear, el, fmtDate, fmtNum, show } from "./dom.js";

const SHEETS = [
  ["preview/contact.png", "contact sheet"],
  ["preview/motion.png", "motion sheet"],
  ["preview/seam.png", "seam sheet"],
  ["preview/preview.mp4", "preview.mp4"],
  ["render/final.mp4", "final.mp4"],
];

const section = (title, ...body) =>
  el("section", { class: "section" }, el("h3", {}, title), ...body.flat().filter(Boolean));

const note = (text) => el("p", { class: "dim", text });

function kv(pairs) {
  const dl = el("dl", { class: "kv" });
  for (const [k, v] of pairs) {
    if (v == null || v === "") continue;
    dl.append(el("dt", { text: k }), el("dd", { text: String(v) }));
  }
  return dl.children.length ? dl : null;
}

function palette(ramps) {
  const names = Object.keys(ramps || {});
  if (!names.length) return null;
  return names.map((name) =>
    el(
      "div",
      { class: "ramp" },
      el("span", { class: "ramp-name", text: name, title: name }),
      el(
        "div",
        { class: "swatches" },
        (ramps[name] || []).map((hex) =>
          el("span", { class: "swatch", style: `background:${hex}`, title: `${name}: ${hex}` }),
        ),
      ),
    ),
  );
}

function layersPlan(summary) {
  const layers = summary.layers || summary.layers_plan || summary.spec?.layers;
  if (!Array.isArray(layers) || !layers.length) return null;
  return section(
    `Layers (${layers.length})`,
    layers.map((l, i) =>
      el("div", { class: "llm-row" }, el("span", { class: "role", text: typeof l === "string" ? l : l.name || l.effect || `layer ${i}` }), el("span", { class: "dim", text: typeof l === "object" ? l.effect || "" : "" }), el("span", {})),
    ),
  );
}

function checkTable(checks) {
  const table = el(
    "table",
    { class: "table" },
    el(
      "thead",
      {},
      el(
        "tr",
        {},
        el("th", { class: "mark", text: "" }),
        el("th", { text: "id" }),
        el("th", { text: "check" }),
        el("th", { text: "value" }),
        el("th", { text: "limit" }),
      ),
    ),
  );
  const body = el("tbody");
  for (const c of checks) {
    const passed = c.passed !== false;
    const warn = Boolean(c.warning);
    body.append(
      el(
        "tr",
        { dataset: { pass: String(passed), warn: String(warn) }, title: c.fix_hint || "" },
        el("td", { class: "mark", text: passed ? (warn ? "!" : "✓") : "✕" }),
        el("td", { text: c.id ?? "" }),
        el("td", { text: c.name ?? "" }),
        el("td", { class: "num", text: fmtNum(c.value) }),
        el("td", { class: "num", text: fmtNum(c.threshold) }),
      ),
    );
  }
  table.append(body);
  return table;
}

function reportSection(title, report) {
  if (!report) return section(title, note("not run"));
  const head = el(
    "p",
    { class: report.passed === false ? "bad" : "ok" },
    report.summary || (report.passed ? "passed" : "not passed"),
  );
  const checks = Array.isArray(report.checks) ? report.checks : null;
  return section(title, head, checks && checks.length ? checkTable(checks) : null);
}

function criticSection(critique) {
  if (!critique) return section("Critic", note("not run"));
  const scores = Object.entries(critique.scores || {});
  const verdict = critique.computed_pass ? "pass" : "not passed";
  return section(
    `Critic · round ${critique.round ?? "?"}`,
    el(
      "p",
      { class: critique.computed_pass ? "ok" : "bad" },
      `overall ${critique.overall ?? "—"} · ${verdict}${critique.unresolved ? " · unresolved after max rounds" : ""}`,
    ),
    scores.length
      ? el(
          "div",
          { class: "scores" },
          scores.map(([k, v]) =>
            el("span", { class: "score", dataset: { low: String(Number(v) < 7) } }, `${k} `, el("b", { text: String(v) })),
          ),
        )
      : null,
    (critique.issues || []).map((i) =>
      el(
        "div",
        { class: "issue", dataset: { sev: String(i.severity || "minor") } },
        el("span", { class: "issue-id", text: `${i.severity || "?"} · ${i.id || ""}` }),
        el("div", { text: i.description || i.fix || "" }),
      ),
    ),
  );
}

function assetsSection(assets, onApprove, freesound) {
  if (!assets || !assets.length) return null;
  return section(
    `Pending assets (${assets.length})`,
    note("Fetched CC0 audio must be approved before the final render."),
    assets.map((a) => {
      const btn = el("button", {
        class: "ghost-btn",
        type: "button",
        text: "Approve",
        onclick: async () => {
          btn.disabled = true;
          btn.textContent = "…";
          await onApprove(a.id, btn);
        },
      });
      return el(
        "div",
        { class: "asset" },
        el(
          "div",
          { class: "grow" },
          el("div", { class: "mono", text: a.id }),
          a.source_url
            ? el("a", { href: a.source_url, target: "_blank", rel: "noreferrer noopener", class: "mono", text: a.source_url })
            : null,
          a.license ? el("div", { class: "mono dim", text: a.license }) : null,
        ),
        btn,
      );
    }),
    freesound === false ? note("FREESOUND_API_KEY is not set in this process.") : null,
  );
}

function llmSection(calls) {
  if (!Array.isArray(calls) || !calls.length) return section("LLM calls", note("none yet"));
  const rows = [...calls].sort((a, b) => (a.seq ?? 0) - (b.seq ?? 0));
  return section(
    `LLM calls (${rows.length})`,
    rows.map((c) =>
      el(
        "div",
        { class: "llm-row", dataset: { status: String(c.status || "") }, title: `${c.role} · ${c.status} · ${fmtDate(c.ts)}` },
        el("span", { class: "role", text: c.role || "?" }),
        el("span", { class: "dim", text: c.turns == null ? "—" : `${c.turns}t` }),
        el("span", { class: "dim", text: c.duration_s == null ? "—" : `${Number(c.duration_s).toFixed(1)}s` }),
      ),
    ),
  );
}

function artifactsSection(jobId, artifacts) {
  const present = SHEETS.filter(([p]) => (artifacts || []).includes(p));
  if (!present.length) return null;
  return section(
    "Artifacts",
    present.map(([p, label]) =>
      el(
        "div",
        { class: "llm-row" },
        el("a", { class: "role", href: fileUrl(jobId, p), target: "_blank", rel: "noreferrer noopener", text: label }),
        el("span", {}),
        el("span", {}),
      ),
    ),
  );
}

/**
 * @param {object|null} detail JobDetail from `GET /api/jobs/{id}`
 * @param {{onApproveAsset: (id: string) => Promise<void>, freesound?: boolean, error?: string|null}} opts
 */
export function renderDetails(detail, { onApproveAsset, freesound = null, error = null } = {}) {
  const host = $("details");
  const slugEl = $("details-slug");
  clear(host);
  if (!detail) {
    slugEl.textContent = "";
    host.append(el("p", { class: "drawer-empty", text: "Select a job to see its spec, checks and LLM calls." }));
    return;
  }
  const job = detail.job && typeof detail.job === "object" ? detail.job : detail;
  const s = detail.review_summary || detail.review || {};
  slugEl.textContent = job.slug || job.id || "";

  const failedIn = (job.flags || {}).failed_in || (job.flags || {}).cancelled_in || s.failed_stage;
  const errText = error || job.error;
  if (errText) {
    host.append(
      section(
        failedIn ? `Error in ${failedIn}` : "Error",
        el("div", { class: "errbox", text: String(errText) }),
      ),
    );
  }

  host.append(
    section(
      "Scene",
      s.concept ? el("p", { text: s.concept }) : note("No spec yet."),
      kv([
        ["purpose", s.purpose || job.purpose],
        ["hours", s.duration_hours],
        ["viewpoint", s.viewpoint],
        ["setting", s.setting],
        ["state", job.state],
        ["created", fmtDate(job.created_at)],
        ["updated", fmtDate(job.updated_at)],
      ]),
    ),
  );

  const ramps = palette(s.palette);
  if (ramps) host.append(section("Palette", ramps));

  const layers = layersPlan(s);
  if (layers) host.append(layers);

  host.append(criticSection(s.critique));
  host.append(reportSection("Visual checks", s.visual_checks));
  host.append(reportSection("Audio QC", s.audio_qc));

  const assets = assetsSection(s.pending_assets, onApproveAsset, freesound);
  if (assets) host.append(assets);

  if (s.metadata) {
    host.append(
      section(
        "Publish metadata",
        kv([
          ["title", s.metadata.title],
          ["tags", (s.metadata.tags || []).join(", ")],
        ]),
        s.metadata.description ? el("p", { class: "dim", text: String(s.metadata.description).split("\n")[0] }) : null,
      ),
    );
  }

  host.append(llmSection(detail.llm || detail.llm_calls));

  const arts = artifactsSection(job.id, detail.artifacts);
  if (arts) host.append(arts);

  show(host, true);
}
