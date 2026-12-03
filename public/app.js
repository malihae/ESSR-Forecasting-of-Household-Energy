/* ESSR dashboard: no framework, no chart library. Reads public/data/dashboard.json
   for display and posts to /api/whatif for scenarios. */

"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

const state = {
  data: null,
  runKey: null,
  household: null,
  scenario: null,
  apiReady: false,
  busy: false,
  dirty: false,
  scenarios: 5000,
  threshold: 0.5,
  scales: { pv: 1, demand: 1, gas: 1 },
};

/* ---------- formatting ---------- */

const esc = (value) =>
  String(value).replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]));

const pct = (value, digits = 0) =>
  value === null || value === undefined || !Number.isFinite(value) ? "—" : `${(value * 100).toFixed(digits)}%`;

const pp = (value) =>
  value === null || value === undefined || !Number.isFinite(value)
    ? "—"
    : `${value >= 0 ? "+" : "−"}${Math.abs(value * 100).toFixed(1)} pp`;

const num = (value, digits = 0) =>
  value === null || value === undefined || !Number.isFinite(value) ? "—" : value.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits });

const monthLabel = (iso) => {
  if (!iso) return "";
  const [year, month] = String(iso).split("-");
  return `${MONTHS[Number(month) - 1] || month} ${year}`;
};

const shortMonth = (iso) => {
  const month = Number(String(iso).split("-")[1]);
  return MONTHS[month - 1] || "";
};

/* ---------- SVG helpers ---------- */

const attr = (map) =>
  Object.entries(map)
    .filter(([, value]) => value !== undefined && value !== null)
    .map(([key, value]) => `${key}="${value}"`)
    .join(" ");

const tag = (name, attrs, inner = "") => `<${name} ${attr(attrs)}>${inner}</${name}>`;

const line = (x1, y1, x2, y2, attrs = {}) => tag("line", { x1, y1, x2, y2, ...attrs });

const text = (x, y, content, attrs = {}) =>
  tag("text", { x, y, ...attrs }, esc(content));

const niceCeiling = (value) => {
  const minimum = Math.max(1, value);
  if (minimum <= 1) return 1;
  return Math.ceil(minimum * 4) / 4;
};

const xScale = (value, min, max, left, right) =>
  left + ((Math.min(Math.max(value, min), max) - min) / (max - min)) * (right - left);

// Narrow viewports get a smaller viewBox rather than shrunken text.
const isCompact = () => window.innerWidth < 720;

/* ---------- data access ---------- */

const run = () => state.data.runs[state.runKey];
const entry = () => run().households[state.household];
const meta = () => state.data.meta;

function view() {
  const base = entry();
  const scenario = state.scenario;
  if (!scenario) return { ...base, mode: "stored" };
  return {
    ...base,
    mean: scenario.mean,
    std: scenario.std,
    p05: scenario.p05,
    p10: scenario.p10,
    p50: scenario.p50,
    p90: scenario.p90,
    p95: scenario.p95,
    hist: scenario.hist,
    monthly_q05: scenario.monthly_q05,
    monthly_q10: scenario.monthly_q10,
    monthly_q50: scenario.monthly_q50,
    monthly_q90: scenario.monthly_q90,
    monthly_q95: scenario.monthly_q95,
    prob_meet: scenario.prob_meet,
    threshold: scenario.threshold,
    mode: "scenario",
  };
}

/* ---------- render: masthead ---------- */

function renderLedger() {
  const info = meta();
  const dataset = info.dataset || {};
  const current = run();
  const target = dataset.real ? "measured data" : "synthetic data";
  const engine = `<span class="engine ${current.mode === "demo" ? "demo" : ""}"><b>${esc(current.label)}</b></span>`;
  const items = [
    `${esc(dataset.name || "Dataset")} <span>${esc(dataset.licence || target)}</span>`,
    `<b>${num(current.summary.n)}</b> households`,
    `${monthLabel(dataset.first_month)} – ${monthLabel(dataset.last_month)}`,
    `<b>${info.split.train_months}</b> train + <b>${info.split.horizon}</b> test months`,
    engine,
    `generated ${new Date(current.generated_at).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })}`,
  ];
  $("#ledger").innerHTML = items.map((item) => `<span>${item}</span>`).join("");
  const link = $("#dataset-link");
  if (dataset.url) link.href = dataset.url;
  $("#footer-run").textContent =
    `${current.label} · ${current.mode} · ${num(current.summary.n)} households · ` +
    `${info.scenarios.toLocaleString("en-US")} scenarios per household · seed ${info.seed}.`;
}

/* ---------- render: gauge ---------- */

function gaugeSvg(v) {
  const compact = isCompact();
  const W = compact ? 440 : 760;
  const H = 176;
  const left = 8;
  const right = W - 8;
  const axisY = 142;
  const bandY = 78;
  const actualY = 116;
  const ceiling = niceCeiling(Math.max(v.p95, v.actual_annual, v.threshold) * 1.02);
  const x = (value) => xScale(value, 0, ceiling, left, right);
  const ticks = [];
  const step = compact || ceiling > 1 ? 0.5 : 0.25;
  for (let value = 0; value <= ceiling + 1e-9; value += step) ticks.push(Number(value.toFixed(4)));

  const parts = [];
  parts.push(line(left, axisY, right, axisY, { stroke: "#a7b6a8", "stroke-width": 1 }));
  ticks.forEach((value) => {
    parts.push(line(x(value), axisY, x(value), axisY + 6, { stroke: "#a7b6a8", "stroke-width": 1 }));
    parts.push(text(x(value), axisY + 20, `${Math.round(value * 100)}%`, { "text-anchor": "middle", "font-size": 11 }));
  });

  // 5-95 whisker, then the 10-90 band.
  parts.push(line(x(v.p05), bandY, x(v.p95), bandY, { stroke: "#b17a12", "stroke-width": 1.5 }));
  [v.p05, v.p95].forEach((value) => {
    parts.push(line(x(value), bandY - 6, x(value), bandY + 6, { stroke: "#b17a12", "stroke-width": 1.5 }));
  });
  parts.push(
    tag("rect", {
      x: x(v.p10),
      y: bandY - 10,
      width: Math.max(1, x(v.p90) - x(v.p10)),
      height: 20,
      fill: "#ecd9b0",
      stroke: "#b17a12",
      "stroke-width": 1,
      rx: 1,
    })
  );

  // Median.
  parts.push(line(x(v.p50), bandY - 18, x(v.p50), bandY + 18, { stroke: "#17251f", "stroke-width": 2.5 }));
  parts.push(
    text(x(v.p50), bandY - 26, pct(v.p50), {
      "text-anchor": "middle",
      "font-size": 13,
      "font-weight": 600,
      fill: "#17251f",
    })
  );

  // Actual outcome.
  const ax = x(v.actual_annual);
  parts.push(`<polygon points="${ax},${actualY - 6} ${ax + 6},${actualY} ${ax},${actualY + 6} ${ax - 6},${actualY}" fill="#17251f" />`);
  parts.push(line(ax, actualY + 8, ax, actualY + 18, { stroke: "#17251f", "stroke-width": 1 }));
  const anchor = ax > right - 60 ? "end" : "middle";
  parts.push(
    text(ax + (anchor === "end" ? 4 : 0), actualY + 32, `actual ${pct(v.actual_annual, 1)}`, {
      "text-anchor": anchor,
      "font-size": 11,
      fill: "#5d6d63",
    })
  );

  // Target line.
  if (v.threshold <= ceiling) {
    const tx = x(v.threshold);
    parts.push(line(tx, 18, tx, axisY, { stroke: "#9d3a24", "stroke-width": 1.5, "stroke-dasharray": "4 3" }));
    parts.push(
      text(tx + (tx > right - 80 ? -6 : 6), 16, `target ${pct(v.threshold)}`, {
        "text-anchor": tx > right - 80 ? "end" : "start",
        "font-size": 11,
        fill: "#9d3a24",
      })
    );
  }

  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(
    `Annual energy self-sufficiency distribution. Median ${pct(v.p50, 1)}, 10th to 90th percentile ${pct(v.p10, 1)} to ${pct(v.p90, 1)}, actual ${pct(v.actual_annual, 1)}.`
  )}">${parts.join("")}</svg>`;
}

function renderGauge() {
  const v = view();
  const title = $("#gauge-title");
  const months = entry().test_months || [];
  title.textContent = `${state.household} · ${state.scenario ? "scenario" : "forecast"} · test year ${
    months.length ? `${monthLabel(months[0])} – ${monthLabel(months[months.length - 1])}` : ""
  }`;
  $("#gauge").innerHTML = gaugeSvg(v);

  const threshold = state.scenario ? state.scenario.threshold : meta().threshold;
  const prob = threshold === entry().threshold ? v.prob_meet : state.scenario ? v.prob_meet : null;

  const stats = [
    ["Median annual ESSR", pct(v.p50, 1)],
    ["80% interval", `${pct(v.p10, 0)} to ${pct(v.p90, 0)}`],
    [`Chance of ${pct(threshold)} or more`, prob === null ? "run scenario" : pct(prob, 0)],
    ["Actual outcome", pct(v.actual_annual, 1)],
  ];
  $("#hero-stats").innerHTML = stats
    .map(([label, value]) => `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`)
    .join("");
}

/* ---------- render: annual energy ---------- */

function renderEnergy() {
  const energy = entry().annual_energy || { pv: 0, elec: 0, gas: 0 };
  const total = Math.max(energy.pv, energy.elec, energy.gas, 1);
  const rows = [
    ["pv", "Solar generated", energy.pv],
    ["elec", "Electricity used", energy.elec],
    ["gas", "Gas used", energy.gas],
  ];
  $("#energy").innerHTML =
    rows
      .map(([kind, label, value]) => {
        const width = value > 0 ? Math.max(0.8, (value / total) * 100) : 0;
        return (
          `<div class="energy-row"><span class="label">${label}</span>` +
          `<span class="bar ${kind}" role="img" aria-label="${label}: ${num(value)} MJ"><span style="width:${width}%"></span></span>` +
          `<span class="value">${num(value)} MJ</span></div>`
        );
      })
      .join("") +
    `<p class="energy-note">Actual test-year totals; scenario scaling does not change them. ESSR = solar ÷ (electricity + gas).</p>`;
}

/* ---------- render: histogram ---------- */

function histogramSvg(v) {
  const counts = (v.hist && v.hist.counts) || [];
  const edges = (v.hist && v.hist.edges) || [];
  if (counts.length < 2 || edges.length !== counts.length + 1) {
    return `<p class="hint">No distribution available for this run.</p>`;
  }
  const W = isCompact() ? 440 : 640;
  const H = 264;
  const left = 52;
  const right = W - 16;
  const top = 16;
  const bottom = H - 42;
  const max = Math.max(...counts, 1);
  const span = edges[edges.length - 1] - edges[0] || 1;
  const y = (count) => bottom - (count / max) * (bottom - top);
  const x = (value) => left + ((value - edges[0]) / span) * (right - left);
  const barWidth = (right - left) / counts.length;
  const parts = [];

  [0, max / 2, max].forEach((value) => {
    parts.push(line(left, y(value), right, y(value), { stroke: "#dce3d8", "stroke-width": 1 }));
    parts.push(text(left - 8, y(value) + 4, num(value), { "text-anchor": "end", "font-size": 10 }));
  });

  parts.push(
    tag("rect", { x: x(v.threshold), y: top, width: Math.max(0, right - x(v.threshold)), height: bottom - top, fill: "#9d3a24", "fill-opacity": 0.05 })
  );

  counts.forEach((count, index) => {
    const value = edges[index];
    parts.push(
      tag(
        "rect",
        {
          x: left + index * barWidth + 0.5,
          y: y(count),
          width: Math.max(0.5, barWidth - 1),
          height: Math.max(0, bottom - y(count)),
          fill: value >= v.threshold ? "#b17a12" : "#cbb98f",
        },
        tag("title", {}, `${pct(value, 0)} to ${pct(edges[index + 1], 0)}: ${num(count)} scenarios`)
      )
    );
  });

  if (v.threshold <= edges[edges.length - 1]) {
    parts.push(line(x(v.threshold), top, x(v.threshold), bottom, { stroke: "#9d3a24", "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
  }
  if (v.actual_annual <= edges[edges.length - 1]) {
    parts.push(line(x(v.actual_annual), top, x(v.actual_annual), bottom, { stroke: "#17251f", "stroke-width": 1.4 }));
    parts.push(text(x(v.actual_annual), top + 10, "actual", { "text-anchor": "middle", "font-size": 10, fill: "#17251f" }));
  }

  const tickStep = isCompact() ? 0.5 : 0.25;
  for (let value = 0; value <= edges[edges.length - 1] + 1e-9; value += tickStep) {
    parts.push(text(x(value), bottom + 18, pct(value), { "text-anchor": "middle", "font-size": 10 }));
  }

  parts.push(text((left + right) / 2, H - 4, "annual ESSR", { "text-anchor": "middle", "font-size": 11 }));
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(
    `Histogram of simulated annual ESSR for ${state.household}. Median ${pct(v.p50, 1)}.`
  )}">${parts.join("")}</svg>`;
}

/* ---------- render: monthly fan ---------- */

function fanSvg(v) {
  const q10 = v.monthly_q10 || [];
  const q50 = v.monthly_q50 || [];
  const q90 = v.monthly_q90 || [];
  const actual = entry().actual_monthly || [];
  const months = entry().test_months || [];
  if (q10.length < 2) return `<p class="hint">No monthly band for this run.</p>`;

  const W = isCompact() ? 440 : 640;
  const H = 258;
  const left = 46;
  const right = W - 14;
  const top = 18;
  const bottom = H - 38;
  const values = [...q90, ...q10, ...actual.filter((value) => Number.isFinite(value))];
  const rawMax = Math.max(...values.filter((value) => Number.isFinite(value)), 0.1);
  // Zoom to the data: unlike the gauge, this chart does not need a fixed 0-1 axis.
  const max = Math.max(0.1, Math.ceil(rawMax * 1.12 * 10) / 10);
  const step = (right - left) / q10.length;
  const x = (index) => left + (index + 0.5) * step;
  const y = (value) => bottom - (Math.min(Math.max(value, 0), max) / max) * (bottom - top);
  const parts = [];

  for (let value = 0; value <= max + 1e-9; value += max / 4) {
    parts.push(line(left, y(value), right, y(value), { stroke: "#dce3d8", "stroke-width": 1 }));
    parts.push(text(left - 8, y(value) + 4, pct(value), { "text-anchor": "end", "font-size": 10 }));
  }

  const band =
    q10.map((value, index) => `${index === 0 ? "M" : "L"}${x(index).toFixed(1)},${y(value).toFixed(1)}`).join(" ") +
    " " +
    q90
      .map((value, index) => ({ value, index }))
      .reverse()
      .map(({ value, index }) => `L${x(index).toFixed(1)},${y(value).toFixed(1)}`)
      .join(" ") +
    " Z";
  parts.push(tag("path", { d: band, fill: "#ecd9b0", "fill-opacity": 0.7, stroke: "none" }));

  parts.push(
    tag("path", {
      d: q50.map((value, index) => `${index === 0 ? "M" : "L"}${x(index).toFixed(1)},${y(value).toFixed(1)}`).join(" "),
      fill: "none",
      stroke: "#b17a12",
      "stroke-width": 2,
    })
  );

  // Break the actual line where a month has no meaningful ratio.
  let path = "";
  let drawing = false;
  actual.forEach((value, index) => {
    if (!Number.isFinite(value)) {
      drawing = false;
      return;
    }
    path += `${drawing ? "L" : "M"}${x(index).toFixed(1)},${y(value).toFixed(1)} `;
    drawing = true;
  });
  parts.push(tag("path", { d: path.trim(), fill: "none", stroke: "#17251f", "stroke-width": 1.6 }));
  actual.forEach((value, index) => {
    if (Number.isFinite(value)) {
      parts.push(tag("circle", { cx: x(index), cy: y(value), r: 2.6, fill: "#17251f" }, tag("title", {}, `${months[index] || index + 1}: ${pct(value, 1)}`)));
    }
  });

  const labelEvery = isCompact() ? 3 : 2;
  months.forEach((month, index) => {
    if (index % labelEvery === 0) {
      parts.push(text(x(index), bottom + 18, shortMonth(month), { "text-anchor": "middle", "font-size": 10 }));
    }
  });
  parts.push(text((left + right) / 2, H - 2, "month of the test year", { "text-anchor": "middle", "font-size": 11 }));
  parts.push(line(right - 96, top + 2, right - 72, top + 2, { stroke: "#b17a12", "stroke-width": 2 }));
  parts.push(text(right - 68, top + 6, "median", { "font-size": 10 }));
  parts.push(line(right - 96, top + 18, right - 72, top + 18, { stroke: "#17251f", "stroke-width": 1.6 }));
  parts.push(text(right - 68, top + 22, "actual", { "font-size": 10 }));

  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(
    `Monthly self-sufficiency: simulated 10th to 90th percentile band, median, and the actual test year for ${state.household}.`
  )}">${parts.join("")}</svg>`;
}

/* ---------- render: scatter ---------- */

function scatterSvg() {
  const points = run().scatter || [];
  if (points.length < 2) return "";
  const W = 400;
  const H = 300;
  const left = 44;
  const right = W - 14;
  const top = 14;
  const bottom = H - 40;
  const max = Math.max(...points.map((point) => Math.max(point.actual, point.predicted)), 0.2) * 1.08;
  const x = (value) => left + (Math.min(value, max) / max) * (right - left);
  const y = (value) => bottom - (Math.min(value, max) / max) * (bottom - top);
  const parts = [];

  [0, max / 2, max].forEach((value) => {
    parts.push(line(left, y(value), right, y(value), { stroke: "#dce3d8", "stroke-width": 1 }));
    parts.push(text(left - 8, y(value) + 4, pct(value), { "text-anchor": "end", "font-size": 10 }));
  });
  parts.push(line(left, bottom, right, bottom, { stroke: "#a7b6a8", "stroke-width": 1 }));
  parts.push(line(left, bottom, left, top, { stroke: "#a7b6a8", "stroke-width": 1 }));
  parts.push(line(x(0), y(0), x(max), y(max), { stroke: "#5d6d63", "stroke-width": 1, "stroke-dasharray": "4 3" }));

  points.forEach((point) => {
    const current = point.id === state.household;
    parts.push(
      tag(
        "circle",
        {
          cx: x(point.actual),
          cy: y(point.predicted),
          r: current ? 5.5 : 3,
          fill: current ? "#b17a12" : "#1e6273",
          "fill-opacity": current ? 1 : 0.6,
          stroke: current ? "#17251f" : "none",
          "stroke-width": current ? 1.5 : 0,
        },
        tag("title", {}, `${point.id}: actual ${pct(point.actual, 1)}, predicted ${pct(point.predicted, 1)}`)
      )
    );
  });

  parts.push(text((left + right) / 2, H - 10, "actual annual ESSR", { "text-anchor": "middle", "font-size": 11 }));
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Scatter of predicted against actual annual self-sufficiency for ${points.length} households. Selected household highlighted.">${parts.join("")}</svg>`;
}

/* ---------- render: validation ---------- */

function renderValidation() {
  const current = run();
  const validation = current.validation || {};
  const rows = [];
  const baseline = validation.baseline;
  const modelCoverage = (validation.coverage && validation.coverage.by_variable) || {};

  const push = (model, payload, tagText, coverage) => {
    (payload && payload.point ? payload.point : []).forEach((row) => {
      rows.push({
        model,
        tag: tagText,
        variable: row.variable === "elec" ? "electricity" : row.variable,
        mae: num(row.MAE, 1),
        rmse: num(row.RMSE, 1),
        mase: row.MASE === null || row.MASE === undefined ? "—" : num(row.MASE, 3),
        coverage:
          coverage && Number.isFinite(Number(coverage[row.variable]))
            ? `${Number(coverage[row.variable]).toFixed(1)}%`
            : "—",
      });
    });
  };

  push("Seasonal naive", baseline, "baseline", null);
  push(current.label, validation, current.mode === "demo" ? "demo" : current.mode, modelCoverage);

  $("#validation tbody").innerHTML = rows
    .map(
      (row, index) =>
        `<tr class="${index === 0 || (baseline && index === (baseline.point || []).length) ? "model-start" : ""}">` +
        `<td class="model">${esc(row.model)}${row.tag ? ` <span class="tag">${esc(row.tag)}</span>` : ""}</td>` +
        `<td>${esc(row.variable)}</td><td>${row.mae}</td><td>${row.rmse}</td><td>${row.mase}</td><td>${row.coverage}</td></tr>`
    )
    .join("");

  $("#table-caption").textContent =
    `Held-out ${meta().split.horizon} months, averaged over ${num(current.summary.n)} households. ` +
    `MAE and RMSE in MJ per month; coverage is the share of outcomes inside the 10–90% interval.`;

  const distribution = current.distribution || {};
  const stats = [
    ["Annual ESSR MAE", num(distribution.mae_annual, 4)],
    ["Mean bias", distribution.bias_annual === undefined ? "—" : `${distribution.bias_annual >= 0 ? "+" : "−"}${Math.abs(distribution.bias_annual).toFixed(4)}`],
    ["KS statistic", `${num(distribution.ks_stat, 3)} (p ${num(distribution.ks_p, 3)})`],
    ["Wasserstein distance", num(distribution.wasserstein, 4)],
    ["Mean interval width", num(distribution.mean_interval_width, 3)],
    ["Households", num(current.summary.n)],
  ];
  $("#stats").innerHTML = stats.map(([label, value]) => `<dt>${esc(label)}</dt><dd>${esc(value)}</dd>`).join("");
}

/* ---------- render: run picker ---------- */

function renderRunOptions() {
  const runs = Object.entries(state.data.runs).sort(
    ([a], [b]) => (b === state.runKey) - (a === state.runKey)
  );
  const container = $("#run-options");
  if (runs.length < 2) {
    const current = run();
    container.innerHTML = `<p class="hint" style="margin:0">${esc(current.label)} · ${esc(current.mode)}. ${esc(
      current.engine || ""
    )}</p>`;
    container.dataset.single = "true";
    return;
  }
  container.innerHTML =
    runs
      .map(
        ([key, value]) =>
          `<label><input type="radio" name="run" value="${esc(key)}" ${key === state.runKey ? "checked" : ""}>` +
          `<span><b>${esc(value.label)}</b><span class="sub">${esc(value.engine || value.mode)}</span></span></label>`
      )
      .join("") +
    `<p class="hint" style="margin:2px 0 0">Forecasts were produced offline; this page replays them. The stand-in is a demo, not the paper's model.</p>`;
}

function renderHouseholds() {
  const ids = Object.keys(run().households).sort();
  $("#household").innerHTML = ids.map((id) => `<option value="${esc(id)}" ${id === state.household ? "selected" : ""}>${esc(id)}</option>`).join("");
}

/* ---------- orchestration ---------- */

function renderAll() {
  renderLedger();
  renderGauge();
  renderEnergy();
  $("#histogram").innerHTML = histogramSvg(view());
  $("#fan").innerHTML = fanSvg(view());
  $("#scatter").innerHTML = scatterSvg();
  renderValidation();
}

function setStatus(message, isError = false) {
  const node = $("#status");
  node.innerHTML = message;
  node.style.color = isError ? "var(--risk)" : "";
}

function showAlert(message) {
  const node = $("#alert");
  if (!message) {
    node.hidden = true;
    node.textContent = "";
    return;
  }
  node.hidden = false;
  node.textContent = message;
}

function setBusy(busy) {
  state.busy = busy;
  $("#run").disabled = busy || !state.apiReady;
  $("#run").textContent = busy ? "Running…" : "Run scenario";
}

function syncControlsFromState() {
  $("#pv-scale").value = state.scales.pv;
  $("#demand-scale").value = state.scales.demand;
  $("#gas-scale").value = state.scales.gas;
  $("#threshold").value = state.threshold;
  $("#pv-value").textContent = `${Math.round(state.scales.pv * 100)}%`;
  $("#demand-value").textContent = `${Math.round(state.scales.demand * 100)}%`;
  $("#gas-value").textContent = `${Math.round(state.scales.gas * 100)}%`;
  $("#threshold-value").textContent = `${Math.round(state.threshold * 100)}%`;
  $("#scenarios").value = String(state.scenarios);
  const hasGas = (entry().annual_energy && entry().annual_energy.gas) > 0;
  $("#gas-field").hidden = !hasGas;
}

function selectHousehold(id) {
  state.household = id;
  state.scenario = null;
  state.dirty = false;
  showAlert(null);
  syncControlsFromState();
  renderAll();
  setStatus("");
}

function selectRun(key) {
  state.runKey = key;
  state.scenario = null;
  state.dirty = false;
  const ids = Object.keys(run().households).sort();
  state.household = ids.includes(state.household) ? state.household : ids[0];
  state.threshold = Number(meta().threshold);
  renderRunOptions();
  renderHouseholds();
  syncControlsFromState();
  renderAll();
  setStatus("");
}

async function runScenario(event) {
  if (event) event.preventDefault();
  if (!state.apiReady || state.busy) return;
  showAlert(null);
  setBusy(true);
  setStatus("Running the Monte Carlo…");
  try {
    const response = await fetch("api/whatif", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({
        household_id: state.household,
        run: state.runKey,
        pv_scale: state.scales.pv,
        demand_scale: state.scales.demand,
        gas_scale: state.scales.gas,
        scenarios: state.scenarios,
        threshold: state.threshold,
      }),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = typeof payload.detail === "string" ? payload.detail : "The API rejected the scenario.";
      throw new Error(detail);
    }
    state.scenario = payload;
    state.dirty = false;
    renderAll();
    setStatus(
      `Computed in ${num(payload.elapsed_ms, 0)} ms · ${num(payload.scenarios)} scenarios · ` +
        `mean ${pct(payload.mean, 1)} · chance ${pct(payload.prob_meet, 0)}`
    );
  } catch (error) {
    setStatus("Scenario failed.", true);
    showAlert(
      `${error.message} If the API is not running, start it with "uvicorn api.index:app --reload" ` +
        `or open the deployed site.`
    );
  } finally {
    setBusy(false);
  }
}

function bindEvents() {
  $("#household").addEventListener("change", (event) => selectHousehold(event.target.value));

  $("#run-options").addEventListener("change", (event) => {
    if (event.target.name === "run") selectRun(event.target.value);
  });

  const ranges = [
    ["pv-scale", "pv-value", "pv"],
    ["demand-scale", "demand-value", "demand"],
    ["gas-scale", "gas-value", "gas"],
    ["threshold", "threshold-value", "threshold"],
  ];
  ranges.forEach(([inputId, outputId, key]) => {
    const input = $(`#${inputId}`);
    input.addEventListener("input", () => {
      const value = Number(input.value);
      $(`#${outputId}`).textContent = `${Math.round(value * 100)}%`;
      if (key === "threshold") state.threshold = value;
      else state.scales[key] = value;
      state.dirty = true;
      if (state.apiReady) setStatus("Controls changed. Run the scenario to update the charts.");
    });
  });

  $("#scenarios").addEventListener("change", (event) => {
    state.scenarios = Number(event.target.value);
    state.dirty = true;
  });

  $("#scenario-form").addEventListener("submit", runScenario);

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (!state.data) return;
      renderGauge();
      $("#histogram").innerHTML = histogramSvg(view());
      $("#fan").innerHTML = fanSvg(view());
      $("#scatter").innerHTML = scatterSvg();
    }, 160);
  });
  $("#reset").addEventListener("click", () => {
    state.scales = { pv: 1, demand: 1, gas: 1 };
    state.threshold = Number(meta().threshold);
    state.scenario = null;
    state.dirty = false;
    showAlert(null);
    syncControlsFromState();
    renderAll();
    setStatus("Reset to the forecast as published.");
  });
}

async function probeApi() {
  try {
    const response = await fetch("api/health", { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error();
    const payload = await response.json();
    state.apiReady = payload.status === "ok";
  } catch {
    state.apiReady = false;
  }

  const controls = ["#pv-scale", "#demand-scale", "#gas-scale", "#threshold", "#scenarios"];
  controls.forEach((selector) => {
    $(selector).disabled = !state.apiReady;
  });
  $("#api-hint").hidden = state.apiReady;
  $("#run").disabled = !state.apiReady || state.busy;
  if (!state.apiReady) {
    setStatus("Saved run shown. Scenario controls are offline on this host.");
  }
}

function boot(payload) {
  state.data = payload;
  if (!payload || !payload.runs || !Object.keys(payload.runs).length) {
    throw new Error("the payload has no runs");
  }
  const keys = Object.keys(payload.runs);
  state.runKey = payload.default_run && payload.runs[payload.default_run] ? payload.default_run : keys[0];
  const ids = Object.keys(run().households).sort();
  state.household = ids[0];
  state.threshold = Number(meta().threshold ?? 0.5);
  state.scenarios = Number(meta().scenarios ?? 5000);

  renderRunOptions();
  renderHouseholds();
  syncControlsFromState();
  bindEvents();
  renderAll();

  setStatus(`${num(run().summary.n)} households loaded from the ${run().label} run.`);
  probeApi();
}

async function start() {
  try {
    const response = await fetch("data/dashboard.json", { cache: "no-cache" });
    if (!response.ok) throw new Error(`data/dashboard.json returned ${response.status}`);
    boot(await response.json());
  } catch (error) {
    $("#main").innerHTML = `
      <div class="fatal">
        <h2>The forecast payload is not here yet</h2>
        <p>This page reads <code>public/data/dashboard.json</code>. Build it from the repository root:</p>
        <pre>pip install -r requirements-pipeline.txt
python -m src.pipeline --backend standin</pre>
        <p>Then reload. Details: ${esc(error.message)}</p>
      </div>`;
  }
}

start();
