/* Interactive companion to the Assignment 3 workflow.
   One page, five steps that follow the workflow diagram; one selected series shared by every view.
   Model results come from data.js (written by the Python pipeline). The browser only recomputes
   light things: shock flags for a moved threshold and correlations for a chosen pair of variables. */
"use strict";

const S = DATA.series;
const YEARS = DATA.meta.years;
const COLORS = DATA.meta.colors;
const N_YEARS = YEARS.length;

const STEPS = [
  { cls: "it1", title: "1 · Raw table", sub: "Iteration 1: D1 → V1, M1 → K1" },
  { cls: "fb", title: "2 · Feedback loop", sub: "K1 → data transformation → D2" },
  { cls: "it2", title: "3 · Growth and stability", sub: "Iteration 2: behaviour features" },
  { cls: "it2", title: "4 · Shocks and climate", sub: "Iteration 2: anomalies + weather" },
  { cls: "it2", title: "5 · Forecast", sub: "Iteration 2: rolling-origin models" },
];

const FEATURES = {
  g_A: { label: "Land growth, % per year", log: false },
  g_Y: { label: "Yield growth, % per year", log: false },
  g_P: { label: "Production growth, % per year", log: false },
  vol_Y: { label: "Yield volatility: SD around trend, %", log: true },
  vol_A: { label: "Area volatility: SD around trend, %", log: true },
  PC1: { label: "PC1: land expansion and instability", log: false },
  PC2: { label: "PC2: yield growth", log: false },
  mean_P: { label: "Mean production, Mt (size)", log: true },
  mean_Y: { label: "Mean yield, t/ha (level)", log: true },
};
const COVS = {
  rain: { key: "SeasonRain", label: "Growing-season rainfall, % from normal (detrended)" },
  temp: { key: "SeasonTemp", label: "Growing-season temperature anomaly, °C (detrended)" },
  oni: { key: "SeasonONI", label: "ENSO index (ONI) over the growing season" },
};
const METHOD_COLORS = {
  "Naive (last value)": "#888888",
  "Random walk with drift": "#0072B2",
  "Linear trend": "#56B4E9",
  "AICc polynomial trend": "#CC79A7",
  "Damped Holt": "#009E73",
  "ARIMA(0,1,1) + drift": "#E69F00",
  "Gradient boosting, raw levels": "#D55E00",
  "Gradient boosting, transformed": "#7A4EAB",
};
const CLUSTER_COLORS = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377"];
const SYMBOLS = { Maize: d3.symbolCircle, Potatoes: d3.symbolSquare, Rice: d3.symbolTriangle, Soya: d3.symbolDiamond, Wheat: d3.symbolCross };
const MEASURE_LABEL = { Y: "Yield, t/ha", P: "Production, million tonnes", A: "Harvested area, million ha" };

const state = {
  step: 0,
  sel: Math.max(0, S.findIndex((s) => s.name === "USA Maize")),
  measure: "Y",
  log: true,
  pcaColor: "country",
  trend: "aicc",
  zCut: DATA.meta.shockZ,
  pctCut: DATA.meta.shockPct,
  fx: "g_A",
  fy: "vol_Y",
  k: 1,
  cov: "rain",
  origin: 2018,
  methods: new Set(["Naive (last value)", "Damped Holt", "Gradient boosting, raw levels", "Gradient boosting, transformed"]),
};

/* ------------------------------------------------------------------ helpers */
const f1 = d3.format(".1f"), f2 = d3.format(".2f"), f3 = d3.format(".3f"), sg2 = d3.format("+.2f"), sg0 = d3.format("+.0f"), sg1 = d3.format("+.1f");
const pct1 = (v) => f1(100 * v) + "%";
const pFmt = (p) => (p < 0.001 ? "p < 0.001" : "p = " + f3(p));
const tip = d3.select("#tip");
function showTip(ev, html) {
  tip.style("opacity", 1).html(html);
  const w = tip.node().offsetWidth, h = tip.node().offsetHeight;
  tip.style("left", Math.min(ev.clientX + 14, window.innerWidth - w - 8) + "px").style("top", Math.min(ev.clientY + 14, window.innerHeight - h - 8) + "px");
}
function hideTip() { tip.style("opacity", 0); }
function svgOf(id, w, h) {
  const svg = d3.select(id);
  svg.selectAll("*").remove();
  svg.attr("viewBox", `0 0 ${w} ${h}`);
  return svg;
}
function xAxis(svg, scale, y, label, w, m, ticks, format) {
  const axis = d3.axisBottom(scale).ticks(ticks || 6).tickSizeOuter(0);
  if (format) axis.tickFormat(format);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${y})`).call(axis);
  if (label) svg.append("text").attr("class", "axis-label").attr("x", (m.l + w - m.r) / 2).attr("y", y + 32).attr("text-anchor", "middle").text(label);
}
function yAxis(svg, scale, x, label, h, m, ticks, format) {
  const axis = d3.axisLeft(scale).ticks(ticks || 6).tickSizeOuter(0);
  if (format) axis.tickFormat(format);
  svg.append("g").attr("class", "axis").attr("transform", `translate(${x},0)`).call(axis);
  if (label) svg.append("text").attr("class", "axis-label").attr("transform", `translate(${x - 40},${(m.t + h - m.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").text(label);
}
function isShock(s, t) { return s.z[state.trend][t] < state.zCut && s.anom[state.trend][t] < state.pctCut; }
function selectSeries(i) {
  state.sel = i;
  d3.select("#seriesSel").property("value", i);
  render();
}
function mulberry32(a) {
  return function () {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function pearson(a, b) {
  const ma = d3.mean(a), mb = d3.mean(b);
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < a.length; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
  return sab / Math.sqrt(saa * sbb);
}
function ranks(a) {
  const order = a.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]);
  const r = new Array(a.length);
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && order[j + 1][0] === order[i][0]) j++;
    for (let k = i; k <= j; k++) r[order[k][1]] = (i + j) / 2 + 1;
    i = j + 1;
  }
  return r;
}
/* Two-sided permutation p-value of a correlation; the seed is fixed so the number never flickers. */
function permutationP(a, b, n = 4000) {
  const observed = Math.abs(pearson(a, b));
  const rnd = mulberry32(12345);
  const shuffled = b.slice();
  let hits = 0;
  for (let it = 0; it < n; it++) {
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    if (Math.abs(pearson(a, shuffled)) >= observed - 1e-12) hits++;
  }
  return (hits + 1) / (n + 1);
}
const leafOrdered = S.map((s, i) => i).sort((a, b) => S[a].leaf - S[b].leaf);

/* ------------------------------------------------------- step 0: raw table */
function drawRawLines() {
  const W = 640, H = 380, m = { t: 12, r: 96, b: 40, l: 58 };
  const svg = svgOf("#rawLines", W, H), key = state.measure;
  const all = S.flatMap((s) => s[key]);
  const x = d3.scaleLinear().domain([YEARS[0], YEARS[N_YEARS - 1]]).range([m.l, W - m.r]);
  const y = (state.log ? d3.scaleLog().domain([d3.min(all) * 0.85, d3.max(all) * 1.15]) : d3.scaleLinear().domain([0, d3.max(all) * 1.05])).range([H - m.b, m.t]);
  xAxis(svg, x, H - m.b, "Year", W, m, 6, d3.format("d"));
  // On the log axis label only 1-2-5 steps; the other ticks stay as unlabelled marks.
  const logFmt = (v) => ([1, 2, 5].includes(Math.round(v / 10 ** Math.floor(Math.log10(v) + 1e-9))) ? d3.format("~g")(v) : "");
  yAxis(svg, y, m.l, MEASURE_LABEL[key] + (state.log ? " (log scale)" : ""), H, m, 6, state.log ? logFmt : null);
  const line = d3.line().x((d, i) => x(YEARS[i])).y((d) => y(d));
  const g = svg.append("g");
  g.selectAll("path.vis").data(S).join("path").attr("class", "vis").attr("d", (s) => line(s[key])).attr("fill", "none")
    .attr("stroke", (s) => COLORS[s.country]).attr("stroke-width", (s, i) => (i === state.sel ? 3.2 : 1.2)).attr("opacity", (s, i) => (i === state.sel ? 1 : 0.5));
  g.selectAll("path.hit").data(S).join("path").attr("class", "hit clickable").attr("d", (s) => line(s[key])).attr("fill", "none").attr("stroke", "transparent").attr("stroke-width", 9)
    .on("mousemove", (ev, s) => showTip(ev, `<b>${s.name}</b><br>${MEASURE_LABEL[key]}: ${f2(s[key][0])} (2000) → ${f2(s[key][N_YEARS - 1])} (2024)`))
    .on("mouseleave", hideTip).on("click", (ev, s) => selectSeries(S.indexOf(s)));
  const sel = S[state.sel];
  svg.append("text").attr("x", W - m.r + 6).attr("y", y(sel[key][N_YEARS - 1]) + 4).attr("font-size", 12).attr("font-weight", 700).attr("fill", COLORS[sel.country]).text(sel.name);
}

function drawRawPca() {
  const W = 640, H = 380, m = { t: 12, r: 16, b: 40, l: 58 };
  const svg = svgOf("#rawPca", W, H), rows = DATA.rawRows, ev = DATA.iter1.raw_rows.explained_variance;
  const x = d3.scaleLinear().domain(d3.extent(rows, (d) => d.x)).nice().range([m.l, W - m.r]);
  const y = d3.scaleLinear().domain(d3.extent(rows, (d) => d.v)).nice().range([H - m.b, m.t]);
  xAxis(svg, x, H - m.b, `PC1 (${f1(100 * ev[0])}% of variance)`, W, m);
  yAxis(svg, y, m.l, `PC2 (${f1(100 * ev[1])}% of variance)`, H, m);
  const yearColor = d3.scaleSequential(d3.interpolateViridis).domain([YEARS[0], YEARS[N_YEARS - 1]]);
  const fill = (d) => (state.pcaColor === "country" ? COLORS[S[d.s].country] : state.pcaColor === "cluster" ? CLUSTER_COLORS[d.c] : yearColor(d.y));
  svg.append("g").selectAll("circle").data(rows).join("circle").attr("class", "clickable").attr("cx", (d) => x(d.x)).attr("cy", (d) => y(d.v))
    .attr("r", (d) => (d.s === state.sel ? 4.2 : 2.6)).attr("fill", fill).attr("opacity", (d) => (d.s === state.sel ? 1 : 0.55))
    .attr("stroke", (d) => (d.s === state.sel ? "#111" : "none")).attr("stroke-width", 0.8)
    .on("mousemove", (e, d) => showTip(e, `<b>${S[d.s].name}</b>, ${d.y}<br>k-means cluster ${d.c + 1}`)).on("mouseleave", hideTip).on("click", (e, d) => selectSeries(d.s));
  const own = rows.filter((d) => d.s === state.sel).sort((a, b) => a.y - b.y);
  svg.append("path").attr("d", d3.line().x((d) => x(d.x)).y((d) => y(d.v))(own)).attr("fill", "none").attr("stroke", "#111").attr("stroke-width", 1.4).attr("pointer-events", "none");
  const last = own[own.length - 1];
  svg.append("text").attr("x", x(last.x) + 7).attr("y", y(last.v) - 7).attr("font-size", 12).attr("font-weight", 700).text(S[state.sel].name);
  if (state.pcaColor === "cluster") {
    const sizes = DATA.iter1.raw_rows.cluster_sizes;
    sizes.forEach((n, c) => {
      svg.append("circle").attr("cx", W - 150).attr("cy", m.t + 10 + c * 17).attr("r", 5).attr("fill", CLUSTER_COLORS[c]);
      svg.append("text").attr("x", W - 140).attr("y", m.t + 14 + c * 17).attr("font-size", 11.5).text(`cluster ${c + 1}: ${n} rows`);
    });
  }
}

function drawVariance() {
  const W = 640, H = 230, m = { t: 44, r: 150, b: 34, l: 92 };
  const svg = svgOf("#variance", W, H), v = DATA.iter1.variance;
  const parts = [
    { key: "country_crop", label: "country + crop", color: "#4C78A8" },
    { key: "series_level_extra", label: "rest of the series' level", color: "#9ECAE9" },
    { key: "own_trend", label: "the series' own trend", color: "#F58518" },
    { key: "residual", label: "year-to-year behaviour", color: "#E45756" },
  ];
  const rows = [["Y", "Yield"], ["P", "Production"], ["A", "Area"]];
  const x = d3.scaleLinear().domain([0, 1]).range([m.l, W - m.r]);
  const y = d3.scaleBand().domain(rows.map((r) => r[1])).range([m.t, H - m.b]).padding(0.28);
  xAxis(svg, x, H - m.b, "Share of the variance of the log measure", W, m, 5, d3.format(".0%"));
  rows.forEach(([key, label]) => {
    let acc = 0;
    parts.forEach((p) => {
      const share = v[key][p.key];
      svg.append("rect").attr("x", x(acc)).attr("y", y(label)).attr("width", Math.max(0.6, x(acc + share) - x(acc))).attr("height", y.bandwidth()).attr("fill", p.color)
        .on("mousemove", (ev) => showTip(ev, `<b>${label}</b><br>${p.label}: ${f2(100 * share)}%`)).on("mouseleave", hideTip);
      acc += share;
    });
    svg.append("text").attr("x", m.l - 8).attr("y", y(label) + y.bandwidth() / 2 + 4).attr("text-anchor", "end").attr("font-size", 12).text(label);
    svg.append("text").attr("x", W - m.r + 8).attr("y", y(label) + y.bandwidth() / 2 + 4).attr("font-size", 11.5).attr("fill", "#E45756").attr("font-weight", 700).text(`${f2(100 * v[key].residual)}% left for behaviour`);
  });
  let lx = m.l;
  parts.forEach((p) => {
    svg.append("rect").attr("x", lx).attr("y", 14).attr("width", 11).attr("height", 11).attr("fill", p.color);
    const t = svg.append("text").attr("x", lx + 15).attr("y", 24).attr("font-size", 11.5).text(p.label);
    lx += 24 + t.node().getComputedTextLength();
  });
}

function textK1() {
  const it = DATA.iter1, c = it.raw_yield_correlations, r = it.raw_rows, rs = it.raw_series;
  const minLT = d3.min(["P", "A", "Y"], (k) => it.variance[k].level_plus_trend);
  d3.select("#k1").html(`
    <ul>
      <li><b>The table is about size and trend.</b> A constant and a straight line per series explain at least ${f1(100 * minLT)}% of the variance of every measure. Only ${f2(100 * it.variance.Y.residual)}% of the yield variance is year-to-year behaviour.</li>
      <li><b>Clusters on raw values recover units, not behaviour.</b> k-means finds ${r.best_k} clean groups, but ${r.series_in_one_cluster} of 25 series never leave their group in 25 years. Grouping the series gives small producers (${f1(rs.mean_production_Mt[0])} Mt on average), potatoes (${f1(rs.mean_yield_t_ha[1])} t/ha) and large producers (${f1(rs.mean_production_Mt[2])} Mt).</li>
      <li><b>Correlations are inflated by the shared upward trend.</b> ${c["n_abs_ge_0.5"]} of ${c.pairs} pairs of yield series have |r| ≥ 0.5 (median r = ${f2(c.median_r)}).</li>
      <li>Yield is not stationary in ${it.kpss_reject_counts.Y.reject_level} of 25 series (KPSS), so models on raw levels compare trends with trends.</li>
    </ul>
    <p class="next">→ Decision: transform the data so that size and trend are removed, then look again. That is the feedback loop (step 2).</p>`);
}

/* ------------------------------------------------- step 1: transformation */
function drawTrend() {
  const W = 640, H = 340, m = { t: 14, r: 16, b: 40, l: 58 };
  const svg = svgOf("#trendChart", W, H), s = S[state.sel], tr = s.trend[state.trend];
  const x = d3.scaleLinear().domain([YEARS[0] - 0.5, YEARS[N_YEARS - 1] + 0.5]).range([m.l, W - m.r]);
  const y = d3.scaleLinear().domain([d3.min(s.Y.concat(tr)) * 0.96, d3.max(s.Y.concat(tr)) * 1.04]).range([H - m.b, m.t]);
  xAxis(svg, x, H - m.b, "Harvest year", W, m, 6, d3.format("d"));
  yAxis(svg, y, m.l, "Yield, t/ha", H, m);
  const line = d3.line().x((d, i) => x(YEARS[i])).y((d) => y(d));
  svg.append("path").attr("d", line(tr)).attr("fill", "none").attr("stroke", "#222").attr("stroke-width", 2.2);
  svg.append("path").attr("d", line(s.Y)).attr("fill", "none").attr("stroke", COLORS[s.country]).attr("stroke-width", 1.3);
  svg.append("g").selectAll("line").data(s.Y).join("line").attr("x1", (d, i) => x(YEARS[i])).attr("x2", (d, i) => x(YEARS[i])).attr("y1", (d) => y(d)).attr("y2", (d, i) => y(tr[i]))
    .attr("stroke", (d, i) => (isShock(s, i) ? "#CC3311" : "#bbb")).attr("stroke-width", (d, i) => (isShock(s, i) ? 2 : 1));
  svg.append("g").selectAll("circle").data(d3.range(N_YEARS)).join("circle").attr("cx", (i) => x(YEARS[i])).attr("cy", (i) => y(s.Y[i])).attr("r", 4)
    .attr("fill", (i) => (s.flag[i] ? "#fff" : isShock(s, i) ? "#CC3311" : COLORS[s.country])).attr("stroke", (i) => (isShock(s, i) ? "#CC3311" : COLORS[s.country])).attr("stroke-width", 1.5)
    .on("mousemove", (ev, i) => showTip(ev, `<b>${s.name}, ${YEARS[i]}</b><br>yield ${f2(s.Y[i])} t/ha, trend ${f2(tr[i])} t/ha<br>anomaly ${sg1(s.anom[state.trend][i])}%${s.flag[i] ? "<br>estimated or imputed by FAO" : ""}`))
    .on("mouseleave", hideTip);
  const note = state.trend === "aicc" ? `polynomial of degree ${s.degree}` : state.trend === "linear" ? "straight line in log yield" : "LOWESS";
  svg.append("text").attr("x", m.l + 10).attr("y", m.t + 12).attr("font-size", 12).attr("font-weight", 700).attr("fill", COLORS[s.country]).text(s.name);
  svg.append("text").attr("x", m.l + 10).attr("y", m.t + 28).attr("font-size", 11.5).attr("fill", "#444").text(`black: trend (${note})`);
}

function drawAnomBars() {
  const W = 640, H = 340, m = { t: 14, r: 16, b: 40, l: 58 };
  const svg = svgOf("#anomBars", W, H), s = S[state.sel], a = s.anom[state.trend];
  const x = d3.scaleBand().domain(YEARS).range([m.l, W - m.r]).padding(0.18);
  const lim = Math.max(12, d3.max(a, Math.abs) * 1.15);
  const y = d3.scaleLinear().domain([-lim, lim]).range([H - m.b, m.t]);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`).call(d3.axisBottom(x).tickValues(YEARS.filter((v) => v % 4 === 0)).tickSizeOuter(0));
  svg.append("text").attr("class", "axis-label").attr("x", (m.l + W - m.r) / 2).attr("y", H - m.b + 32).attr("text-anchor", "middle").text("Harvest year");
  yAxis(svg, y, m.l, "Yield anomaly, % of trend", H, m);
  svg.append("line").attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", "#555");
  svg.append("line").attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(state.pctCut)).attr("y2", y(state.pctCut)).attr("stroke", "#CC3311").attr("stroke-dasharray", "3 3");
  svg.append("text").attr("x", W - m.r - 4).attr("y", y(state.pctCut) + 13).attr("text-anchor", "end").attr("font-size", 11).attr("fill", "#CC3311").text(`size threshold ${state.pctCut}%`);
  svg.append("g").selectAll("rect").data(d3.range(N_YEARS)).join("rect").attr("x", (i) => x(YEARS[i])).attr("width", x.bandwidth()).attr("y", (i) => Math.min(y(a[i]), y(0))).attr("height", (i) => Math.abs(y(a[i]) - y(0)))
    .attr("fill", (i) => (isShock(s, i) ? "#CC3311" : a[i] < 0 ? "#c9c9c9" : "#8fc1b0"))
    .on("mousemove", (ev, i) => showTip(ev, `<b>${YEARS[i]}</b><br>anomaly ${sg1(a[i])}%<br>robust z ${sg2(s.z[state.trend][i])}${isShock(s, i) ? "<br><b>shock</b>" : ""}`))
    .on("mouseleave", hideTip);
  a.forEach((d, i) => { if (isShock(s, i)) svg.append("text").attr("x", x(YEARS[i]) + x.bandwidth() / 2).attr("y", y(d) + 13).attr("text-anchor", "middle").attr("font-size", 10.5).attr("fill", "#CC3311").text(YEARS[i]); });
  const own = d3.sum(YEARS, (v, i) => (isShock(s, i) ? 1 : 0));
  const total = d3.sum(S, (q) => d3.sum(YEARS, (v, i) => (isShock(q, i) ? 1 : 0)));
  const def = DATA.shocks.definition;
  d3.select("#shockCount").html(`<b>${own}</b> shock year${own === 1 ? "" : "s"} in ${s.name}; <b>${total}</b> of 625 in all series with these settings. Report settings (z &lt; ${DATA.meta.shockZ}, at least ${-DATA.meta.shockPct}% below trend, polynomial trend): ${def.n_polynomial} shocks; a LOWESS trend gives ${def.n_lowess}, with ${def.n_both} in common.`);
}

function drawGrowthAcc() {
  const W = 640, H = 470, m = { t: 30, r: 20, b: 36, l: 108 };
  const svg = svgOf("#growthAcc", W, H);
  const order = S.map((s, i) => i).sort((a, b) => S[b].feat.g_P - S[a].feat.g_P);
  const lo = d3.min(S, (s) => Math.min(0, s.feat.g_A) + Math.min(0, s.feat.g_Y)), hi = d3.max(S, (s) => Math.max(0, s.feat.g_A) + Math.max(0, s.feat.g_Y));
  const x = d3.scaleLinear().domain([lo - 0.3, hi + 0.3]).range([m.l, W - m.r]);
  const y = d3.scaleBand().domain(order).range([m.t, H - m.b]).padding(0.22);
  xAxis(svg, x, H - m.b, "Growth, % per year", W, m);
  order.forEach((i) => {
    const s = S[i], c = COLORS[s.country];
    if (i === state.sel) svg.append("rect").attr("x", 2).attr("y", y(i) - 2).attr("width", W - 4).attr("height", y.bandwidth() + 4).attr("fill", "#fff3bf");
    let pos = 0, neg = 0;
    [["g_A", 0.45, "land"], ["g_Y", 1, "yield"]].forEach(([k, op, name]) => {
      const v = s.feat[k];
      const x0 = v >= 0 ? pos : neg + v, x1 = v >= 0 ? pos + v : neg;
      if (v >= 0) pos += v; else neg += v;
      svg.append("rect").attr("x", x(x0)).attr("y", y(i)).attr("width", Math.max(0.5, x(x1) - x(x0))).attr("height", y.bandwidth()).attr("fill", c).attr("opacity", op).attr("pointer-events", "none");
    });
    svg.append("path").attr("d", d3.symbol(d3.symbolDiamond, 34)()).attr("transform", `translate(${x(s.feat.g_P)},${y(i) + y.bandwidth() / 2})`).attr("fill", "#111").attr("pointer-events", "none");
    svg.append("text").attr("x", m.l - 8).attr("y", y(i) + y.bandwidth() / 2 + 4).attr("text-anchor", "end").attr("font-size", 11).attr("font-weight", i === state.sel ? 700 : 400).attr("pointer-events", "none").text(s.name);
    svg.append("rect").attr("class", "clickable").attr("x", 0).attr("y", y(i) - 1).attr("width", W).attr("height", y.bandwidth() + 2).attr("fill", "transparent")
      .on("mousemove", (ev) => showTip(ev, `<b>${s.name}</b><br>land ${sg2(s.feat.g_A)}% + yield ${sg2(s.feat.g_Y)}%<br>= production ${sg2(s.feat.g_P)}% per year`)).on("mouseleave", hideTip).on("click", () => selectSeries(i));
  });
  svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", m.t).attr("y2", H - m.b).attr("stroke", "#555");
  const lg = svg.append("g").attr("transform", `translate(${m.l},10)`).attr("font-size", 11.5);
  lg.append("rect").attr("width", 16).attr("height", 10).attr("fill", "#777").attr("opacity", 0.45);
  lg.append("text").attr("x", 21).attr("y", 9).text("land (harvested area)");
  lg.append("rect").attr("x", 160).attr("width", 16).attr("height", 10).attr("fill", "#777");
  lg.append("text").attr("x", 181).attr("y", 9).text("yield");
  lg.append("path").attr("d", d3.symbol(d3.symbolDiamond, 34)()).attr("transform", "translate(238,5)").attr("fill", "#111");
  lg.append("text").attr("x", 247).attr("y", 9).text("production (their sum)");
}

function textKT() {
  const s = S[state.sel], g = DATA.forecast.transformation_gain, sync = DATA.shocks.synchrony;
  d3.select("#kT").html(`
    <p>Iteration 1 showed that size and trend hide everything else. The transformation answers that inference in four steps:</p>
    <ul>
      <li><b>Logs and growth accounting.</b> log P = log A + log Y, so growth splits exactly. For ${s.name}: land ${sg2(s.feat.g_A)}% + yield ${sg2(s.feat.g_Y)}% = production ${sg2(s.feat.g_P)}% per year.</li>
      <li><b>Trend and anomaly.</b> Each series loses its own trend; what remains is a percentage deviation. A shock is a year that is unusual for the series (robust z) and material in size.</li>
      <li><b>Change of grain.</b> 625 yearly rows become 25 rows: land growth, yield growth, yield volatility (${f1(s.feat.vol_Y)}% for ${s.name}) and area volatility.</li>
      <li><b>New data joined.</b> Growing-season temperature, rainfall and the ENSO index, aligned to each crop's calendar${s.season ? ` (${s.name}: months ${s.season.label})` : ` (no published season window for ${s.name})`}.</li>
    </ul>
    <p>After the transformation, ${sync.anomaly_pairs_abs_r_ge_05 ?? sync["anomaly_pairs_abs_r_ge_0.5"]} of ${sync.anomaly_pairs} pairs of series still have |r| ≥ 0.5 (before: ${DATA.iter1.raw_yield_correlations["n_abs_ge_0.5"]}). The same learning model forecasts ${f1(g[0].reduction_pct)}% better one year ahead on the transformed data.</p>
    <p class="next">→ Move the threshold sliders and change the trend model: the shock set changes, the story does not.</p>`);
}

/* --------------------------------------------- step 2: growth and stability */
function featureValue(s, k) { return s.feat[k]; }
function drawBehaviourScatter() {
  const W = 640, H = 430, m = { t: 14, r: 20, b: 42, l: 60 };
  const svg = svgOf("#behaviourScatter", W, H), fx = FEATURES[state.fx], fy = FEATURES[state.fy];
  const xs = S.map((s) => featureValue(s, state.fx)), ys = S.map((s) => featureValue(s, state.fy));
  const mk = (f, v, range) => (f.log ? d3.scaleLog().domain([d3.min(v) * 0.8, d3.max(v) * 1.25]) : d3.scaleLinear().domain([d3.min(v) - 0.08 * (d3.max(v) - d3.min(v)), d3.max(v) + 0.08 * (d3.max(v) - d3.min(v))])).range(range);
  const x = mk(fx, xs, [m.l, W - m.r]), y = mk(fy, ys, [H - m.b, m.t]);
  xAxis(svg, x, H - m.b, fx.label + (fx.log ? " (log scale)" : ""), W, m, 6, fx.log ? d3.format("~g") : null);
  yAxis(svg, y, m.l, fy.label + (fy.log ? " (log scale)" : ""), H, m, 6, fy.log ? d3.format("~g") : null);
  if (!fx.log && x.domain()[0] < 0 && x.domain()[1] > 0) svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", m.t).attr("y2", H - m.b).attr("stroke", "#ddd");
  if (!fy.log && y.domain()[0] < 0 && y.domain()[1] > 0) svg.append("line").attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", "#ddd");
  const fill = (s) => (state.k === 1 ? COLORS[s.country] : CLUSTER_COLORS[s.ward[state.k] - 1]);
  svg.append("g").selectAll("path").data(S).join("path").attr("class", "clickable")
    .attr("d", (s, i) => d3.symbol(SYMBOLS[s.crop], i === state.sel ? 190 : 95)())
    .attr("transform", (s, i) => `translate(${x(xs[i])},${y(ys[i])})`)
    .attr("fill", (s) => (s.flaggedShare >= 0.4 ? "#fff" : fill(s))).attr("stroke", (s, i) => (i === state.sel ? "#111" : fill(s))).attr("stroke-width", (s, i) => (i === state.sel ? 2 : 1.6))
    .on("mousemove", (ev, s) => showTip(ev, `<b>${s.name}</b><br>${fx.label}: ${f2(featureValue(s, state.fx))}<br>${fy.label}: ${f2(featureValue(s, state.fy))}${state.k > 1 ? `<br>Ward group ${s.ward[state.k]} of ${state.k}` : ""}${s.flaggedShare >= 0.4 ? "<br>40% or more of rows estimated or imputed" : ""}`))
    .on("mouseleave", hideTip).on("click", (ev, s) => selectSeries(S.indexOf(s)));
  const sel = S[state.sel];
  svg.append("text").attr("x", x(xs[state.sel]) + 10).attr("y", y(ys[state.sel]) - 9).attr("font-size", 12).attr("font-weight", 700).attr("pointer-events", "none").text(sel.name);
  // crop legend
  const lg = svg.append("g").attr("transform", `translate(${W - m.r - 78},${m.t + 6})`).attr("font-size", 11);
  DATA.meta.crops.forEach((c, i) => {
    lg.append("path").attr("d", d3.symbol(SYMBOLS[c], 50)()).attr("transform", `translate(0,${i * 15})`).attr("fill", "#666");
    lg.append("text").attr("x", 9).attr("y", i * 15 + 4).text(c);
  });
  const tx = xs.map((v) => (fx.log ? Math.log(v) : v)), ty = ys.map((v) => (fy.log ? Math.log(v) : v));
  const rho = pearson(ranks(tx), ranks(ty)), p = permutationP(ranks(tx), ranks(ty));
  const main = DATA.behaviour.growth_stability.land_growth;
  d3.select("#rhoText").html(`Spearman rank correlation of the two axes: <b>ρ = ${sg2(rho)}</b>, permutation ${pFmt(p)}, n = 25.` +
    (state.fx === "g_A" && state.fy === "vol_Y" ? ` Pipeline value: ρ = ${sg2(main.rho)}, 95% bootstrap interval [${sg2(main.ci_low)}, ${sg2(main.ci_high)}].` : "") +
    ` Hollow markers: series with 40% or more estimated rows.`);
}

function drawFeatureHeat() {
  const W = 640, H = 430, m = { t: 44, r: 150, b: 8, l: 112 };
  const svg = svgOf("#featureHeat", W, H);
  const cols = [["g_A", "Land growth"], ["g_Y", "Yield growth"], ["log_vol_Y", "Yield volatility"], ["log_vol_A", "Area volatility"]];
  const x = d3.scaleBand().domain(cols.map((c) => c[0])).range([m.l + 20, W - m.r]).padding(0.04);
  const y = d3.scaleBand().domain(leafOrdered).range([m.t, H - m.b]).padding(0.06);
  const color = d3.scaleDiverging(d3.interpolateBrBG).domain([-2.5, 0, 2.5]).clamp(true);
  cols.forEach(([k, label]) => svg.append("text").attr("x", x(k) + x.bandwidth() / 2).attr("y", m.t - 8).attr("text-anchor", "middle").attr("font-size", 11.5).attr("font-weight", 600).text(label));
  const actual = { g_A: (s) => sg2(s.feat.g_A) + "% / yr", g_Y: (s) => sg2(s.feat.g_Y) + "% / yr", log_vol_Y: (s) => "SD " + f1(s.feat.vol_Y) + "%", log_vol_A: (s) => "SD " + f1(s.feat.vol_A) + "%" };
  leafOrdered.forEach((i) => {
    const s = S[i];
    if (i === state.sel) svg.append("rect").attr("x", 1).attr("y", y(i) - 1).attr("width", W - 2).attr("height", y.bandwidth() + 2).attr("fill", "none").attr("stroke", "#111").attr("stroke-width", 1.6);
    svg.append("text").attr("class", "clickable").attr("x", m.l - 6).attr("y", y(i) + y.bandwidth() / 2 + 4).attr("text-anchor", "end").attr("font-size", 11).attr("font-weight", i === state.sel ? 700 : 400).attr("fill", COLORS[s.country]).text(s.name).on("click", () => selectSeries(i));
    svg.append("rect").attr("x", m.l).attr("y", y(i)).attr("width", 14).attr("height", y.bandwidth()).attr("fill", state.k === 1 ? "#eee" : CLUSTER_COLORS[s.ward[state.k] - 1]);
    cols.forEach(([k]) => {
      svg.append("rect").attr("class", "clickable").attr("x", x(k)).attr("y", y(i)).attr("width", x.bandwidth()).attr("height", y.bandwidth()).attr("fill", color(s.zfeat[k]))
        .on("mousemove", (ev) => showTip(ev, `<b>${s.name}</b><br>${actual[k](s)}<br>standardised ${sg2(s.zfeat[k])}`)).on("mouseleave", hideTip).on("click", () => selectSeries(i));
    });
    svg.append("text").attr("x", W - m.r + 8).attr("y", y(i) + y.bandwidth() / 2 + 4).attr("font-size", 10.5).attr("fill", "#555").text(`${actual.g_A(s)}, ${actual.log_vol_Y(s)}`);
  });
  svg.append("text").attr("x", W - m.r + 8).attr("y", m.t - 8).attr("font-size", 10.5).attr("fill", "#555").text("land growth, yield SD");
  svg.append("text").attr("x", m.l + 7).attr("y", m.t - 8).attr("text-anchor", "middle").attr("font-size", 10.5).attr("fill", "#555").text(state.k === 1 ? "" : "group");
}

function drawValidity() {
  const W = 640, H = 250, m = { t: 26, r: 14, b: 40, l: 50 };
  const svg = svgOf("#validity", W, H), vr = DATA.behaviour.validity_raw, vb = DATA.behaviour.validity_behaviour;
  const panels = [["silhouette", "Silhouette (separation)"], ["boot_ari", "Bootstrap stability (ARI)"], ["gap", "Gap statistic"]];
  const pw = (W - m.l - m.r) / 3;
  panels.forEach(([key, title], pi) => {
    const x0 = m.l + pi * pw, x = d3.scaleLinear().domain([1, 6]).range([x0 + 6, x0 + pw - 44]);
    const vals = vr.table.concat(vb.table).map((d) => d[key]).filter((v) => v !== null);
    const y = d3.scaleLinear().domain([Math.min(0, d3.min(vals)), d3.max(vals) * 1.12]).range([H - m.b, m.t]);
    svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(6).tickFormat(d3.format("d")).tickSizeOuter(0));
    svg.append("g").attr("class", "axis").attr("transform", `translate(${x0 + 6},0)`).call(d3.axisLeft(y).ticks(4).tickSizeOuter(0));
    svg.append("text").attr("x", x0 + 6).attr("y", 14).attr("font-size", 11.5).attr("font-weight", 600).text(title);
    svg.append("text").attr("class", "axis-label").attr("x", (x.range()[0] + x.range()[1]) / 2).attr("y", H - 6).attr("text-anchor", "middle").text("number of groups k");
    if (state.k >= 1) svg.append("line").attr("x1", x(state.k)).attr("x2", x(state.k)).attr("y1", m.t).attr("y2", H - m.b).attr("stroke", "#b5179e").attr("stroke-dasharray", "3 3");
    [[vr, "#888", "raw table"], [vb, "#2f855a", "behaviour"]].forEach(([v, c, name]) => {
      const pts = v.table.filter((d) => d[key] !== null);
      svg.append("path").attr("d", d3.line().x((d) => x(d.k)).y((d) => y(d[key]))(pts)).attr("fill", "none").attr("stroke", c).attr("stroke-width", 2);
      svg.append("g").selectAll("circle").data(pts).join("circle").attr("cx", (d) => x(d.k)).attr("cy", (d) => y(d[key])).attr("r", 3.6).attr("fill", c)
        .on("mousemove", (ev, d) => showTip(ev, `<b>${name}</b>, k = ${d.k}<br>${title}: ${f2(d[key])}`)).on("mouseleave", hideTip);
      const last = pts[pts.length - 1];
      svg.append("text").attr("x", x(last.k) + 6).attr("y", y(last[key]) + 4).attr("font-size", 10.5).attr("fill", c).text(name);
    });
  });
  const row = (v) => v.table.find((d) => d.k === state.k) || {};
  const at = state.k > 1 ? ` At k = ${state.k}: silhouette ${f2(row(vr).silhouette)} (raw) against ${f2(row(vb).silhouette)} (behaviour); bootstrap stability ${f2(row(vr).boot_ari)} against ${f2(row(vb).boot_ari)}.` : " Move the “Groups” slider above to colour the map by Ward clusters and compare.";
  d3.select("#validityText").html(`The gap statistic chooses <b>k = ${vr.gap_choice}</b> for the raw table and <b>k = ${vb.gap_choice}</b> for the behaviour features. Hopkins statistic (0.5 = no clustering tendency): ${f2(vr.hopkins)} raw, <b>${f2(vb.hopkins)}</b> behaviour.${at}`);
}

function textK2a() {
  const gs = DATA.behaviour.growth_stability, gt = DATA.behaviour.group_tests, vb = DATA.behaviour.validity_behaviour, pe = DATA.behaviour.pca_explained;
  d3.select("#k2a").html(`
    <ul>
      <li><b>Behaviour is a continuum, not a set of types.</b> Once size and trend are removed, no number of groups is supported (gap statistic: k = ${vb.gap_choice}; Hopkins ${f2(vb.hopkins)}). The dendrogram is used only to order rows, not to name clusters.</li>
      <li><b>Land-led growth goes with unstable yields.</b> Land growth against yield volatility: ρ = ${sg2(gs.land_growth.rho)}, 95% interval [${sg2(gs.land_growth.ci_low)}, ${sg2(gs.land_growth.ci_high)}], ${pFmt(gs.land_growth.p)}. Yield-led growth shows no such link (ρ = ${sg2(gs.yield_growth.rho)}, ${pFmt(gs.yield_growth.p)}).</li>
      <li><b>Yield growth is a country matter</b> (Kruskal–Wallis ${pFmt(gt.g_Y_by_country.p)}), not a crop matter (${pFmt(gt.g_Y_by_crop.p)}): Brazil ${f1(gt.g_Y_by_country.medians.Brazil)}% per year at the median, Japan ${f1(gt.g_Y_by_country.medians.Japan)}%.</li>
      <li>Two axes summarise ${f1(100 * (pe[0] + pe[1]))}% of the behaviour table: PC1 land expansion and instability, PC2 yield growth.</li>
    </ul>
    <p class="next">→ This sharpens Assignment 1, which saw that fast-growing series looked more variable: it is growth by adding land, not growth by raising yield. With n = 25 this is an association, not a cause.</p>`);
}

/* ------------------------------------------------ step 3: shocks and climate */
function drawAnomHeat() {
  const W = 820, H = 640, m = { t: 8, r: 70, b: 34, l: 112 }, barH = 58, oniH = 16;
  const svg = svgOf("#anomHeat", W, H);
  const x = d3.scaleBand().domain(YEARS).range([m.l, W - m.r]).padding(0.04);
  const top = m.t + barH + 8 + oniH + 10;
  const y = d3.scaleBand().domain(leafOrdered).range([top, H - m.b]).padding(0.06);
  const color = d3.scaleDiverging(d3.interpolateBrBG).domain([-30, 0, 30]).clamp(true);
  const counts = YEARS.map((v, t) => d3.sum(S, (s) => (isShock(s, t) ? 1 : 0)));
  const yb = d3.scaleLinear().domain([0, Math.max(5, d3.max(counts))]).range([m.t + barH, m.t + 10]);
  svg.append("g").selectAll("rect").data(counts).join("rect").attr("x", (d, t) => x(YEARS[t])).attr("width", x.bandwidth()).attr("y", (d) => yb(d)).attr("height", (d) => yb(0) - yb(d)).attr("fill", "#444");
  svg.append("g").selectAll("text").data(counts).join("text").attr("x", (d, t) => x(YEARS[t]) + x.bandwidth() / 2).attr("y", (d) => yb(d) - 2).attr("text-anchor", "middle").attr("font-size", 10).text((d) => (d > 0 ? d : ""));
  svg.append("text").attr("x", m.l - 6).attr("y", m.t + barH - 20).attr("text-anchor", "end").attr("font-size", 11).attr("fill", "#444").text("shocks per year");
  // ENSO strip
  const oniColor = d3.scaleDiverging((t) => d3.interpolateRdBu(1 - t)).domain([-2.4, 0, 2.4]).clamp(true);
  const oy = m.t + barH + 8, mw = x.step() / 12;
  svg.append("g").selectAll("rect").data(DATA.oni).join("rect").attr("x", (d) => x(d.y) - (x.step() - x.bandwidth()) / 2 + (d.m - 1) * mw).attr("y", oy).attr("width", mw + 0.4).attr("height", oniH).attr("fill", (d) => oniColor(d.v))
    .on("mousemove", (ev, d) => showTip(ev, `<b>ENSO index (ONI)</b> ${d.y}-${String(d.m).padStart(2, "0")}: ${sg2(d.v)}<br>${d.v >= 0.5 ? "El Niño conditions" : d.v <= -0.5 ? "La Niña conditions" : "neutral"}`)).on("mouseleave", hideTip);
  svg.append("text").attr("x", m.l - 6).attr("y", oy + 12).attr("text-anchor", "end").attr("font-size", 11).attr("fill", "#444").text("ENSO (red: El Niño)");
  // cells
  leafOrdered.forEach((i) => {
    const s = S[i], a = s.anom[state.trend];
    svg.append("text").attr("class", "clickable").attr("x", m.l - 6).attr("y", y(i) + y.bandwidth() / 2 + 4).attr("text-anchor", "end").attr("font-size", 11).attr("font-weight", i === state.sel ? 700 : 400).attr("fill", COLORS[s.country]).text(s.name + (s.flaggedShare >= 0.4 ? " †" : "")).on("click", () => selectSeries(i));
    const g = svg.append("g");
    g.selectAll("rect").data(d3.range(N_YEARS)).join("rect").attr("class", "clickable").attr("x", (t) => x(YEARS[t])).attr("y", y(i)).attr("width", x.bandwidth()).attr("height", y.bandwidth()).attr("fill", (t) => color(a[t]))
      .on("mousemove", (ev, t) => showTip(ev, `<b>${s.name}, ${YEARS[t]}</b><br>yield ${f2(s.Y[t])} t/ha, ${sg1(a[t])}% from trend<br>robust z ${sg2(s.z[state.trend][t])}${isShock(s, t) ? "<br><b>shock</b>" : ""}`))
      .on("mouseleave", hideTip).on("click", () => selectSeries(i));
    a.forEach((d, t) => { if (isShock(s, t)) svg.append("circle").attr("cx", x(YEARS[t]) + x.bandwidth() / 2).attr("cy", y(i) + y.bandwidth() / 2).attr("r", 3.4).attr("fill", "#fff").attr("stroke", "#111").attr("stroke-width", 1.2).attr("pointer-events", "none"); });
    if (i === state.sel) svg.append("rect").attr("x", m.l - 1).attr("y", y(i) - 1).attr("width", W - m.r - m.l + 2).attr("height", y.bandwidth() + 2).attr("fill", "none").attr("stroke", "#111").attr("stroke-width", 1.8).attr("pointer-events", "none");
  });
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`).call(d3.axisBottom(x).tickValues(YEARS.filter((v) => v % 2 === 0)).tickSizeOuter(0));
  // colour legend
  const lh = 200, ly = top + 20, ls = d3.scaleLinear().domain([-30, 30]).range([ly + lh, ly]);
  const steps = d3.range(-30, 30.01, 1);
  svg.append("g").selectAll("rect").data(steps).join("rect").attr("x", W - m.r + 16).attr("y", (d) => ls(d) - lh / 60).attr("width", 12).attr("height", lh / 60 + 0.6).attr("fill", (d) => color(d));
  svg.append("g").attr("class", "axis").attr("transform", `translate(${W - m.r + 28},0)`).call(d3.axisRight(ls).ticks(5).tickFormat((d) => sg0(d) + "%").tickSizeOuter(0));
  svg.append("text").attr("x", W - m.r + 12).attr("y", ly - 10).attr("font-size", 10.5).attr("fill", "#444").text("vs trend");
  const sync = DATA.shocks.synchrony;
  d3.select("#heatHint").html(`Circles: shocks with the current settings. † 40% or more of rows estimated. Pipeline tests of synchrony: the worst year (${sync.max_years.join(", ")}, ${sync.max_count} series) is within chance (${pFmt(sync.p_max)}), but shocks are more bunched in years than chance (${pFmt(sync.p_variance)}) and one common factor carries ${f1(100 * sync.pc1_share)}% of anomaly variance (${pFmt(sync.p_pc1)}).`);
}

function drawClimScatter() {
  const W = 560, H = 300, m = { t: 14, r: 16, b: 42, l: 58 };
  const svg = svgOf("#climScatter", W, H), s = S[state.sel], cov = COVS[state.cov];
  if (!s.clim) {
    svg.append("text").attr("x", W / 2).attr("y", H / 2 - 8).attr("text-anchor", "middle").attr("font-size", 13).attr("fill", "#555").text(`No growing-season window is available for ${s.name}.`);
    svg.append("text").attr("x", W / 2).attr("y", H / 2 + 12).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", "#777").text("The series is left out of the climate analysis rather than given a guessed season.");
    d3.select("#climText").html("");
    return;
  }
  const xs = s.clim[state.cov], ys = s.anom[state.trend];
  const pad = (v) => { const e = d3.extent(v), d = (e[1] - e[0]) * 0.08; return [e[0] - d, e[1] + d]; };
  const x = d3.scaleLinear().domain(pad(xs)).range([m.l, W - m.r]), y = d3.scaleLinear().domain(pad(ys)).range([H - m.b, m.t]);
  xAxis(svg, x, H - m.b, cov.label, W, m);
  yAxis(svg, y, m.l, "Yield anomaly, % of trend", H, m);
  svg.append("line").attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", "#ddd");
  if (x.domain()[0] < 0 && x.domain()[1] > 0) svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", m.t).attr("y2", H - m.b).attr("stroke", "#ddd");
  const r = pearson(xs, ys), mx = d3.mean(xs), my = d3.mean(ys);
  const slope = d3.sum(xs, (v, i) => (v - mx) * (ys[i] - my)) / d3.sum(xs, (v) => (v - mx) ** 2);
  const e = d3.extent(xs);
  svg.append("line").attr("x1", x(e[0])).attr("x2", x(e[1])).attr("y1", y(my + slope * (e[0] - mx))).attr("y2", y(my + slope * (e[1] - mx))).attr("stroke", "#444").attr("stroke-width", 1.3);
  svg.append("g").selectAll("circle").data(YEARS).join("circle").attr("cx", (d, t) => x(xs[t])).attr("cy", (d, t) => y(ys[t])).attr("r", 5)
    .attr("fill", (d, t) => (isShock(s, t) ? "#CC3311" : COLORS[s.country])).attr("stroke", "#fff").attr("stroke-width", 0.8)
    .on("mousemove", (ev, d) => { const t = YEARS.indexOf(d); showTip(ev, `<b>${s.name}, ${d}</b><br>${cov.label.split(",")[0]}: ${sg2(xs[t])}<br>yield anomaly ${sg1(ys[t])}%`); }).on("mouseleave", hideTip);
  YEARS.forEach((d, t) => { if (isShock(s, t)) svg.append("text").attr("x", x(xs[t]) + 7).attr("y", y(ys[t]) - 6).attr("font-size", 10.5).attr("fill", "#CC3311").text(d); });
  const link = DATA.links.find((l) => l.series === s.name && l.cov === cov.key);
  const status = !link ? "" : !link.conf ? " The season of this series is approximate, so it is exploratory only and not part of the tested family." : link.sig ? ` Pipeline: r = ${sg2(link.r)}, <b>significant</b> after false-discovery control (q = ${f3(link.q)}).` : ` Pipeline: r = ${sg2(link.r)}, not significant after false-discovery control (q = ${f3(link.q)}).`;
  d3.select("#climText").html(`<b>${s.name}</b>, season months ${s.season.label}: <b>r = ${sg2(r)}</b>, permutation ${pFmt(permutationP(xs, ys, 3000))}, n = 25.${status}`);
}

function drawLinks() {
  const W = 560, H = 380, m = { t: 8, r: 16, b: 38, l: 112 };
  const svg = svgOf("#linksChart", W, H), cov = COVS[state.cov];
  const rows = DATA.links.filter((l) => l.cov === cov.key && l.conf);
  const x = d3.scaleLinear().domain([-1, 1]).range([m.l, W - m.r]);
  const y = d3.scaleBand().domain(rows.map((d) => d.series)).range([m.t, H - m.b]).padding(0.2);
  xAxis(svg, x, H - m.b, "Pearson r with the yield anomaly (bar: 95% interval)", W, m, 9);
  svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", m.t).attr("y2", H - m.b).attr("stroke", "#888");
  rows.forEach((d) => {
    const i = S.findIndex((s) => s.name === d.series), c = COLORS[S[i].country], cy = y(d.series) + y.bandwidth() / 2;
    if (i === state.sel) svg.append("rect").attr("x", 1).attr("y", y(d.series) - 2).attr("width", W - 2).attr("height", y.bandwidth() + 4).attr("fill", "#fff3bf");
    svg.append("line").attr("x1", x(d.lo)).attr("x2", x(d.hi)).attr("y1", cy).attr("y2", cy).attr("stroke", c).attr("stroke-width", 1.8).attr("opacity", d.sig ? 1 : 0.45);
    svg.append("circle").attr("cx", x(d.r)).attr("cy", cy).attr("r", 5).attr("fill", d.sig ? c : "#fff").attr("stroke", c).attr("stroke-width", 1.6);
    svg.append("text").attr("x", m.l - 8).attr("y", cy + 4).attr("text-anchor", "end").attr("font-size", 11).attr("font-weight", i === state.sel ? 700 : 400).text(d.series);
    svg.append("rect").attr("class", "clickable").attr("x", 0).attr("y", y(d.series)).attr("width", W).attr("height", y.bandwidth()).attr("fill", "transparent")
      .on("mousemove", (ev) => showTip(ev, `<b>${d.series}</b><br>r = ${sg2(d.r)} [${sg2(d.lo)}, ${sg2(d.hi)}]<br>p = ${f3(d.p)}, after correction q = ${f3(d.q)}`)).on("mouseleave", hideTip).on("click", () => selectSeries(i));
  });
}

function textK2b() {
  const L = DATA.shocks.links, c = DATA.shocks.classifier, names = Object.keys(c.models), sr = DATA.shocks.series_regressions;
  const full = c.models[names.find((n) => n.includes("weather + country"))], ident = c.models[names.find((n) => n.includes("country + crop only"))]; const wx = c.models[names.find((n) => n.includes("weather only"))];
  const stable = new Set(L.significant.map((d) => d.Series + "|" + d.Covariate));
  L.shift_sensitivity.forEach((d) => { if (d.p >= 0.05) stable.delete(d.Series + "|" + d.Covariate); });
  const label = { SeasonONI: "ENSO", SeasonRain: "rainfall", SeasonTemp: "temperature" };
  const list = L.significant.map((d) => `${d.Series} × ${label[d.Covariate]} (${sg2(d.r)})`).join("; ");
  d3.select("#k2b").html(`
    <ul>
      <li><b>${L.n_significant} of ${L.n_tests} pre-declared climate links survive false-discovery control</b> (${L["n_p_below_0.05"]} have p &lt; 0.05 where chance alone gives about ${f1(L["expected_p_below_0.05_by_chance"])}): ${list}.</li>
      <li><b>${stable.size} of the ${L.n_significant} stay significant when the season window is moved by a month either way.</b> ENSO acts through India and Brazil; rainfall matters for USA maize and wheat (positively) and for Japanese wheat (negatively, a wet harvest).</li>
      <li><b>Weather ranks shock years better than chance, but cannot warn.</b> Classifiers with whole years left out: weather alone (logistic) reaches AUC ${f2(wx.auc)} (shuffled shock years: 95th percentile ${f2(c.null_auc_q95)}, ${pFmt(c.p_auc)}); boosting with weather + country + crop ${f2(full.auc)}, against ${f2(ident.auc)} for country and crop alone, so the ranking skill comes from the weather. Precision stays near ${f2(full.pr_auc)} because only ${f1(100 * c.prevalence)}% of years are shocks.</li>
      <li>Per-series weather regressions beat the series' own mean in ${sr.n_positive_cv_r2} of ${sr.n_series} series. Climate explains part of some series, not all of any.</li>
    </ul>
    <p class="next">→ Only possible after the feedback loop: in the raw table every yield series correlates with every trending variable.</p>`);
}

/* --------------------------------------------------------- step 4: forecast */
function drawForecast() {
  const W = 820, H = 430, m = { t: 14, r: 150, b: 40, l: 58 };
  const svg = svgOf("#forecastChart", W, H), s = S[state.sel], o = state.origin, last = YEARS[N_YEARS - 1];
  const oi = YEARS.indexOf(o), isFinal = o === last;
  const x = d3.scaleLinear().domain([YEARS[0], last + 3]).range([m.l, W - m.r]);
  let vals = s.Y.slice();
  const shown = [];
  if (isFinal) {
    s.final.forEach((d) => vals.push(d.lo95, d.hi95));
  } else {
    DATA.meta.methods.forEach((name) => { if (state.methods.has(name) && s.origins[o] && s.origins[o][name]) { shown.push([name, s.origins[o][name]]); vals = vals.concat(s.origins[o][name]); } });
  }
  const y = d3.scaleLinear().domain([d3.min(vals) * 0.96, d3.max(vals) * 1.04]).range([H - m.b, m.t]);
  xAxis(svg, x, H - m.b, "Harvest year", W, m, 8, d3.format("d"));
  yAxis(svg, y, m.l, "Yield, t/ha", H, m);
  svg.append("rect").attr("x", x(o) + 1).attr("y", m.t).attr("width", x(last + 3) - x(o) - 1).attr("height", H - m.b - m.t).attr("fill", "#f3f4f6");
  svg.append("line").attr("x1", x(o)).attr("x2", x(o)).attr("y1", m.t).attr("y2", H - m.b).attr("stroke", "#888").attr("stroke-dasharray", "4 3");
  svg.append("text").attr("x", x(o) + 5).attr("y", m.t + 12).attr("font-size", 11).attr("fill", "#555").text(isFinal ? "not yet observed" : "hidden from the models");
  const line = d3.line().x((d) => x(d[0])).y((d) => y(d[1]));
  const seen = YEARS.slice(0, oi + 1).map((v, i) => [v, s.Y[i]]), unseen = YEARS.slice(oi).map((v, i) => [v, s.Y[oi + i]]);
  svg.append("path").attr("d", line(seen)).attr("fill", "none").attr("stroke", COLORS[s.country]).attr("stroke-width", 2.2);
  svg.append("path").attr("d", line(unseen)).attr("fill", "none").attr("stroke", COLORS[s.country]).attr("stroke-width", 1.2).attr("opacity", 0.45);
  svg.append("g").selectAll("circle").data(unseen.slice(1)).join("circle").attr("cx", (d) => x(d[0])).attr("cy", (d) => y(d[1])).attr("r", 3.6).attr("fill", "#fff").attr("stroke", COLORS[s.country]).attr("stroke-width", 1.4)
    .on("mousemove", (ev, d) => showTip(ev, `<b>${d[0]}</b> actual: ${f2(d[1])} t/ha`)).on("mouseleave", hideTip);
  if (isFinal) {
    const pts = [{ year: last, y: s.Y[N_YEARS - 1], lo80: s.Y[N_YEARS - 1], hi80: s.Y[N_YEARS - 1], lo95: s.Y[N_YEARS - 1], hi95: s.Y[N_YEARS - 1] }].concat(s.final);
    const area = (lo, hi) => d3.area().x((d) => x(d.year)).y0((d) => y(d[lo])).y1((d) => y(d[hi]))(pts);
    svg.append("path").attr("d", area("lo95", "hi95")).attr("fill", COLORS[s.country]).attr("opacity", 0.16);
    svg.append("path").attr("d", area("lo80", "hi80")).attr("fill", COLORS[s.country]).attr("opacity", 0.3);
    svg.append("path").attr("d", d3.line().x((d) => x(d.year)).y((d) => y(d.y))(pts)).attr("fill", "none").attr("stroke", "#111").attr("stroke-width", 2).attr("stroke-dasharray", "5 3");
    s.final.forEach((d) => {
      svg.append("circle").attr("cx", x(d.year)).attr("cy", y(d.y)).attr("r", 4).attr("fill", "#111")
        .on("mousemove", (ev) => showTip(ev, `<b>${d.year}</b> forecast ${f2(d.y)} t/ha<br>80% interval ${f2(d.lo80)} to ${f2(d.hi80)}<br>95% interval ${f2(d.lo95)} to ${f2(d.hi95)}`)).on("mouseleave", hideTip);
    });
    const e = s.final[s.final.length - 1];
    svg.append("text").attr("x", x(e.year) + 8).attr("y", y(e.y) + 4).attr("font-size", 11.5).attr("font-weight", 700).text(`${f2(e.y)} t/ha`);
    svg.append("text").attr("x", x(e.year) + 8).attr("y", y(e.y) + 19).attr("font-size", 10.5).attr("fill", "#555").text(`80%: ${f2(e.lo80)}–${f2(e.hi80)}`);
    const cov = DATA.forecast.interval_coverage;
    d3.select("#forecastHint").html(`Forecast for ${last + 1}–${last + 3} from <b>${DATA.meta.bestMethod}</b>, the method with the lowest error in the evaluation. Bands: 80% and 95% intervals built from past forecast errors; when checked on series left out of the calibration they covered ${f1(100 * cov.coverage_80)}% and ${f1(100 * cov.coverage_95)}% of outcomes.`);
  } else {
    const ends = shown.map(([name, f]) => ({ name, y: y(f[Math.min(2, last - o - 1)]) })).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y < ends[i - 1].y + 13) ends[i].y = ends[i - 1].y + 13;
    shown.forEach(([name, f]) => {
      const pts = [[o, s.Y[oi]]].concat(f.map((v, h) => [o + h + 1, v])).filter((d) => d[0] <= last);
      svg.append("path").attr("d", line(pts)).attr("fill", "none").attr("stroke", METHOD_COLORS[name]).attr("stroke-width", 2).attr("stroke-dasharray", name.startsWith("Gradient") ? "5 3" : null);
      svg.append("g").selectAll("circle").data(pts.slice(1)).join("circle").attr("cx", (d) => x(d[0])).attr("cy", (d) => y(d[1])).attr("r", 3.4).attr("fill", METHOD_COLORS[name])
        .on("mousemove", (ev, d) => { const actual = s.Y[YEARS.indexOf(d[0])]; showTip(ev, `<b>${name}</b><br>${d[0]}: forecast ${f2(d[1])} t/ha<br>actual ${f2(actual)} t/ha (error ${sg1(100 * (d[1] / actual - 1))}%)`); }).on("mouseleave", hideTip);
      const end = ends.find((d) => d.name === name);
      svg.append("text").attr("x", x(pts[pts.length - 1][0]) + 8).attr("y", end.y + 4).attr("font-size", 10.5).attr("fill", METHOD_COLORS[name]).text(name);
    });
    const errs = shown.map(([name, f]) => `${name}: ${sg1(100 * (f[0] / s.Y[oi + 1] - 1))}%`).join(" · ");
    d3.select("#forecastHint").html(`Models see ${YEARS[0]}–${o} only. Hollow circles are what happened next. Error one year ahead (${o + 1}): ${errs || "tick a method above"}. Drag the slider to 2024 for the real forecast.`);
  }
}

function drawAccuracy() {
  const W = 560, H = 290, m = { t: 12, r: 176, b: 40, l: 52 };
  const svg = svgOf("#accuracyChart", W, H), acc = DATA.forecast.scaled_error_by_horizon, methods = DATA.meta.methods;
  const x = d3.scalePoint().domain([1, 2, 3]).range([m.l + 18, W - m.r - 10]);
  const all = methods.flatMap((k) => Object.values(acc[k]));
  const y = d3.scaleLinear().domain([d3.min(all) * 0.94, d3.max(all) * 1.03]).range([H - m.b, m.t]);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`).call(d3.axisBottom(x).tickSizeOuter(0));
  svg.append("text").attr("class", "axis-label").attr("x", (m.l + W - m.r) / 2).attr("y", H - m.b + 32).attr("text-anchor", "middle").text("Years ahead");
  yAxis(svg, y, m.l, "Scaled error", H, m, 5);
  const ends = methods.map((k) => ({ k, y: y(acc[k][3]) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y < ends[i - 1].y + 13) ends[i].y = ends[i - 1].y + 13;
  methods.forEach((k) => {
    const on = state.methods.has(k), pts = [1, 2, 3].map((h) => [x(h), y(acc[k][h])]);
    svg.append("path").attr("d", d3.line()(pts)).attr("fill", "none").attr("stroke", METHOD_COLORS[k]).attr("stroke-width", k === DATA.meta.bestMethod ? 3 : 1.8).attr("opacity", on ? 1 : 0.28).attr("stroke-dasharray", k.startsWith("Gradient") ? "5 3" : null);
    svg.append("g").selectAll("circle").data([1, 2, 3]).join("circle").attr("cx", (h) => x(h)).attr("cy", (h) => y(acc[k][h])).attr("r", 3.6).attr("fill", METHOD_COLORS[k]).attr("opacity", on ? 1 : 0.28)
      .on("mousemove", (ev, h) => showTip(ev, `<b>${k}</b><br>${h} year${h > 1 ? "s" : ""} ahead: ${f3(acc[k][h])}`)).on("mouseleave", hideTip);
    const e = ends.find((d) => d.k === k);
    svg.append("text").attr("x", W - m.r + 2).attr("y", e.y + 4).attr("font-size", 10.5).attr("fill", METHOD_COLORS[k]).attr("font-weight", k === DATA.meta.bestMethod ? 700 : 400).attr("opacity", on ? 1 : 0.5).text(k);
  });
}

function textK2c() {
  const F = DATA.forecast, best = F.best_method, g = F.transformation_gain, acc = F.scaled_error_by_horizon, naive = "Naive (last value)";
  const t = (h) => F.paired_tests_vs_best.find((d) => d.rival === naive && d.horizon === h);
  const after = (name, flag) => F.after_shock.find((d) => d.Method === name && d.OriginShock === flag);
  d3.select("#k2c").html(`
    <ul>
      <li><b>${best} is the most accurate method</b> (${f2(acc[best][1])}, ${f2(acc[best][2])}, ${f2(acc[best][3])} at 1, 2, 3 years; naive ${f2(acc[naive][1])}, ${f2(acc[naive][2])}, ${f2(acc[naive][3])}). The gain over “next year = this year” is clear only at 3 years (${t(3).series_where_best_wins} of 25 series, ${pFmt(t(3).p_wilcoxon)}); at 1 year it is not (${pFmt(t(1).p_wilcoxon)}).</li>
      <li><b>The feedback transformation is what makes a learning model work.</b> The same gradient-boosting learner has ${f1(g[0].reduction_pct)}% to ${f1(g[2].reduction_pct)}% less error on growth and deviation from trend than on raw levels (better in ${g[0].series_where_transformed_wins}, ${g[1].series_where_transformed_wins} and ${g[2].series_where_transformed_wins} of 25 series).</li>
      <li><b>After a shock, forecast the trend, not the last value.</b> One year after a shock the naive error is ${f2(after(naive, true).scaled)} against ${f2(after(naive, false).scaled)} otherwise; a linear trend holds at ${f2(after("Linear trend", true).scaled)} (only ${after(naive, true).n} such cases).</li>
      <li>Caveat: the ranking of the middle methods changes between early and late origins (rank correlation ${f2(F.split_half.rank_correlation)}); only “raw-level boosting is worst” and “${best} is near the top” hold in both halves.</li>
    </ul>`);
}

/* ------------------------------------------------------------------ wiring */
function shockControlsHtml() {
  return `<label>Unusual for the series: robust z below <input type="range" class="zRange" min="-3" max="-0.5" step="0.1" value="${state.zCut}"> <span class="val zVal">${f1(state.zCut)}</span></label>
          <label>and at least <input type="range" class="pctRange" min="-20" max="0" step="1" value="${state.pctCut}"> <span class="val pctVal">${-state.pctCut}%</span> below trend</label>`;
}
const RENDERERS = [
  [drawRawLines, drawRawPca, drawVariance, textK1],
  [drawTrend, drawAnomBars, drawGrowthAcc, textKT],
  [drawBehaviourScatter, drawFeatureHeat, drawValidity, textK2a],
  [drawAnomHeat, drawClimScatter, drawLinks, textK2b],
  [drawForecast, drawAccuracy, textK2c],
];
function render() {
  d3.selectAll(".step").classed("active", (d, i) => i === state.step);
  d3.selectAll("#steps button").classed("active", (d, i) => i === state.step);
  RENDERERS[state.step].forEach((fn) => fn());
}
function init() {
  const nav = d3.select("#steps");
  STEPS.forEach((st, i) => {
    if (i > 0) nav.append("span").attr("class", "arrow" + (i === 1 || i === 2 ? " fb" : "")).text("→");
    nav.append("button").datum(i).attr("class", st.cls).html(`<b>${st.title}</b><small>${st.sub}</small>`).on("click", () => { state.step = i; render(); window.scrollTo(0, 0); });
  });
  const sel = d3.select("#seriesSel");
  DATA.meta.countries.forEach((c) => {
    const group = sel.append("optgroup").attr("label", c);
    S.forEach((s, i) => { if (s.country === c) group.append("option").attr("value", i).text(s.name); });
  });
  sel.property("value", state.sel).on("change", function () { selectSeries(+this.value); });
  d3.select("#legend").selectAll("span").data(DATA.meta.countries).join("span").html((c) => `<i style="background:${COLORS[c]}"></i>${c}`);
  d3.select("#generated").text(`Data file written ${DATA.meta.generated}.`);

  d3.select("#measureSel").on("change", function () { state.measure = this.value; render(); });
  d3.select("#logChk").on("change", function () { state.log = this.checked; render(); });
  d3.select("#pcaColorSel").on("change", function () { state.pcaColor = this.value; render(); });
  d3.selectAll(".trendSel").on("change", function () { state.trend = this.value; d3.selectAll(".trendSel").property("value", state.trend); render(); });
  d3.selectAll(".shockControls").html(shockControlsHtml());
  d3.selectAll(".zRange").on("input", function () { state.zCut = +this.value; d3.selectAll(".zRange").property("value", state.zCut); d3.selectAll(".zVal").text(f1(state.zCut)); render(); });
  d3.selectAll(".pctRange").on("input", function () { state.pctCut = +this.value; d3.selectAll(".pctRange").property("value", state.pctCut); d3.selectAll(".pctVal").text(-state.pctCut + "%"); render(); });
  ["fxSel", "fySel"].forEach((id) => {
    const s = d3.select("#" + id);
    Object.entries(FEATURES).forEach(([k, f]) => s.append("option").attr("value", k).text(f.label));
  });
  d3.select("#fxSel").property("value", state.fx).on("change", function () { state.fx = this.value; render(); });
  d3.select("#fySel").property("value", state.fy).on("change", function () { state.fy = this.value; render(); });
  d3.select("#kRange").on("input", function () { state.k = +this.value; d3.select("#kVal").text(state.k === 1 ? "none" : state.k); render(); });
  d3.select("#covSel").on("change", function () { state.cov = this.value; render(); });
  d3.select("#originRange").on("input", function () { state.origin = +this.value; d3.select("#originVal").text(state.origin === 2024 ? "2024 (real forecast)" : state.origin); render(); });
  const checks = d3.select("#methodChecks");
  DATA.meta.methods.forEach((name) => {
    const lab = checks.append("label").attr("class", "method");
    lab.append("input").attr("type", "checkbox").property("checked", state.methods.has(name)).on("change", function () { if (this.checked) state.methods.add(name); else state.methods.delete(name); render(); });
    lab.append("i").style("background", METHOD_COLORS[name]);
    lab.append("span").text(name);
  });
  document.addEventListener("keydown", (ev) => {
    if (["INPUT", "SELECT"].includes(document.activeElement.tagName)) return;
    if (ev.key === "ArrowRight" && state.step < STEPS.length - 1) { state.step++; render(); }
    if (ev.key === "ArrowLeft" && state.step > 0) { state.step--; render(); }
  });
  // Optional deep link, e.g. index.html#step=3 opens "Shocks and climate" (used for screenshots and the demo).
  const m = /step=(\d)/.exec(window.location.hash);
  if (m && +m[1] < STEPS.length) state.step = +m[1];
  render();
}
init();
