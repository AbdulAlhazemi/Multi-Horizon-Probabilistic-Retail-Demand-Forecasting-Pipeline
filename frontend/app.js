let chartInstance = null;

const storeSelect = document.getElementById("storeSelect");
const familySelect = document.getElementById("familySelect");
const promoAuto = document.getElementById("promoAuto");
const promoSlider = document.getElementById("promoSlider");
const promoLabel = document.getElementById("promoLabel");
const cqrToggle = document.getElementById("cqrToggle");
const cqrText = document.getElementById("cqrText");
const predictBtn = document.getElementById("predictBtn");

const fmt = (n) => Number(n).toLocaleString(undefined, { maximumFractionDigits: 1 });

promoAuto.addEventListener("change", () => {
  promoSlider.disabled = promoAuto.checked;
  promoLabel.textContent = promoAuto.checked ? "Auto (Recent)" : `${promoSlider.value} items`;
});

promoSlider.addEventListener("input", () => {
  promoLabel.textContent = `${promoSlider.value} items`;
});

cqrToggle.addEventListener("change", () => {
  cqrText.textContent = cqrToggle.checked ? "CQR 80% Calibrated" : "Raw LightGBM (Uncalibrated)";
  runForecast();
});

predictBtn.addEventListener("click", runForecast);
storeSelect.addEventListener("change", runForecast);
familySelect.addEventListener("change", runForecast);

async function init() {
  try {
    const [healthRes, metaRes, metricsRes] = await Promise.all([
      fetch("/health"),
      fetch("/api/v1/metadata"),
      fetch("/api/v1/metrics"),
    ]);

    const health = await healthRes.json();
    const meta = await metaRes.json();
    const metrics = await metricsRes.json();

    const healthBadge = document.getElementById("healthBadge");
    healthBadge.textContent = `API Healthy · ${health.n_series.toLocaleString()} Series`;
    healthBadge.className = "badge badge-ok";

    // Populate Store dropdown
    storeSelect.innerHTML = meta.stores
      .map(
        (s) =>
          `<option value="${s.store_nbr}">Store #${s.store_nbr} — ${s.city} (Type ${s.type}, Cluster ${s.cluster})</option>`
      )
      .join("");

    // Populate Family dropdown
    familySelect.innerHTML = meta.families
      .map((f) => `<option value="${f}">${f}</option>`)
      .join("");

    // Default to a rich high-volume series (Store 44 - Quito flagship, GROCERY I)
    if (meta.stores.some((s) => s.store_nbr === 44)) storeSelect.value = "44";
    if (meta.families.includes("GROCERY I")) familySelect.value = "GROCERY I";

    renderBacktest(metrics);
    await runForecast();
  } catch (err) {
    const healthBadge = document.getElementById("healthBadge");
    healthBadge.textContent = "API Offline";
    healthBadge.className = "badge badge-warn";
    console.error("Initialization error:", err);
  }
}

async function runForecast() {
  predictBtn.disabled = true;
  predictBtn.textContent = "Forecasting...";

  const payload = {
    store_nbr: Number(storeSelect.value),
    family: familySelect.value,
    onpromotion_override: promoAuto.checked ? null : Number(promoSlider.value),
    use_cqr: cqrToggle.checked,
  };

  try {
    const res = await fetch("/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();

    renderKPIs(data);
    renderChart(data);
    renderTable(data);
    document.getElementById("rawJson").textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    alert(`Forecast failed: ${err.message}`);
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Run 14-Day Forecast";
  }
}

function renderKPIs(data) {
  document.getElementById("kpiP50").textContent = `${fmt(data.total_p50)} units`;
  document.getElementById("kpiMeta").textContent = `Store #${data.store_nbr} (${data.city}) · ${data.family}`;
  document.getElementById("kpiP10").textContent = `${fmt(data.total_p10)} units`;
  document.getElementById("kpiP90").textContent = `${fmt(data.total_p90)} units`;
  document.getElementById("kpiWidth").textContent = `${fmt(data.mean_interval_width)} / day`;
  document.getElementById("kpiMargins").textContent = data.use_cqr
    ? `CQR Q: B1=${data.cqr_margins["1"]}, B2=${data.cqr_margins["2"]}`
    : "CQR disabled (raw quantiles)";
  document.getElementById("kpiLatency").textContent = `${data.latency_ms.toFixed(2)} ms`;
  document.getElementById("cutoffTag").textContent = `Cutoff: ${data.cutoff_date}`;
}

function renderChart(data) {
  document.getElementById("chartTitle").textContent = `Store #${data.store_nbr} (${data.city}) — ${data.family}`;
  document.getElementById("chartSubtitle").textContent = data.use_cqr
    ? "28-day historical sales + CQR-calibrated 80% prediction interval [P10, P90]"
    : "28-day historical sales + raw uncalibrated LightGBM quantiles [P10, P90]";

  const histLabels = data.history.map((h) => h.date);
  const fcstLabels = data.forecast.map((f) => f.date);
  const allLabels = [...histLabels, ...fcstLabels];

  const nHist = data.history.length;
  const lastHistVal = data.history[nHist - 1].sales;

  const actualSeries = [...data.history.map((h) => h.sales), ...Array(fcstLabels.length).fill(null)];
  const pad = Array(nHist - 1).fill(null);

  const p10Series = [...pad, lastHistVal, ...data.forecast.map((f) => f.p10)];
  const p50Series = [...pad, lastHistVal, ...data.forecast.map((f) => f.p50)];
  const p90Series = [...pad, lastHistVal, ...data.forecast.map((f) => f.p90)];

  const ctx = document.getElementById("forecastChart").getContext("2d");
  if (chartInstance) chartInstance.destroy();

  chartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels: allLabels,
      datasets: [
        {
          label: "P90 (Upper 80%)",
          data: p90Series,
          borderColor: "rgba(129, 140, 248, 0.35)",
          backgroundColor: "rgba(129, 140, 248, 0.18)",
          borderWidth: 1,
          borderDash: [4, 4],
          pointRadius: 0,
          fill: "+1",
          tension: 0.25,
        },
        {
          label: "P10 (Lower 80%)",
          data: p10Series,
          borderColor: "rgba(129, 140, 248, 0.35)",
          borderWidth: 1,
          borderDash: [4, 4],
          pointRadius: 0,
          fill: false,
          tension: 0.25,
        },
        {
          label: "Median Forecast (P50)",
          data: p50Series,
          borderColor: "#818cf8",
          backgroundColor: "#818cf8",
          borderWidth: 2.5,
          pointRadius: 3,
          pointHoverRadius: 6,
          fill: false,
          tension: 0.25,
        },
        {
          label: "Actual Sales",
          data: actualSeries,
          borderColor: "#38bdf8",
          backgroundColor: "#38bdf8",
          borderWidth: 2.2,
          pointRadius: 2,
          pointHoverRadius: 5,
          fill: false,
          tension: 0.2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: "#0f172a",
          borderColor: "#334155",
          borderWidth: 1,
          padding: 10,
          callbacks: {
            label: (ctx) => `${ctx.dataset.label}: ${fmt(ctx.parsed.y)} units`,
          },
        },
      },
      scales: {
        x: {
          ticks: { color: "#9ca3af", maxTicksLimit: 12 },
          grid: { color: "rgba(148, 163, 184, 0.08)" },
        },
        y: {
          beginAtZero: true,
          ticks: { color: "#9ca3af" },
          grid: { color: "rgba(148, 163, 184, 0.1)" },
        },
      },
    },
  });
}

function renderTable(data) {
  const tbody = document.getElementById("forecastTableBody");
  tbody.innerHTML = data.forecast
    .map((f) => {
      const flags = [
        f.is_payday ? `<span class="tag tag-pay">Payday</span>` : "",
        f.is_weekend ? `<span class="tag tag-wknd">Wknd</span>` : "",
      ].join("");
      const bTag = f.bucket === 1 ? `<span class="tag tag-b1">B1</span>` : `<span class="tag tag-b2">B2</span>`;
      return `
        <tr>
          <td>${f.date}</td>
          <td>+${f.horizon}d</td>
          <td>${bTag}</td>
          <td class="num">${fmt(f.p10)}</td>
          <td class="num"><strong>${fmt(f.p50)}</strong></td>
          <td class="num">${fmt(f.p90)}</td>
          <td class="num">${fmt(f.interval_width)}</td>
          <td>${flags || "—"}</td>
        </tr>
      `;
    })
    .join("");
}

function renderBacktest(metrics) {
  const badge = document.getElementById("backtestBadge");
  const box = document.getElementById("backtestContainer");

  if (!metrics.available) {
    badge.textContent = "Pending Backtest";
    badge.className = "badge badge-warn";
    box.innerHTML = `<p class="muted">Run <code>PYTHONPATH=. .venv/bin/python scripts/run_backtest.py</code> to populate the 5-fold backtest comparison table.</p>`;
    return;
  }

  badge.textContent = `${metrics.n_folds}-Fold Verified`;
  badge.className = "badge badge-ok";

  const rows = Object.entries(metrics.models)
    .map(([name, m]) => {
      const cov = m.coverage_80_pct !== null ? `${m.coverage_80_pct.toFixed(1)}%` : "—";
      const p10 = m.pinball_p10 !== null ? m.pinball_p10.toFixed(2) : "—";
      const p90 = m.pinball_p90 !== null ? m.pinball_p90.toFixed(2) : "—";
      return `
        <tr>
          <td>${name}</td>
          <td class="num"><strong>${m.wape_pct.toFixed(2)}%</strong></td>
          <td class="num">${m.mase.toFixed(3)}</td>
          <td class="num">${m.pinball_p50.toFixed(2)}</td>
          <td class="num">${p10} / ${p90}</td>
          <td class="num">${cov}</td>
        </tr>
      `;
    })
    .join("");

  box.innerHTML = `
    <div class="reduction-strip">
      <span class="badge badge-ok">−${metrics.wape_reduction_vs_snaive_pct}% WAPE vs Naive</span>
      <span class="badge badge-ok">−${metrics.wape_reduction_vs_autoets_pct}% WAPE vs AutoETS</span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th class="num">WAPE</th>
            <th class="num">MASE</th>
            <th class="num">P50 Loss</th>
            <th class="num">P10/P90</th>
            <th class="num">80% Cov</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

init();
