let chartInstance = null;
let lastForecastData = null;
let selectedPolicy = "p50";

const FAMILY_ICONS = {
  "PRODUCE": "🥬",
  "DAIRY": "🥛",
  "BEVERAGES": "🥤",
  "BREAD/BAKERY": "🥖",
  "MEATS": "🥩",
  "POULTRY": "🍗",
  "SEAFOOD": "🐟",
  "DELI": "🧀",
  "EGGS": "🥚",
  "FROZEN FOODS": "🧊",
  "GROCERY I": "🛒",
  "GROCERY II": "🥫",
  "CLEANING": "🧼",
  "PERSONAL CARE": "🧴",
  "BEAUTY": "💄",
  "BABY CARE": "🍼",
  "PET SUPPLIES": "🐾",
  "LIQUOR,WINE,BEER": "🍷",
  "PREPARED FOODS": "🍱",
  "SCHOOL AND OFFICE SUPPLIES": "📚",
  "AUTOMOTIVE": "🚗",
  "HARDWARE": "🔧",
  "BOOKS": "📖",
};

const iconFor = (fam) => FAMILY_ICONS[fam] || "📦";
const fmt = (n) => Number(n).toLocaleString(undefined, { maximumFractionDigits: 1 });
const fmtInt = (n) => Math.ceil(Number(n)).toLocaleString();

const storeSelect = document.getElementById("storeSelect");
const familySelect = document.getElementById("familySelect");
const stockInput = document.getElementById("stockInput");
const promoAuto = document.getElementById("promoAuto");
const promoSlider = document.getElementById("promoSlider");
const promoLabel = document.getElementById("promoLabel");
const cqrToggle = document.getElementById("cqrToggle");
const predictBtn = document.getElementById("predictBtn");

// Tabs
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Ordering policy selector (Anti-Waste P10 / Balanced P50 / No Stockout P90)
document.querySelectorAll(".policy-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".policy-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    selectedPolicy = btn.dataset.policy;
    if (lastForecastData) {
      renderAdvisorAndTable(lastForecastData);
    }
  });
});

stockInput.addEventListener("input", () => {
  if (lastForecastData) renderAdvisorAndTable(lastForecastData);
});

promoAuto.addEventListener("change", () => {
  promoSlider.disabled = promoAuto.checked;
  promoLabel.textContent = promoAuto.checked ? "Auto" : `${promoSlider.value} items`;
});

promoSlider.addEventListener("input", () => {
  promoLabel.textContent = `${promoSlider.value} items`;
});

cqrToggle.addEventListener("change", runForecast);
predictBtn.addEventListener("click", runForecast);
storeSelect.addEventListener("change", () => runForecast(true));
familySelect.addEventListener("change", () => runForecast(true));

async function init() {
  try {
    const [healthRes, metaRes, metricsRes] = await Promise.all([
      fetch("/health"),
      fetch("/api/v1/metadata"),
      fetch("/api/v1/metrics"),
    ]);

    if (!healthRes.ok || !metaRes.ok) throw new Error("API unavailable");

    const health = await healthRes.json();
    const meta = await metaRes.json();
    const metrics = metricsRes.ok ? await metricsRes.json() : { available: false };

    const healthBadge = document.getElementById("healthBadge");
    healthBadge.textContent = `● Live · ${health.n_series.toLocaleString()} Store-Aisles`;
    healthBadge.className = "status-pill status-ok";

    storeSelect.innerHTML = meta.stores
      .map(
        (s) =>
          `<option value="${s.store_nbr}">Store #${s.store_nbr} · ${s.city} (Format ${s.type})</option>`
      )
      .join("");

    familySelect.innerHTML = meta.families
      .map((f) => `<option value="${f}">${iconFor(f)} ${f}</option>`)
      .join("");

    if (meta.stores.some((s) => s.store_nbr === 44)) storeSelect.value = "44";
    if (meta.families.includes("PRODUCE")) familySelect.value = "PRODUCE";

    renderBacktest(metrics);
    await runForecast(true);
  } catch (err) {
    const healthBadge = document.getElementById("healthBadge");
    healthBadge.textContent = "API Offline";
    healthBadge.className = "status-pill status-warn";
    console.error("Init error:", err);
  }
}

async function runForecast(autoSeedStock = false) {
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
    lastForecastData = data;

    // Seed a realistic initial shelf stock (~5 days of P50 demand) when switching aisles
    if (autoSeedStock) {
      const fiveDayStock = Math.round((data.total_p50 / 14) * 5);
      stockInput.value = Math.max(0, fiveDayStock);
    }

    renderHeaderAndKPIs(data);
    renderAdvisorAndTable(data);
    renderChart(data);
    document.getElementById("rawJson").textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    alert(`Forecast failed: ${err.message}`);
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Update Replenishment Plan";
  }
}

function renderHeaderAndKPIs(data) {
  document.getElementById("aisleTitle").textContent = `${iconFor(data.family)} ${data.family} — Store #${data.store_nbr} (${data.city})`;
  document.getElementById("aisleMeta").textContent = `${data.state} · Format ${data.store_type} · Cluster ${data.cluster} · 14-Day Probabilistic Plan`;
  document.getElementById("latencyBadge").textContent = `⚡ ${data.latency_ms.toFixed(1)} ms`;

  document.getElementById("kpiP50").textContent = `${fmt(data.total_p50)} units`;
  document.getElementById("kpiP10").textContent = `${fmt(data.total_p10)} units`;
  document.getElementById("kpiP90").textContent = `${fmt(data.total_p90)} units`;
  document.getElementById("kpiWidth").textContent = `±${fmt(data.mean_interval_width / 2)} / day`;
  document.getElementById("kpiMargins").textContent = data.use_cqr
    ? `CQR margins: B1=${data.cqr_margins["1"]}, B2=${data.cqr_margins["2"]}`
    : "CQR off (raw LightGBM)";
  document.getElementById("cutoffDate").textContent = data.cutoff_date;
}

function renderAdvisorAndTable(data) {
  const currentStock = Math.max(0, Number(stockInput.value) || 0);
  const targetTotal =
    selectedPolicy === "p10" ? data.total_p10 : selectedPolicy === "p90" ? data.total_p90 : data.total_p50;

  const orderNeeded = Math.max(0, targetTotal - currentStock);

  // Calculate projected stockout day under P50 demand & peak day
  let runningStock = currentStock;
  let stockoutDate = "No stockout (14d+)";
  let stockoutHorizon = 99;
  let peak = data.forecast[0];

  const rowsHtml = data.forecast
    .map((f) => {
      if (f.p50 > peak.p50) peak = f;
      runningStock -= f.p50;
      if (runningStock <= 0 && stockoutHorizon === 99) {
        stockoutHorizon = f.horizon;
        stockoutDate = `${f.date} (+${f.horizon}d)`;
      }
      const stockClass = runningStock <= 0 ? "stock-zero" : "stock-ok";
      const stockText = runningStock <= 0 ? `0 (Short ${fmt(Math.abs(runningStock))})` : fmt(runningStock);

      const signals = [
        f.is_payday ? `<span class="tag tag-pay">💰 Payday</span>` : "",
        f.is_weekend ? `<span class="tag tag-wknd">Weekend</span>` : "",
      ].join("");
      const bTag = f.bucket === 1 ? `<span class="tag tag-b1">Week 1</span>` : `<span class="tag tag-b2">Week 2</span>`;

      return `
        <tr>
          <td><strong>${f.date}</strong></td>
          <td>Day +${f.horizon}</td>
          <td>${bTag}</td>
          <td class="num">${fmt(f.p10)}</td>
          <td class="num"><strong>${fmt(f.p50)}</strong></td>
          <td class="num">${fmt(f.p90)}</td>
          <td class="num ${stockClass}">${stockText}</td>
          <td>${signals || "Normal"}</td>
        </tr>
      `;
    })
    .join("");

  document.getElementById("scheduleBody").innerHTML = rowsHtml;

  // Update Advisor Banner
  const banner = document.getElementById("advisorBanner");
  const riskBadge = document.getElementById("riskBadge");
  document.getElementById("orderQty").textContent = fmtInt(orderNeeded);
  document.getElementById("stockoutDay").textContent = stockoutDate;
  document.getElementById("peakDay").textContent = `${peak.date} (${fmt(peak.p50)})`;

  const policyLabel =
    selectedPolicy === "p10" ? "Anti-Waste (P10)" : selectedPolicy === "p90" ? "No-Stockout (P90)" : "Balanced (P50)";

  if (stockoutHorizon <= 4) {
    banner.className = "advisor-banner risk-high";
    riskBadge.textContent = "🚨 High Stockout Risk";
    document.getElementById("advisorNote").textContent = `Current shelf stock (${fmt(currentStock)} units) runs out in ${stockoutHorizon} days. Order ${fmtInt(orderNeeded)} units to cover ${policyLabel} 14-day demand.`;
  } else if (stockoutHorizon <= 10 || orderNeeded > 0) {
    banner.className = "advisor-banner risk-med";
    riskBadge.textContent = "⚠️ Replenishment Needed";
    document.getElementById("advisorNote").textContent = `Stock covers ${stockoutHorizon === 99 ? "14+" : stockoutHorizon} days. Ordering ${fmtInt(orderNeeded)} units satisfies your ${policyLabel} target (${fmt(targetTotal)} units).`;
  } else {
    banner.className = "advisor-banner risk-low";
    riskBadge.textContent = "✅ Shelf Fully Covered";
    document.getElementById("advisorNote").textContent = `Current shelf stock (${fmt(currentStock)} units) already exceeds the ${policyLabel} 14-day demand (${fmt(targetTotal)} units). No immediate order needed.`;
  }
}

function renderChart(data) {
  const histLabels = data.history.map((h) => h.date);
  const fcstLabels = data.forecast.map((f) => f.date);
  const allLabels = [...histLabels, ...fcstLabels];

  const nHist = data.history.length;
  const lastHistVal = data.history[nHist - 1].sales;
  const pad = Array(nHist - 1).fill(null);

  const actualSeries = [...data.history.map((h) => h.sales), ...Array(fcstLabels.length).fill(null)];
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
          label: "Peak Safety Bound (P90)",
          data: p90Series,
          borderColor: "rgba(22, 163, 74, 0.35)",
          backgroundColor: "rgba(34, 197, 94, 0.18)",
          borderWidth: 1,
          borderDash: [4, 4],
          pointRadius: 0,
          fill: "+1",
          tension: 0.25,
        },
        {
          label: "Conservative Floor (P10)",
          data: p10Series,
          borderColor: "rgba(22, 163, 74, 0.35)",
          borderWidth: 1,
          borderDash: [4, 4],
          pointRadius: 0,
          fill: false,
          tension: 0.25,
        },
        {
          label: "Expected Forecast (P50)",
          data: p50Series,
          borderColor: "#16a34a",
          backgroundColor: "#16a34a",
          borderWidth: 2.8,
          pointRadius: 3.5,
          pointHoverRadius: 6,
          fill: false,
          tension: 0.25,
        },
        {
          label: "Actual Sales",
          data: actualSeries,
          borderColor: "#0f766e",
          backgroundColor: "#0f766e",
          borderWidth: 2.3,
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
          backgroundColor: "#0f291e",
          titleColor: "#ecfdf5",
          bodyColor: "#d1fae5",
          padding: 12,
          callbacks: {
            label: (c) => `${c.dataset.label}: ${fmt(c.parsed.y)} units`,
          },
        },
      },
      scales: {
        x: {
          ticks: { color: "#5c6f64", maxTicksLimit: 12 },
          grid: { color: "rgba(20, 34, 26, 0.05)" },
        },
        y: {
          beginAtZero: true,
          ticks: { color: "#5c6f64" },
          grid: { color: "rgba(20, 34, 26, 0.08)" },
        },
      },
    },
  });
}

function renderBacktest(metrics) {
  const badge = document.getElementById("backtestBadge");
  const box = document.getElementById("backtestContainer");

  if (!metrics.available) {
    badge.textContent = "Not Generated";
    badge.className = "status-pill status-warn";
    box.innerHTML = `<p class="card-sub">Run <code>scripts/run_backtest.py</code> to generate 5-fold backtest metrics.</p>`;
    return;
  }

  badge.textContent = `✓ ${metrics.n_folds}-Fold Verified`;
  badge.className = "status-pill status-ok";

  const rows = Object.entries(metrics.models)
    .map(([name, m]) => {
      const cov = m.coverage_80_pct !== null ? `${m.coverage_80_pct.toFixed(2)}%` : "—";
      const p10 = m.pinball_p10 !== null ? m.pinball_p10.toFixed(2) : "—";
      const p90 = m.pinball_p90 !== null ? m.pinball_p90.toFixed(2) : "—";
      const w = m.mean_width !== null ? m.mean_width.toFixed(1) : "—";
      return `
        <tr>
          <td><strong>${name}</strong></td>
          <td class="num"><strong>${m.wape_pct.toFixed(2)}%</strong></td>
          <td class="num">${m.mase.toFixed(3)}</td>
          <td class="num">${m.pinball_p50.toFixed(2)}</td>
          <td class="num">${p10} / ${p90}</td>
          <td class="num">${cov}</td>
          <td class="num">${w}</td>
        </tr>
      `;
    })
    .join("");

  box.innerHTML = `
    <div class="reduction-strip">
      <span class="status-pill status-ok">−${metrics.wape_reduction_vs_snaive_pct}% WAPE vs Seasonal Naive</span>
      <span class="status-pill status-ok">−${metrics.wape_reduction_vs_autoets_pct}% WAPE vs AutoETS</span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th class="num">WAPE</th>
            <th class="num">MASE</th>
            <th class="num">Pinball P50</th>
            <th class="num">P10 / P90</th>
            <th class="num">80% Coverage</th>
            <th class="num">Mean Width</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

init();
