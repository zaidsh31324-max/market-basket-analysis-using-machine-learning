// Frontend code for the dashboard. It uses the Flask API in app.py.

const message = document.getElementById("message");
const rulesTable = document.getElementById("rules-table");
let currentRules = [];
let itemChart;
let basketChart;
let qualityChart;

function showMessage(text, type = "danger") {
  message.innerHTML = `<div class="alert alert-${type} alert-dismissible fade show" role="alert">${text}<button type="button" class="btn-close" data-bs-dismiss="alert"></button></div>`;
}

function renderChart(topItems) {
  if (itemChart) itemChart.destroy();
  itemChart = new Chart(document.getElementById("items-chart"), {
    type: "bar",
    data: { labels: topItems.map(item => item.item), datasets: [{ data: topItems.map(item => item.count), backgroundColor: "#20554a", borderRadius: 6, borderSkipped: false }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: "#ebe7de" } }, x: { grid: { display: false }, ticks: { maxRotation: 45, minRotation: 45 } } } }
  });
}

function renderBasketChart(sizes) {
  if (basketChart) basketChart.destroy();
  basketChart = new Chart(document.getElementById("basket-chart"), {
    type: "bar", data: { labels: sizes.map(row => `${row.size} items`), datasets: [{ data: sizes.map(row => row.count), backgroundColor: "#ee7548", borderRadius: 5 }] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, ticks: { precision: 0 } }, x: { grid: { display: false } } } }
  });
}

function renderAnalysis(rules) {
  const metrics = rules.metrics || { average_confidence: 0, average_lift: 0 };
  if (qualityChart) qualityChart.destroy();
  qualityChart = new Chart(document.getElementById("quality-chart"), {
    type: "doughnut", data: { labels: ["Average confidence", "Average lift"], datasets: [{ data: [metrics.average_confidence * 100, Math.min(metrics.average_lift * 25, 100)], backgroundColor: ["#20554a", "#ee7548"], borderWidth: 0 }] },
    options: { responsive: true, maintainAspectRatio: false, cutout: "65%", plugins: { legend: { position: "bottom", labels: { boxWidth: 10 } }, tooltip: { callbacks: { label: context => context.label === "Average lift" ? ` Average lift: ${metrics.average_lift}` : ` Average confidence: ${metrics.average_confidence * 100}%` } } } }
  });
  document.getElementById("itemsets").innerHTML = (rules.itemsets || []).map(itemset => `<div class="itemset">${itemset.items.join(" + ")}<small>${(itemset.support * 100).toFixed(1)}% of baskets</small></div>`).join("") || "<span class='text-muted small'>No frequent bundles found.</span>";
}

function renderPage(summary, rules) {
  document.getElementById("filename").textContent = summary.filename;
  document.getElementById("transactions").textContent = summary.transactions;
  document.getElementById("items").textContent = summary.items;
  document.getElementById("average-basket").textContent = summary.average_basket_size;
  document.getElementById("basket-items").innerHTML = summary.all_items.map(item => `<option value="${item}">${item}</option>`).join("");
  renderChart(summary.top_items);
  renderBasketChart(summary.basket_sizes);
  document.getElementById("categories").innerHTML = summary.categories.length ? summary.categories.map(category => `<div class="category"><span>${category.name}</span><b>${category.count}</b></div>`).join("") : "<span class='text-muted small'>Upload data with a Category column to view this insight.</span>";
  currentRules = rules.rules;
  renderRules(currentRules);
  renderAnalysis(rules);
}

function renderRules(rules) {
  document.getElementById("rule-count").textContent = rules.length;
  rulesTable.innerHTML = rules.map(rule => `<tr><td>${rule.antecedents.join(", ")}</td><td>${rule.consequents.join(", ")}</td><td>${(rule.support * 100).toFixed(1)}%</td><td>${(rule.confidence * 100).toFixed(1)}%</td><td>${rule.lift.toFixed(2)}</td></tr>`).join("") || "<tr><td colspan='5' class='text-center text-muted py-3'>No rules found. Try lower settings.</td></tr>";
}

async function loadData() {
  const response = await fetch("/api/data");
  const data = await response.json();
  renderPage(data.summary, data.rules);
}

document.getElementById("analyse").addEventListener("click", async () => {
  const response = await fetch("/api/analyse", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ min_support: document.getElementById("support").value, min_confidence: document.getElementById("confidence").value, min_lift: document.getElementById("lift").value }) });
  const data = await response.json();
  if (!response.ok) return showMessage(data.error);
  currentRules = data.rules.rules;
  renderRules(currentRules);
  renderAnalysis(data.rules);
  showMessage(`Analysis completed. ${data.rules.count} rules were found.`, "success");
});

document.getElementById("rule-search").addEventListener("input", event => {
  const term = event.target.value.toLowerCase();
  const filtered = currentRules.filter(rule => [...rule.antecedents, ...rule.consequents].join(" ").toLowerCase().includes(term));
  renderRules(filtered);
});

document.getElementById("upload-form").addEventListener("submit", async event => {
  event.preventDefault();
  const formData = new FormData(); formData.append("file", document.getElementById("file").files[0]);
  const response = await fetch("/api/upload", { method: "POST", body: formData });
  const data = await response.json();
  if (!response.ok) return showMessage(data.error);
  renderPage(data.summary, data.rules); showMessage("Dataset uploaded successfully.", "success");
});

document.getElementById("reset").addEventListener("click", async () => {
  const response = await fetch("/api/reset", { method: "POST" }); const data = await response.json();
  renderPage(data.summary, data.rules); showMessage("Sample dataset restored.", "success");
});

document.getElementById("recommend").addEventListener("click", async () => {
  const items = Array.from(document.getElementById("basket-items").selectedOptions).map(option => option.value);
  const response = await fetch("/api/recommend", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ items }) });
  const data = await response.json();
  document.getElementById("recommendations").innerHTML = data.recommendations.map(item => `<li><strong>${item.item}</strong><br><small>${Math.round(item.confidence * 100)}% confidence · ${item.lift.toFixed(2)} lift</small></li>`).join("") || "<li>Select products that occur together in the data.</li>";
});

loadData().catch(() => showMessage("Could not load the project data."));
