import {
  fetchHealth,
  fetchModels,
  fetchSampleCsvBlob,
  fetchSamples,
  predictBatchCsv,
  predictSingle,
} from "/js/api.js";

const HISTORY_KEY = "fraud_detection_recent_checks";

const state = {
  presets: [],
  modelsMeta: null,
  selectedFile: null,
  batchResult: null,
  batchFilter: "all",
  history: loadHistory(),
};

const els = {
  statusBadge: document.getElementById("statusBadge"),
  navBtns: document.querySelectorAll(".nav-btn"),
  tabSections: document.querySelectorAll(".tab-section"),

  txForm: document.getElementById("txForm"),
  txType: document.getElementById("txType"),
  txAmount: document.getElementById("txAmount"),
  oldbalanceOrg: document.getElementById("oldbalanceOrg"),
  newbalanceOrig: document.getElementById("newbalanceOrig"),
  oldbalanceDest: document.getElementById("oldbalanceDest"),
  newbalanceDest: document.getElementById("newbalanceDest"),
  modelSelect: document.getElementById("modelSelect"),
  predictBtn: document.getElementById("predictBtn"),
  resetBtn: document.getElementById("resetBtn"),
  sampleFraudBtn: document.getElementById("sampleFraudBtn"),
  sampleLegitBtn: document.getElementById("sampleLegitBtn"),

  resultPlaceholder: document.getElementById("resultPlaceholder"),
  resultBody: document.getElementById("resultBody"),
  verdictBox: document.getElementById("verdictBox"),
  verdictTitle: document.getElementById("verdictTitle"),
  verdictDesc: document.getElementById("verdictDesc"),
  probText: document.getElementById("probText"),
  meterFill: document.getElementById("meterFill"),
  riskLevelText: document.getElementById("riskLevelText"),
  modelUsedText: document.getElementById("modelUsedText"),
  reasonsList: document.getElementById("reasonsList"),

  csvInput: document.getElementById("csvInput"),
  batchModelSelect: document.getElementById("batchModelSelect"),
  uploadPredictBtn: document.getElementById("uploadPredictBtn"),
  runSampleCsvBtn: document.getElementById("runSampleCsvBtn"),
  batchOutput: document.getElementById("batchOutput"),
  batchSummaryCards: document.getElementById("batchSummaryCards"),
  batchTableBody: document.getElementById("batchTableBody"),
  filterBtns: document.querySelectorAll(".filter-btn"),
  downloadResultsBtn: document.getElementById("downloadResultsBtn"),

  datasetCards: document.getElementById("datasetCards"),
  modelTableBody: document.getElementById("modelTableBody"),

  historyCount: document.getElementById("historyCount"),
  historyEmpty: document.getElementById("historyEmpty"),
  historyTableWrap: document.getElementById("historyTableWrap"),
  historyTableBody: document.getElementById("historyTableBody"),
  clearHistoryBtn: document.getElementById("clearHistoryBtn"),

  messageBox: document.getElementById("messageBox"),
};

let messageTimer = null;

function showMessage(text, isError = false) {
  els.messageBox.textContent = text;
  els.messageBox.className = isError ? "message-box error" : "message-box";
  els.messageBox.classList.remove("hidden");
  clearTimeout(messageTimer);
  messageTimer = setTimeout(() => {
    els.messageBox.classList.add("hidden");
  }, 3500);
}

function formatMoney(value) {
  return Number(value).toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveHistory() {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(state.history.slice(0, 30)));
  } catch {
    // ignore storage errors
  }
}

// Tab switching
function switchTab(tabName) {
  els.navBtns.forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  els.tabSections.forEach((sec) => {
    sec.classList.toggle("active", sec.id === `tab-${tabName}`);
  });
}

els.navBtns.forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

// Sample loaders
function fillTransactionForm(tx) {
  els.txType.value = tx.type;
  els.txAmount.value = tx.amount;
  els.oldbalanceOrg.value = tx.oldbalanceOrg;
  els.newbalanceOrig.value = tx.newbalanceOrig;
  els.oldbalanceDest.value = tx.oldbalanceDest;
  els.newbalanceDest.value = tx.newbalanceDest;
}

els.sampleFraudBtn.addEventListener("click", () => {
  const sample = state.presets.find((p) => p.category === "Suspected Fraud");
  if (sample) {
    fillTransactionForm(sample.transaction);
    showMessage("Loaded a sample fraud transaction.");
  }
});

els.sampleLegitBtn.addEventListener("click", () => {
  const sample = state.presets.find((p) => p.category === "Legitimate");
  if (sample) {
    fillTransactionForm(sample.transaction);
    showMessage("Loaded a sample normal transaction.");
  }
});

els.resetBtn.addEventListener("click", () => {
  els.txForm.reset();
});

// Single transaction prediction
els.txForm.addEventListener("submit", async (e) => {
  e.preventDefault();

  const payload = {
    type: els.txType.value,
    amount: Number(els.txAmount.value),
    oldbalanceOrg: Number(els.oldbalanceOrg.value),
    newbalanceOrig: Number(els.newbalanceOrig.value),
    oldbalanceDest: Number(els.oldbalanceDest.value),
    newbalanceDest: Number(els.newbalanceDest.value),
    model_id: els.modelSelect.value,
    threshold: 0.5,
  };

  if (
    [
      payload.amount,
      payload.oldbalanceOrg,
      payload.newbalanceOrig,
      payload.oldbalanceDest,
      payload.newbalanceDest,
    ].some((v) => Number.isNaN(v) || v < 0)
  ) {
    showMessage("Please enter valid non-negative numbers.", true);
    return;
  }

  els.predictBtn.disabled = true;
  els.predictBtn.textContent = "Checking...";

  try {
    const result = await predictSingle(payload);
    renderPrediction(result);
    state.history.unshift({
      time: new Date().toLocaleTimeString(),
      type: payload.type,
      amount: payload.amount,
      modelName: result.model_name,
      probability: result.fraud_probability,
      isFraud: result.is_fraud,
    });
    state.history = state.history.slice(0, 30);
    saveHistory();
    renderHistory();
  } catch (err) {
    showMessage(err.message, true);
  } finally {
    els.predictBtn.disabled = false;
    els.predictBtn.textContent = "Predict Fraud";
  }
});

function formatRiskTier(tier) {
  if (tier === "CRITICAL" || tier === "HIGH") return "High";
  if (tier === "MEDIUM") return "Medium";
  return "Low";
}

function simplifySignalText(sig) {
  if (sig.code === "ZERO_BALANCE_DRAIN") {
    return "The sender account balance dropped completely to 0 after this transaction.";
  }
  if (sig.code === "DEST_BALANCE_UNCREDITED") {
    return "The receiver balance did not increase as expected for this transfer.";
  }
  if (sig.code === "HIGH_RISK_CHANNEL") {
    return "TRANSFER and CASH_OUT are the primary transaction types associated with fraud.";
  }
  if (sig.code === "LOW_RISK_CHANNEL") {
    return "This transaction type rarely shows fraudulent behavior in the dataset.";
  }
  if (sig.code === "HIGH_VALUE_TRANSFER") {
    return "High transaction amount (200,000 or more).";
  }
  if (sig.code === "ORIGIN_BALANCE_MISMATCH") {
    return "Sender balance change does not match the transaction amount.";
  }
  return sig.detail;
}

function renderPrediction(res) {
  els.resultPlaceholder.classList.add("hidden");
  els.resultBody.classList.remove("hidden");

  const pct = (res.fraud_probability * 100).toFixed(2);
  els.verdictBox.className = `verdict-box ${res.is_fraud ? "fraud" : "legit"}`;
  els.verdictTitle.textContent = res.is_fraud
    ? "Fraudulent Transaction"
    : "Legitimate Transaction";
  els.verdictDesc.textContent = res.is_fraud
    ? "This transaction matches patterns commonly seen in fraudulent activity."
    : "This transaction looks consistent with normal account activity.";

  els.probText.textContent = `${pct}%`;
  els.meterFill.style.width = `${Math.max(2, Math.min(100, res.fraud_probability * 100))}%`;
  const level = formatRiskTier(res.risk_tier);
  els.meterFill.className = `meter-fill ${level.toLowerCase()}`;

  els.riskLevelText.textContent = level;
  els.modelUsedText.textContent = res.model_name;

  const observations = (res.risk_signals || []).slice(0, 3).map(simplifySignalText);
  els.reasonsList.innerHTML = observations.map((text) => `<li>${text}</li>`).join("");
}

// Batch CSV
els.csvInput.addEventListener("change", () => {
  const file = els.csvInput.files && els.csvInput.files[0];
  state.selectedFile = file || null;
  els.uploadPredictBtn.disabled = !state.selectedFile;
});

async function runBatch(file) {
  els.uploadPredictBtn.disabled = true;
  els.runSampleCsvBtn.disabled = true;
  els.uploadPredictBtn.textContent = "Analyzing...";

  try {
    const res = await predictBatchCsv(file, els.batchModelSelect.value, 0.5);
    state.batchResult = res;
    state.batchFilter = "all";
    els.filterBtns.forEach((b) => b.classList.toggle("active", b.dataset.filter === "all"));
    renderBatch();
    showMessage(`Checked ${res.summary.total_transactions} transactions.`);
  } catch (err) {
    showMessage(err.message, true);
  } finally {
    els.uploadPredictBtn.disabled = !state.selectedFile;
    els.runSampleCsvBtn.disabled = false;
    els.uploadPredictBtn.textContent = "Analyze CSV";
  }
}

els.uploadPredictBtn.addEventListener("click", () => {
  if (state.selectedFile) {
    runBatch(state.selectedFile);
  }
});

els.runSampleCsvBtn.addEventListener("click", async () => {
  try {
    const blob = await fetchSampleCsvBlob();
    const file = new File([blob], "sample_transactions.csv", { type: "text/csv" });
    state.selectedFile = file;
    await runBatch(file);
  } catch (err) {
    showMessage(err.message, true);
  }
});

els.filterBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    state.batchFilter = btn.dataset.filter;
    els.filterBtns.forEach((b) => b.classList.toggle("active", b === btn));
    renderBatchTable();
  });
});

function renderBatch() {
  if (!state.batchResult) return;
  const s = state.batchResult.summary;
  els.batchOutput.classList.remove("hidden");

  const cards = [
    { label: "Total Transactions", value: s.total_transactions },
    { label: "Fraud Detected", value: s.flagged_fraud_count },
    { label: "Legitimate", value: s.legitimate_count },
    { label: "Fraud Rate", value: `${s.fraud_rate_percent}%` },
  ];

  els.batchSummaryCards.innerHTML = cards
    .map(
      (c) => `
      <div class="summary-card">
        <div class="summary-label">${c.label}</div>
        <div class="summary-value">${c.value}</div>
      </div>
    `
    )
    .join("");

  renderBatchTable();
}

function renderBatchTable() {
  if (!state.batchResult) return;
  const rows = state.batchResult.results.filter((r) => {
    if (state.batchFilter === "fraud") return r.is_fraud;
    if (state.batchFilter === "legit") return !r.is_fraud;
    return true;
  });

  els.batchTableBody.innerHTML = rows
    .slice(0, 500)
    .map(
      (r) => `
      <tr>
        <td>${r.row_index}</td>
        <td>${r.type}</td>
        <td>${formatMoney(r.amount)}</td>
        <td>${formatMoney(r.oldbalanceOrg)} to ${formatMoney(r.newbalanceOrig)}</td>
        <td>${formatMoney(r.oldbalanceDest)} to ${formatMoney(r.newbalanceDest)}</td>
        <td>${(r.fraud_probability * 100).toFixed(2)}%</td>
        <td>
          <span class="tag ${r.is_fraud ? "tag-fraud" : "tag-legit"}">
            ${r.is_fraud ? "Fraud" : "Legitimate"}
          </span>
        </td>
      </tr>
    `
    )
    .join("");
}

els.downloadResultsBtn.addEventListener("click", () => {
  if (!state.batchResult) return;
  const header = "row,type,amount,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest,fraud_probability,prediction";
  const lines = [header];
  state.batchResult.results.forEach((r) => {
    lines.push(
      [
        r.row_index,
        r.type,
        r.amount,
        r.oldbalanceOrg,
        r.newbalanceOrig,
        r.oldbalanceDest,
        r.newbalanceDest,
        r.fraud_probability,
        r.is_fraud ? "Fraud" : "Legitimate",
      ].join(",")
    );
  });

  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "fraud_results.csv";
  link.click();
  URL.revokeObjectURL(url);
});

// Model Summary
function renderModelSummary() {
  if (!state.modelsMeta) return;
  const ds = state.modelsMeta.dataset_summary;

  const cards = [
    { label: "Total Dataset Rows", value: ds.total_records.toLocaleString() },
    { label: "Fraudulent Rows", value: ds.fraud_records.toLocaleString() },
    { label: "Training Rows (70%)", value: ds.train_records.toLocaleString() },
    { label: "Testing Rows (30%)", value: ds.test_records.toLocaleString() },
  ];

  els.datasetCards.innerHTML = cards
    .map(
      (c) => `
      <div class="summary-card">
        <div class="summary-label">${c.label}</div>
        <div class="summary-value">${c.value}</div>
      </div>
    `
    )
    .join("");

  els.modelTableBody.innerHTML = state.modelsMeta.notebook_benchmarks
    .map(
      (m) => `
      <tr>
        <td><strong>${m.model}</strong></td>
        <td>${(m.accuracy * 100).toFixed(2)}%</td>
        <td>${m.precision.toFixed(4)}</td>
        <td>${m.recall.toFixed(4)}</td>
        <td>${m.f1_score.toFixed(4)}</td>
        <td>${m.roc_auc.toFixed(4)}</td>
        <td>
          <span class="tag ${m.deployed ? "tag-legit" : "tag-neutral"}">
            ${m.deployed ? "Active" : "Tested"}
          </span>
        </td>
      </tr>
    `
    )
    .join("");
}

// History
function renderHistory() {
  els.historyCount.textContent = String(state.history.length);
  if (!state.history.length) {
    els.historyEmpty.classList.remove("hidden");
    els.historyTableWrap.classList.add("hidden");
    return;
  }

  els.historyEmpty.classList.add("hidden");
  els.historyTableWrap.classList.remove("hidden");

  els.historyTableBody.innerHTML = state.history
    .map(
      (item) => `
      <tr>
        <td>${item.time}</td>
        <td>${item.type}</td>
        <td>${formatMoney(item.amount)}</td>
        <td>${item.modelName}</td>
        <td>${(item.probability * 100).toFixed(2)}%</td>
        <td>
          <span class="tag ${item.isFraud ? "tag-fraud" : "tag-legit"}">
            ${item.isFraud ? "Fraud" : "Legitimate"}
          </span>
        </td>
      </tr>
    `
    )
    .join("");
}

els.clearHistoryBtn.addEventListener("click", () => {
  state.history = [];
  saveHistory();
  renderHistory();
  showMessage("History cleared.");
});

// Init
async function init() {
  renderHistory();

  try {
    const health = await fetchHealth();
    if (health.status === "ok") {
      els.statusBadge.className = "status-badge online";
      els.statusBadge.textContent = "Server Ready";
    } else {
      els.statusBadge.className = "status-badge offline";
      els.statusBadge.textContent = "Model Error";
    }
  } catch {
    els.statusBadge.className = "status-badge offline";
    els.statusBadge.textContent = "Server Offline";
    showMessage("Backend server is not reachable.", true);
  }

  try {
    const [samplesData, modelsData] = await Promise.all([fetchSamples(), fetchModels()]);
    state.presets = samplesData.presets || [];
    state.modelsMeta = modelsData;

    if (modelsData.deployed_models) {
      const fillModels = (selectEl) => {
        selectEl.innerHTML = "";
        modelsData.deployed_models.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.textContent = m.name;
          opt.disabled = !m.loaded;
          if (m.is_default && m.loaded) opt.selected = true;
          selectEl.appendChild(opt);
        });
      };
      fillModels(els.modelSelect);
      fillModels(els.batchModelSelect);
    }

    renderModelSummary();
  } catch (err) {
    showMessage(`Could not load model details: ${err.message}`, true);
  }
}

init();
