(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const historyItems = [];
  const MAX_HISTORY = 12;

  const pct = (value) => `${(Number(value) * 100).toFixed(1)}%`;

  function setError(el, message) {
    if (!message) {
      el.hidden = true;
      el.textContent = "";
      return;
    }
    el.textContent = message;
    el.hidden = false;
  }

  function createTermPill(term, direction, weightText) {
    const pill = document.createElement("span");
    pill.className = `term-pill ${direction}`;
    const label = document.createElement("span");
    label.textContent = term;
    pill.appendChild(label);

    if (weightText) {
      const w = document.createElement("span");
      w.className = "term-weight";
      w.textContent = weightText;
      pill.appendChild(w);
    }
    return pill;
  }

  function createLabelPill(isSpam) {
    const span = document.createElement("span");
    span.className = `label-pill ${isSpam ? "spam" : "ham"}`;
    span.textContent = isSpam ? "Spam" : "Ham";
    return span;
  }

  // Tabs
  const tabButtons = document.querySelectorAll(".tab-btn");
  const tabPanels = document.querySelectorAll(".tab-panel");

  function switchTab(name) {
    tabButtons.forEach((btn) => {
      const active = btn.dataset.tab === name;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    tabPanels.forEach((panel) => {
      const active = panel.id === `panel-${name}`;
      panel.hidden = !active;
      panel.classList.toggle("active", active);
    });
  }

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Load health & metrics
  async function loadHealth() {
    const status = $("model-status");
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("Health check failed");
      const data = await res.json();
      status.textContent = `Model ready · ${data.model_name}`;
      status.classList.add("ready");
    } catch {
      status.textContent = "Server unavailable";
    }
  }

  async function loadMetrics() {
    try {
      const res = await fetch("/api/metrics");
      if (!res.ok) return;
      const data = await res.json();
      if (!data || !data.best_test_metrics) return;

      const best = data.best_test_metrics;
      const ds = data.dataset;
      $("metric-model").textContent = data.best_model;
      $("metric-f1").textContent = pct(best.f1);
      $("metric-precision").textContent = pct(best.precision);
      $("metric-recall").textContent = pct(best.recall);
      $("metric-accuracy").textContent = pct(best.accuracy);
      $("metric-auc").textContent = Number(best.roc_auc).toFixed(4);

      $("dataset-summary").textContent =
        `${ds.final_rows.toLocaleString()} unique messages (${ds.final_ham.toLocaleString()} ham, ` +
        `${ds.final_spam.toLocaleString()} spam; ${ds.duplicates_removed} duplicates removed). ` +
        `Evaluated on ${ds.test_rows.toLocaleString()} unseen holdout messages.`;

      const cm = best.confusion_matrix;
      $("cm-tn").textContent = cm.tn.toLocaleString();
      $("cm-fp").textContent = cm.fp.toLocaleString();
      $("cm-fn").textContent = cm.fn.toLocaleString();
      $("cm-tp").textContent = cm.tp.toLocaleString();

      const tbody = $("models-body");
      tbody.replaceChildren();
      for (const row of data.models) {
        const tr = document.createElement("tr");
        if (row.name === data.best_model) tr.className = "best-row";
        const cells = [
          row.name === data.best_model ? `${row.name} ★` : row.name,
          pct(row.cv.f1_mean),
          pct(row.test.f1),
          pct(row.test.precision),
          pct(row.test.recall),
          pct(row.test.accuracy),
        ];
        cells.forEach((value) => {
          const td = document.createElement("td");
          td.textContent = value;
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      }

      const spamBox = $("global-spam-terms");
      const hamBox = $("global-ham-terms");
      spamBox.replaceChildren();
      hamBox.replaceChildren();
      for (const item of data.top_terms.spam_terms || []) {
        spamBox.appendChild(createTermPill(item.term, "spam", `+${item.weight.toFixed(2)}`));
      }
      for (const item of data.top_terms.ham_terms || []) {
        hamBox.appendChild(createTermPill(item.term, "ham", `-${item.weight.toFixed(2)}`));
      }
    } catch {
      // Keep UI usable even if metrics fail to load
    }
  }

  // Single message prediction
  const smsInput = $("sms-input");
  const charCount = $("char-count");
  const singleError = $("single-error");
  const checkBtn = $("check-btn");

  function updateCharCount() {
    const len = smsInput.value.length;
    charCount.textContent = `${len} ${len === 1 ? "character" : "characters"}`;
  }

  smsInput.addEventListener("input", updateCharCount);

  $("clear-btn").addEventListener("click", () => {
    smsInput.value = "";
    updateCharCount();
    setError(singleError, "");
    smsInput.focus();
  });

  document.querySelectorAll(".chip[data-sample]").forEach((chip) => {
    chip.addEventListener("click", () => {
      smsInput.value = chip.dataset.sample || "";
      updateCharCount();
      runSinglePrediction(smsInput.value);
    });
  });

  function renderResult(result) {
    $("result-empty").hidden = true;
    $("result-content").hidden = false;

    const verdict = $("verdict-label");
    verdict.textContent = result.is_spam ? "Likely Spam" : "Legitimate (Ham)";
    verdict.className = `verdict-label ${result.is_spam ? "spam" : "ham"}`;

    const badge = $("risk-badge");
    badge.textContent = `${result.risk_level} risk`;
    badge.className = `risk-badge risk-${result.risk_level}`;

    const probPct = result.spam_probability * 100;
    $("spam-prob-text").textContent = `${probPct.toFixed(1)}%`;
    $("spam-progressbar").setAttribute("aria-valuenow", String(Math.round(probPct)));

    const fill = $("spam-meter-fill");
    fill.style.width = `${Math.max(2, probPct)}%`;
    fill.className = "meter-fill";
    if (result.risk_level === "high") fill.classList.add("spam");
    else if (result.risk_level === "medium") fill.classList.add("medium");

    const termsList = $("terms-list");
    termsList.replaceChildren();
    if (result.top_terms && result.top_terms.length > 0) {
      for (const term of result.top_terms) {
        const sign = term.direction === "spam" ? "+" : "-";
        termsList.appendChild(
          createTermPill(term.term, term.direction, `${sign}${Math.abs(term.impact).toFixed(2)}`)
        );
      }
    } else {
      const note = document.createElement("span");
      note.className = "muted";
      note.textContent = "No strong vocabulary weights matched.";
      termsList.appendChild(note);
    }

    const signalsGroup = $("signals-group");
    const signalsList = $("signals-list");
    signalsList.replaceChildren();
    if (result.signals && result.signals.length > 0) {
      signalsGroup.hidden = false;
      for (const sig of result.signals) {
        const li = document.createElement("li");
        li.textContent = sig.label;
        signalsList.appendChild(li);
      }
    } else {
      signalsGroup.hidden = true;
    }
  }

  function renderHistory() {
    const card = $("history-card");
    const body = $("history-body");
    if (historyItems.length === 0) {
      card.hidden = true;
      body.replaceChildren();
      return;
    }
    card.hidden = false;
    body.replaceChildren();
    for (const item of historyItems) {
      const tr = document.createElement("tr");

      const msgTd = document.createElement("td");
      msgTd.className = "msg-cell";
      msgTd.textContent = item.message;

      const labelTd = document.createElement("td");
      labelTd.appendChild(createLabelPill(item.is_spam));

      const probTd = document.createElement("td");
      probTd.textContent = pct(item.spam_probability);

      const riskTd = document.createElement("td");
      riskTd.textContent = item.risk_level.toUpperCase();

      tr.append(msgTd, labelTd, probTd, riskTd);
      body.appendChild(tr);
    }
  }

  $("clear-history-btn").addEventListener("click", () => {
    historyItems.length = 0;
    renderHistory();
  });

  async function runSinglePrediction(rawMessage) {
    const message = rawMessage.trim();
    if (!message) {
      setError(singleError, "Please enter an SMS message before checking.");
      return;
    }
    setError(singleError, "");
    checkBtn.disabled = true;
    checkBtn.textContent = "Checking…";

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed.");

      renderResult(data);
      historyItems.unshift(data);
      if (historyItems.length > MAX_HISTORY) historyItems.pop();
      renderHistory();
    } catch (err) {
      setError(singleError, err.message || "Could not reach server.");
    } finally {
      checkBtn.disabled = false;
      checkBtn.textContent = "Check Message";
    }
  }

  $("predict-form").addEventListener("submit", (event) => {
    event.preventDefault();
    runSinglePrediction(smsInput.value);
  });

  // Batch prediction
  const batchInput = $("batch-input");
  const batchCount = $("batch-count");
  const batchError = $("batch-error");
  const batchBtn = $("batch-submit-btn");

  function getBatchLines() {
    return batchInput.value
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean);
  }

  function updateBatchCount() {
    const count = getBatchLines().length;
    batchCount.textContent = `${count} ${count === 1 ? "line" : "lines"}`;
  }

  batchInput.addEventListener("input", updateBatchCount);

  $("batch-sample-btn").addEventListener("click", () => {
    batchInput.value = [
      "Congratulations! You won a FREE iPhone. Claim now at http://claim-prize.example",
      "Hey, did you finish the assignment? I'm sending my notes in 10 mins.",
      "URGENT! Call 08002986030 to unlock your £900 mobile reward before midnight.",
      "Mom says dinner is at 8 tonight, don't forget to pick up milk.",
      "Txt WIN to 87575 to enter our weekly £2000 cash draw! Cost 150p/msg.",
    ].join("\n");
    updateBatchCount();
  });

  $("batch-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const lines = getBatchLines();
    if (lines.length === 0) {
      setError(batchError, "Paste at least one SMS message to scan.");
      return;
    }

    setError(batchError, "");
    batchBtn.disabled = true;
    batchBtn.textContent = "Scanning…";

    try {
      const res = await fetch("/api/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: lines }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Batch scan failed.");

      $("batch-total").textContent = String(data.total);
      $("batch-spam").textContent = String(data.spam_count);
      $("batch-ham").textContent = String(data.ham_count);

      const body = $("batch-body");
      body.replaceChildren();
      data.results.forEach((item, index) => {
        const tr = document.createElement("tr");

        const idxTd = document.createElement("td");
        idxTd.textContent = String(index + 1);

        const labelTd = document.createElement("td");
        labelTd.appendChild(createLabelPill(item.is_spam));

        const probTd = document.createElement("td");
        probTd.textContent = pct(item.spam_probability);

        const msgTd = document.createElement("td");
        msgTd.className = "msg-cell";
        msgTd.textContent = item.message;

        tr.append(idxTd, labelTd, probTd, msgTd);
        body.appendChild(tr);
      });

      $("batch-results-wrap").hidden = false;
    } catch (err) {
      setError(batchError, err.message || "Could not reach server.");
    } finally {
      batchBtn.disabled = false;
      batchBtn.textContent = "Scan Messages";
    }
  });

  // Initialize
  loadHealth();
  loadMetrics();
})();
