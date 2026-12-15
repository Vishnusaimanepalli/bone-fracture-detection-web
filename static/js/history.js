(function () {
  "use strict";

  const { escapeHtml, normalizeVerdictLabel } = window.FractureAIUtils;
  const historyStore = window.FractureAIHistory;
  const historyConfig = window.FRACTURE_HISTORY_CONFIG || {};
  const useMongo = historyConfig.historyBackend === "mongodb";

  const emptyCard = document.getElementById("emptyHistoryCard");
  const tableWrap = document.getElementById("historyTableWrap");
  const tableBody = document.getElementById("historyTableBody");
  const clearHistoryBtn = document.getElementById("clearHistoryBtn");

  const confirmModal = document.getElementById("confirmClearModal");
  const cancelClearBtn = document.getElementById("cancelClearBtn");
  const confirmClearBtn = document.getElementById("confirmClearBtn");

  if (!tableBody || !historyStore) {
    return;
  }

  function formatTimestamp(isoString) {
    const date = new Date(isoString);
    if (Number.isNaN(date.getTime())) {
      return String(isoString || "");
    }
    return date.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function paintRecords(records) {
    if (!Array.isArray(records) || records.length === 0) {
      emptyCard.style.display = "block";
      tableWrap.style.display = "none";
      tableBody.innerHTML = "";
      clearHistoryBtn.disabled = true;
      return;
    }

    emptyCard.style.display = "none";
    tableWrap.style.display = "block";
    clearHistoryBtn.disabled = false;

    tableBody.innerHTML = records
      .map((item) => {
        const isFractured =
          String(item.predictedClass || "").toLowerCase() === "fractured";
        const badgeClass = isFractured ? "badge-fractured" : "badge-clear";
        const label = normalizeVerdictLabel(
          item.predictedClass,
          item.displayLabel
        );

        return `
          <tr>
            <td><strong>${escapeHtml(item.filename)}</strong></td>
            <td><span class="badge ${badgeClass}">${escapeHtml(label)}</span></td>
            <td class="muted">${escapeHtml(formatTimestamp(item.timestamp))}</td>
            <td style="text-align: right;">
              <button type="button" class="btn btn-ghost btn-sm remove-history-btn" data-id="${escapeHtml(item.id)}">
                Remove
              </button>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  async function renderHistory() {
    if (!useMongo) {
      paintRecords(historyStore.load());
      return;
    }

    try {
      const resp = await fetch("/api/history");
      const data = await resp.json().catch(() => null);
      if (resp.ok && data && Array.isArray(data.records)) {
        paintRecords(data.records);
        return;
      }
    } catch (_err) {
      // Fallback gracefully if network fails.
    }
    paintRecords(historyStore.load());
  }

  function openConfirmModal() {
    confirmModal.classList.add("open");
  }

  function closeConfirmModal() {
    confirmModal.classList.remove("open");
  }

  tableBody.addEventListener("click", async function (e) {
    const btn = e.target.closest(".remove-history-btn");
    if (!btn) {
      return;
    }
    const id = btn.getAttribute("data-id");
    if (useMongo) {
      try {
        await fetch(`/api/history/${encodeURIComponent(id)}`, { method: "DELETE" });
      } catch (_err) {
        // Ignore network errors cleanly before re-rendering.
      }
    } else {
      historyStore.removeById(id);
    }
    renderHistory();
  });

  clearHistoryBtn.addEventListener("click", openConfirmModal);
  cancelClearBtn.addEventListener("click", closeConfirmModal);

  confirmClearBtn.addEventListener("click", async function () {
    if (useMongo) {
      try {
        await fetch("/api/history", { method: "DELETE" });
      } catch (_err) {
        // Ignore network errors cleanly before re-rendering.
      }
    } else {
      historyStore.clearAll();
    }
    closeConfirmModal();
    renderHistory();
  });

  confirmModal.addEventListener("click", function (e) {
    if (e.target === confirmModal) {
      closeConfirmModal();
    }
  });

  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && confirmModal.classList.contains("open")) {
      closeConfirmModal();
    }
  });

  document.addEventListener("DOMContentLoaded", renderHistory);
})();
