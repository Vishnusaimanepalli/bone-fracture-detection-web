(function () {
  "use strict";

  const HISTORY_STORAGE_KEY = "fractureai_prediction_history";
  const MAX_HISTORY_RECORDS = 200;
  let idCounter = 0;

  function escapeHtml(value) {
    if (value === null || value === undefined) {
      return "";
    }
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function normalizeVerdictLabel(predictedClass, fallbackLabel) {
    const cls = String(predictedClass || "").trim().toLowerCase();
    if (cls === "fractured") {
      return "Fractured";
    }
    if (cls === "not_fractured") {
      return "Not Fractured";
    }
    return String(fallbackLabel || predictedClass || "Unknown");
  }

  function nextRecordId() {
    idCounter += 1;
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return `${Date.now()}-${idCounter}-${Math.random().toString(36).slice(2, 9)}`;
  }

  function loadHistory() {
    try {
      const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
      if (!raw) {
        return [];
      }
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch (_err) {
      return [];
    }
  }

  function saveHistory(records) {
    try {
      const trimmed = records.slice(0, MAX_HISTORY_RECORDS);
      window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(trimmed));
      return true;
    } catch (_err) {
      return false;
    }
  }

  function addRecords(newRecords) {
    if (!Array.isArray(newRecords) || newRecords.length === 0) {
      return loadHistory();
    }
    const existing = loadHistory();
    const existingIds = new Set(existing.map((r) => r.id));
    const sanitized = [];
    for (const item of newRecords) {
      const id = item.id || nextRecordId();
      if (existingIds.has(id)) {
        continue;
      }
      existingIds.add(id);
      const predictedClass = String(item.predictedClass || "");
      sanitized.push({
        id,
        filename: String(item.filename || "unknown"),
        predictedClass,
        displayLabel: normalizeVerdictLabel(predictedClass, item.displayLabel),
        confidencePercent:
          typeof item.confidencePercent === "number" ? item.confidencePercent : 0,
        timestamp: item.timestamp || new Date().toISOString(),
      });
    }
    const updated = [...sanitized.reverse(), ...existing];
    saveHistory(updated);
    return updated;
  }

  function removeById(recordId) {
    const existing = loadHistory();
    const filtered = existing.filter((item) => item.id !== recordId);
    saveHistory(filtered);
    return filtered;
  }

  function clearAll() {
    try {
      window.localStorage.removeItem(HISTORY_STORAGE_KEY);
    } catch (_err) {
      saveHistory([]);
    }
  }

  window.FractureAIUtils = {
    escapeHtml,
    normalizeVerdictLabel,
  };

  window.FractureAIHistory = {
    load: loadHistory,
    addRecords,
    removeById,
    clearAll,
  };

  // Mobile navigation toggle
  document.addEventListener("DOMContentLoaded", function () {
    const toggle = document.getElementById("navToggle");
    const links = document.getElementById("navLinks");
    if (!toggle || !links) {
      return;
    }
    toggle.addEventListener("click", function () {
      const isOpen = links.classList.toggle("open");
      toggle.setAttribute("aria-expanded", String(isOpen));
    });
  });
})();
