(function () {
  "use strict";

  const { escapeHtml, normalizeVerdictLabel } = window.FractureAIUtils;
  const historyStore = window.FractureAIHistory;
  const appConfig = window.FRACTURE_APP_CONFIG || {};

  const SUPPORTED_EXTS = new Set(["jpg", "jpeg", "png"]);
  const CHUNK_SIZE = 10;
  const INVALID_XRAY_TEXT = "Invalid Image — Please upload a valid bone X-ray.";

  let queue = [];
  let resultPreviewUrls = [];
  let isAnalyzing = false;

  const uploadCard = document.getElementById("uploadCard");
  const dropzone = document.getElementById("dropzone");
  const singleFileInput = document.getElementById("singleFileInput");
  const multiFileInput = document.getElementById("multiFileInput");

  const selectSingleBtn = document.getElementById("selectSingleBtn");
  const selectMultiBtn = document.getElementById("selectMultiBtn");

  const queueSection = document.getElementById("queueSection");
  const queueSummary = document.getElementById("queueSummary");
  const selectedFilesList = document.getElementById("selectedFilesList");
  const clearAllBtn = document.getElementById("clearAllBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");

  const resultsSection = document.getElementById("resultsSection");
  const resultsSummary = document.getElementById("resultsSummary");
  const resultsGrid = document.getElementById("resultsGrid");
  const apiErrorBanner = document.getElementById("apiErrorBanner");
  const apiErrorMessage = document.getElementById("apiErrorMessage");
  const analyzeAnotherBtn = document.getElementById("analyzeAnotherBtn");

  const analyzingOverlay = document.getElementById("analyzingOverlay");
  const loadingStatusText = document.getElementById("loadingStatusText");

  if (!dropzone) {
    return;
  }

  function getExtension(filename) {
    const idx = filename.lastIndexOf(".");
    if (idx === -1) {
      return "";
    }
    return filename.slice(idx + 1).toLowerCase();
  }

  function createPreviewUrl(file) {
    const ext = getExtension(file.name);
    if (SUPPORTED_EXTS.has(ext) && file.size > 0) {
      return URL.createObjectURL(file);
    }
    return null;
  }

  function revokeItemUrl(item) {
    if (item && item.previewUrl) {
      URL.revokeObjectURL(item.previewUrl);
      item.previewUrl = null;
    }
  }

  function revokeResultUrls() {
    while (resultPreviewUrls.length > 0) {
      URL.revokeObjectURL(resultPreviewUrls.pop());
    }
  }

  function clearResults() {
    resultsGrid.innerHTML = "";
    resultsSummary.textContent = "";
    apiErrorBanner.style.display = "none";
    apiErrorMessage.textContent = "";
    resultsSection.style.display = "none";
    revokeResultUrls();
    uploadCard.style.display = "block";
  }

  function clearQueue() {
    while (queue.length > 0) {
      revokeItemUrl(queue.pop());
    }
    renderQueue();
  }

  function fileSignature(file) {
    return `${file.name}::${file.size}::${file.lastModified}`;
  }

  function addFiles(fileList, replaceQueue) {
    // Never carry previous completed results into a new selection session.
    if (resultsSection.style.display !== "none") {
      clearResults();
    }

    if (replaceQueue) {
      clearQueue();
    }

    const files = Array.from(fileList || []);
    if (files.length === 0) {
      return;
    }

    const maxFiles = Number(appConfig.maxBatchFiles || 200);
    const existingSigs = new Set(queue.map((item) => fileSignature(item.file)));

    for (const file of files) {
      if (queue.length >= maxFiles) {
        break;
      }
      const sig = fileSignature(file);
      if (existingSigs.has(sig)) {
        continue;
      }
      existingSigs.add(sig);

      queue.push({
        id: `${Date.now()}-${queue.length}-${Math.random().toString(36).slice(2, 8)}`,
        file,
        filename: file.name,
        previewUrl: createPreviewUrl(file),
      });
    }

    renderQueue();
  }

  function renderQueue() {
    if (queue.length === 0) {
      queueSection.style.display = "none";
      selectedFilesList.innerHTML = "";
      return;
    }

    queueSection.style.display = "block";
    queueSummary.textContent = `${queue.length} file${queue.length === 1 ? "" : "s"} selected`;
    analyzeBtn.disabled = isAnalyzing;

    selectedFilesList.innerHTML = queue
      .map((item) => {
        const thumb = item.previewUrl
          ? `<img class="selected-file-thumb" src="${item.previewUrl}" alt="${escapeHtml(item.filename)}">`
          : `<div class="selected-file-thumb">FILE</div>`;

        return `
          <div class="selected-file-item" data-id="${escapeHtml(item.id)}">
            ${thumb}
            <div class="selected-file-info">
              <div class="selected-file-name" title="${escapeHtml(item.filename)}">${escapeHtml(item.filename)}</div>
            </div>
            <button type="button" class="selected-file-remove" data-id="${escapeHtml(item.id)}" aria-label="Remove ${escapeHtml(item.filename)}">
              Remove
            </button>
          </div>
        `;
      })
      .join("");
  }

  function setLoadingState(active, totalCount) {
    isAnalyzing = active;
    analyzeBtn.disabled = active;
    if (active) {
      loadingStatusText.textContent =
        totalCount > 1
          ? `Analyzing ${totalCount} selected images...`
          : "Analyzing X-ray image...";
      analyzingOverlay.classList.add("open");
      analyzingOverlay.setAttribute("aria-hidden", "false");
    } else {
      analyzingOverlay.classList.remove("open");
      analyzingOverlay.setAttribute("aria-hidden", "true");
    }
  }

  function renderResults(results, previewUrlsByIndex, previewLookup) {
    uploadCard.style.display = "none";
    resultsSection.style.display = "block";
    apiErrorBanner.style.display = "none";

    const succeeded = results.filter((r) => r.status === "success").length;
    const failed = results.length - succeeded;

    resultsSummary.textContent = `${results.length} ${results.length === 1 ? "image" : "images"} selected | ${succeeded} analyzed | ${failed} invalid`;

    const historyRecords = [];

    resultsGrid.innerHTML = results
      .map((res, idx) => {
        const previewUrl =
          (Array.isArray(previewUrlsByIndex) && previewUrlsByIndex[idx]) ||
          previewLookup.get(res.filename) ||
          null;
        const mediaHtml = previewUrl
          ? `<img src="${previewUrl}" alt="${escapeHtml(res.filename)}">`
          : `<div class="result-media-fallback">Preview unavailable</div>`;

        if (res.status === "success") {
          const isFractured =
            String(res.predicted_class).toLowerCase() === "fractured";
          const cardClass = isFractured ? "is-fractured" : "is-clear";
          const badgeClass = isFractured ? "badge-fractured" : "badge-clear";
          const verdict = normalizeVerdictLabel(
            res.predicted_class,
            res.display_label
          );

          historyRecords.push({
            filename: res.filename,
            predictedClass: res.predicted_class,
            displayLabel: verdict,
            confidencePercent: Number(res.confidence_percent || 0),
            timestamp: new Date().toISOString(),
          });

          return `
            <article class="result-card ${cardClass}">
              <div class="result-media">${mediaHtml}</div>
              <div class="result-body">
                <div class="result-header-row">
                  <span class="result-status-text">Status: Analyzed</span>
                </div>
                <div class="preview-name">${escapeHtml(res.filename)}</div>
                <span class="result-verdict ${badgeClass}">${escapeHtml(verdict)}</span>
              </div>
            </article>
          `;
        }

        const backendDetail = res.error && res.error.message ? res.error.message : "";
        const showExtraDetail =
          backendDetail &&
          !backendDetail.startsWith("Invalid Image — Please upload a valid bone X-ray");

        return `
          <article class="result-card is-error">
            <div class="result-media">${mediaHtml}</div>
            <div class="result-body">
              <div class="result-header-row">
                <span class="badge badge-error">Invalid</span>
                <span class="result-status-text">Status: Rejected</span>
              </div>
              <div class="preview-name">${escapeHtml(res.filename || "Unknown file")}</div>
              <p style="margin:0;color:#fde68a;font-size:0.86rem;font-weight:600;">${escapeHtml(INVALID_XRAY_TEXT)}</p>
              ${showExtraDetail ? `<p class="muted" style="margin:0;font-size:0.78rem;">${escapeHtml(backendDetail)}</p>` : ""}
            </div>
          </article>
        `;
      })
      .join("");

    // Save each valid classified image as its own History record; never save invalid files.
    // When MongoDB Atlas is active on the backend, records are already persisted server-side.
    if (historyRecords.length > 0 && historyStore && appConfig.historyBackend !== "mongodb") {
      historyStore.addRecords(historyRecords);
    }

    // Clear the active queue after completion so results cannot be duplicated.
    queue = [];
    renderQueue();
  }

  function showApiError(message) {
    uploadCard.style.display = "none";
    resultsSection.style.display = "block";
    apiErrorBanner.style.display = "flex";
    apiErrorMessage.textContent = message;
    resultsSummary.textContent = "Analysis could not be completed.";
    resultsGrid.innerHTML = "";
  }

  async function runAnalysis() {
    if (queue.length === 0 || isAnalyzing) {
      return;
    }

    const activeItems = [...queue];
    setLoadingState(true, activeItems.length);

    revokeResultUrls();
    const previewUrlsByIndex = [];
    const previewLookup = new Map();
    for (const item of activeItems) {
      previewUrlsByIndex.push(item.previewUrl || null);
      if (item.previewUrl) {
        previewLookup.set(item.filename, item.previewUrl);
        resultPreviewUrls.push(item.previewUrl);
        item.previewUrl = null;
      }
    }

    try {
      const aggregatedResults = [];

      if (activeItems.length === 1) {
        const formData = new FormData();
        formData.append("image", activeItems[0].file, activeItems[0].filename);

        const response = await fetch("/api/predict", {
          method: "POST",
          body: formData,
        });

        const data = await response.json().catch(() => null);
        if (!data) {
          showApiError(`Server returned an unexpected response (HTTP ${response.status}).`);
          return;
        }
        if (response.status === 503 || data.code === "MODEL_NOT_LOADED") {
          showApiError(
            data.message ||
              "Model checkpoint is not loaded. Place models/fracture_model.pth and restart the server."
          );
          return;
        }
        if (response.status === 422 && data.status === "error") {
          renderResults([data], previewUrlsByIndex, previewLookup);
          return;
        }
        if (!response.ok) {
          showApiError(data.message || `Request failed with HTTP ${response.status}.`);
          return;
        }
        aggregatedResults.push(data);
      } else {
        for (let start = 0; start < activeItems.length; start += CHUNK_SIZE) {
          const chunk = activeItems.slice(start, start + CHUNK_SIZE);
          const formData = new FormData();
          for (const item of chunk) {
            formData.append("images", item.file, item.filename);
          }

          const response = await fetch("/api/predict/batch", {
            method: "POST",
            body: formData,
          });

          const data = await response.json().catch(() => null);
          if (!data) {
            showApiError(`Server returned an unexpected response (HTTP ${response.status}).`);
            return;
          }
          if (response.status === 503 || data.code === "MODEL_NOT_LOADED") {
            showApiError(
              data.message ||
                "Model checkpoint is not loaded. Place models/fracture_model.pth and restart the server."
            );
            return;
          }
          if (!response.ok) {
            showApiError(data.message || `Request failed with HTTP ${response.status}.`);
            return;
          }
          if (Array.isArray(data.results)) {
            aggregatedResults.push(...data.results);
          }
        }
      }

      renderResults(aggregatedResults, previewUrlsByIndex, previewLookup);
    } catch (_err) {
      showApiError("Network error while communicating with the backend.");
    } finally {
      setLoadingState(false, 0);
    }
  }

  function resetForNewAnalysis() {
    clearResults();
    clearQueue();
    singleFileInput.value = "";
    multiFileInput.value = "";
  }

  // Event wiring: Single Image & Multiple Files
  selectSingleBtn.addEventListener("click", function (e) {
    e.stopPropagation();
    singleFileInput.click();
  });

  selectMultiBtn.addEventListener("click", function (e) {
    e.stopPropagation();
    multiFileInput.click();
  });

  dropzone.addEventListener("click", function (e) {
    if (e.target.closest("button")) {
      return;
    }
    multiFileInput.click();
  });

  dropzone.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      multiFileInput.click();
    }
  });

  singleFileInput.addEventListener("change", function () {
    if (this.files && this.files.length > 0) {
      addFiles([this.files[0]], true);
    }
    this.value = "";
  });

  multiFileInput.addEventListener("change", function () {
    if (this.files && this.files.length > 0) {
      addFiles(this.files, false);
    }
    this.value = "";
  });

  dropzone.addEventListener("dragover", function (e) {
    e.preventDefault();
    dropzone.classList.add("drag-active");
  });

  dropzone.addEventListener("dragleave", function () {
    dropzone.classList.remove("drag-active");
  });

  dropzone.addEventListener("drop", function (e) {
    e.preventDefault();
    dropzone.classList.remove("drag-active");
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      addFiles(e.dataTransfer.files, false);
    }
  });

  selectedFilesList.addEventListener("click", function (e) {
    const btn = e.target.closest(".selected-file-remove");
    if (!btn) {
      return;
    }
    const id = btn.getAttribute("data-id");
    const index = queue.findIndex((item) => item.id === id);
    if (index !== -1) {
      revokeItemUrl(queue[index]);
      queue.splice(index, 1);
      renderQueue();
    }
  });

  clearAllBtn.addEventListener("click", resetForNewAnalysis);
  analyzeBtn.addEventListener("click", runAnalysis);
  analyzeAnotherBtn.addEventListener("click", resetForNewAnalysis);

  window.addEventListener("beforeunload", function () {
    clearQueue();
    revokeResultUrls();
  });
})();
