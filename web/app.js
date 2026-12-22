const form = document.querySelector("#search-form");
const searchButton = document.querySelector("#search-button");
const loadingPanel = document.querySelector("#loading");
const loadingTitle = document.querySelector("#loading-title");
const errorPanel = document.querySelector("#error-panel");
const errorMessage = document.querySelector("#error-message");
const resultsSection = document.querySelector("#results-section");
const resultsGrid = document.querySelector("#results-grid");
const resultCount = document.querySelector("#result-count");
const elapsedTime = document.querySelector("#elapsed-time");
const queryVariants = document.querySelector("#query-variants");
const systemState = document.querySelector("#system-state");
const stateText = document.querySelector("#state-text");
const previewDialog = document.querySelector("#preview-dialog");
const previewImage = document.querySelector("#preview-image");
const previewLocation = document.querySelector("#preview-location");
const previewCaption = document.querySelector("#preview-caption");
const closePreview = document.querySelector("#close-preview");
const queryText = document.querySelector("#query-text");
const queryTextLabel = document.querySelector("#query-text-label");
const queryTextCount = document.querySelector("#query-text-count");
const mediaPanel = document.querySelector("#media-panel");
const mediaFile = document.querySelector("#media-file");
const mediaLabel = document.querySelector("#media-label");
const mediaHint = document.querySelector("#media-hint");
const mediaImage = document.querySelector("#media-image");
const mediaVideo = document.querySelector("#media-video");
const MiB = 1024 * 1024;
const MODES = {
  text: { maxText: 8000, label: "Mô tả cảnh cần tìm", placeholder: "Nhập query tiếng Việt hoặc tiếng Anh…" },
  image: { maxText: 2000, label: "Mô tả thêm (không bắt buộc)", placeholder: "Ví dụ: người mặc áo đỏ đứng bên phải…",
    media: "Ảnh cần tìm", accept: "image/jpeg,image/png,image/webp", maxBytes: 10 * MiB, hint: "JPEG, PNG hoặc WebP, tối đa 10 MiB." },
  video: { maxText: 2000, label: "Mô tả thêm (không bắt buộc)", placeholder: "Ví dụ: người mặc áo đỏ đứng bên phải…",
    media: "Video cần tìm", accept: "video/*,.mkv", maxBytes: 24 * MiB, hint: "Tối đa 60 giây và 24 MiB." },
};
let inputMode = "text";
let mediaUrl = null;
let searchBusy = false;
let imageRequests = new AbortController();
const imageUrls = new Set();
let imageObserver = null;
let imageLoaders = new Map();
let imageQueue = { pending: [], active: 0 };

function queueResultImage(load) {
  const queue = imageQueue;
  queue.pending.push(load);
  function drain() {
    while (queue.active < 8 && queue.pending.length) {
      queue.active++;
      Promise.resolve(queue.pending.shift()()).finally(() => { queue.active--; drain(); });
    }
  }
  drain();
}

// Hover zoom: after a short dwell, float a large copy of the already-loaded
// blob next to the card (no extra image request). Mouse-only; hides on scroll.
const hoverZoom = document.querySelector("#hover-zoom");
const hoverZoomImage = document.querySelector("#hover-zoom-image");
const HOVER_ZOOM_DELAY_MS = 450;
let hoverZoomTimer = null;

function hideHoverZoom() {
  if (hoverZoomTimer !== null) clearTimeout(hoverZoomTimer);
  hoverZoomTimer = null;
  hoverZoom.hidden = true;
}

function scheduleHoverZoom(anchor, result) {
  hideHoverZoom();
  const finePointer = typeof window.matchMedia !== "function"
    || window.matchMedia("(hover: hover) and (pointer: fine)").matches;
  if (!result.preview_url || !finePointer || typeof anchor.getBoundingClientRect !== "function") return;
  hoverZoomTimer = setTimeout(() => {
    hoverZoomTimer = null;
    const rect = anchor.getBoundingClientRect();
    const margin = 12, gap = 12;
    const width = Math.min(480, window.innerWidth - margin * 2);
    const height = width * 9 / 16;
    let left = rect.right + gap;
    if (left + width > window.innerWidth - margin) left = rect.left - width - gap;
    left = Math.min(Math.max(margin, left), window.innerWidth - width - margin);
    const top = Math.min(Math.max(margin, rect.top + (rect.height - height) / 2),
      Math.max(margin, window.innerHeight - height - margin));
    hoverZoomImage.src = result.preview_url;
    Object.assign(hoverZoom.style, { top: `${top}px`, left: `${left}px`, width: `${width}px`, height: `${height}px` });
    hoverZoom.hidden = false;
  }, HOVER_ZOOM_DELAY_MS);
}

window.addEventListener("scroll", hideHoverZoom, true);
window.addEventListener("resize", hideHoverZoom);

function lazyResultImage(image, load) {
  if (typeof IntersectionObserver === "undefined") {
    queueResultImage(load);
    return;
  }
  if (!imageObserver) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const loader = imageLoaders.get(entry.target);
        observer.unobserve(entry.target);
        imageLoaders.delete(entry.target);
        if (loader) queueResultImage(loader);
      });
    }, { rootMargin: "300px" });
    imageObserver = observer;
  }
  imageLoaders.set(image, load);
  imageObserver.observe(image);
}

function releaseResultImages() {
  hideHoverZoom();
  hoverZoomImage.removeAttribute("src");
  imageRequests.abort();
  imageObserver?.disconnect();
  imageObserver = null;
  imageLoaders.clear();
  imageQueue.pending.length = 0;
  imageQueue = { pending: [], active: 0 };
  imageRequests = new AbortController();
  if (previewDialog.open) previewDialog.close();
  previewImage.removeAttribute("src");
  resultsGrid.replaceChildren();
  document.querySelector("#temporal-results-grid").replaceChildren();
  document.querySelector("#temporal-results-section").hidden = true;
  imageUrls.forEach((url) => URL.revokeObjectURL(url));
  imageUrls.clear();
}

function setSystemState(state, vlmEnabled = true) {
  const labels = {
    cold: "Chưa nạp model",
    loading: "Đang nạp model",
    ready: vlmEnabled ? "Sẵn sàng · VLM ON" : "Sẵn sàng · VLM OFF",
    failed: "Khởi tạo thất bại",
  };
  systemState.className = `system-state ${state}`;
  stateText.textContent = labels[state] || state;
}

function setBusy(busy) {
  searchBusy = busy;
  searchButton.disabled = busy;
  queryText.disabled = busy;
  mediaFile.disabled = busy;
  document.querySelector("#mode-switch").disabled = busy;
  form.setAttribute("aria-busy", String(busy));
  loadingPanel.hidden = !busy;
  if (busy) loadingPanel.scrollIntoView({ behavior: "smooth", block: "center" });
}

function showError(message) {
  errorMessage.textContent = message;
  errorPanel.hidden = false;
  errorPanel.focus({ preventScroll: true });
  errorPanel.scrollIntoView({ behavior: "smooth", block: "center" });
}

function clearMedia() {
  mediaFile.value = "";
  showMedia(null);
}

function showMedia(file) {
  if (mediaUrl) URL.revokeObjectURL(mediaUrl);
  mediaUrl = file ? URL.createObjectURL(file) : null;
  for (const [element, mode] of [[mediaImage, "image"], [mediaVideo, "video"]]) {
    const visible = Boolean(file) && inputMode === mode;
    element.hidden = !visible;
    if (visible) element.src = mediaUrl;
    else element.removeAttribute("src");
  }
}

function setMode(mode) {
  inputMode = mode;
  const settings = MODES[mode];
  errorPanel.hidden = true;
  clearMedia();
  mediaPanel.hidden = !settings.media;
  mediaFile.accept = settings.accept || "";
  mediaLabel.textContent = settings.media || "";
  mediaHint.textContent = settings.hint || "";
  queryTextLabel.textContent = settings.label;
  queryText.placeholder = settings.placeholder;
  updateTextCount();
}

function updateTextCount() {
  queryTextCount.textContent = `${queryText.value.length} / ${MODES[inputMode].maxText}`;
}

function formatNumber(value, digits = 3) {
  return Number.isFinite(value) ? value.toFixed(digits) : "—";
}

function metadataChip(label, value, className = "") {
  const chip = document.createElement("span");
  chip.className = className;
  chip.textContent = `${label} ${value ?? "—"}`;
  return chip;
}

function openPreview(result) {
  if (!result.preview_url) return;
  previewImage.src = result.preview_url;
  previewImage.alt = `Rank ${result.rank}, ${result.video_id}, frame ${result.frame_id}`;
  previewLocation.textContent = `${result.video_id} · IMG ${result.image_number ?? "—"} · FRAME ${result.frame_id}`;
  previewCaption.textContent = result.caption || "Không có caption.";
  previewDialog.showModal();
}

function createResultCard(result) {
  // Re-rendered results (e.g. "Back" from similar) hold blob URLs that were already revoked.
  delete result.preview_url;
  const card = document.createElement("article");
  card.className = "result-card";

  const imageButton = document.createElement("button");
  imageButton.className = "image-button";
  imageButton.type = "button";
  imageButton.setAttribute("aria-label", `Mở ảnh rank ${result.rank}`);

  if (result.image_url) {
    const image = document.createElement("img");
    image.alt = `${result.video_id}, image ${result.image_number}, frame ${result.frame_id}`;
    const showMissing = () => {
      image.remove();
      imageButton.disabled = true;
      const missing = document.createElement("span");
      missing.className = "image-missing";
      missing.textContent = "IMAGE NOT FOUND";
      imageButton.prepend(missing);
    };
    const signal = imageRequests.signal;
    image.addEventListener("error", showMissing, { once: true });
    image.decoding = "async";
    lazyResultImage(imageButton, () => fetch(result.image_url, { signal })
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.blob();
      })
      .then((blob) => {
        if (signal.aborted) return;
        result.preview_url = URL.createObjectURL(blob);
        imageUrls.add(result.preview_url);
        image.src = result.preview_url;
      })
      .catch(() => { if (!signal.aborted) showMissing(); }));
    imageButton.append(image);
    imageButton.addEventListener("click", (event) => {
      hideHoverZoom();
      if (event.ctrlKey || event.metaKey) findSimilar(result);
      else openPreview(result);
    });
    imageButton.addEventListener("mouseenter", () => scheduleHoverZoom(imageButton, result));
    imageButton.addEventListener("mouseleave", hideHoverZoom);
  } else {
    const missing = document.createElement("span");
    missing.className = "image-missing";
    missing.textContent = "IMAGE NOT FOUND";
    imageButton.append(missing);
    imageButton.disabled = true;
  }

  const rank = document.createElement("span");
  rank.className = "rank-badge";
  rank.textContent = String(result.rank).padStart(2, "0");
  imageButton.append(rank);

  const content = document.createElement("div");
  content.className = "card-content";

  const video = document.createElement("strong");
  video.className = "video-id";
  video.textContent = result.video_id;

  const location = document.createElement("div");
  location.className = "location-row";
  location.append(
    metadataChip("IMG", result.image_number),
    metadataChip("FRAME", result.frame_id),
    metadataChip("SCORE", formatNumber(result.score), "score"),
  );

  const caption = document.createElement("p");
  caption.className = "caption";
  caption.textContent = result.caption || "Không có caption cho frame này.";
  caption.title = result.caption || "";

  content.append(video, location, caption);
  const llmStatus = document.createElement("span");
  const scored = result.vlm_status === "reranked" && Number.isFinite(result.vlm_score);
  llmStatus.className = scored ? "llm-status scored" : "llm-status";
  llmStatus.textContent = scored ? `LLM ${formatNumber(result.vlm_score, 1)}/10`
    : ({ missing_image: "LLM: thiếu ảnh, chưa chấm", error: "LLM: lỗi chấm",
      invalid_score: "LLM: điểm không hợp lệ", skipped_media_query: "Chỉ truy hồi · không dùng LLM",
      skipped_temporal: "Chuỗi gợi ý · chưa dùng LLM xác minh" }[result.vlm_status] || "Chỉ truy hồi · chưa chấm LLM");
  content.append(llmStatus);
  const similarButton = document.createElement("button");
  similarButton.type = "button";
  similarButton.className = "similar-select";
  similarButton.textContent = "Tìm frame tương tự (S)";
  similarButton.title = "Phím S khi rê chuột lên ảnh · Ctrl+click ảnh";
  similarButton.addEventListener("click", () => findSimilar(result));
  card.addEventListener("mouseenter", () => { hoveredResult = result; });
  card.addEventListener("mouseleave", () => { if (hoveredResult === result) hoveredResult = null; });
  content.append(similarButton);
  if (result.temporal) {
    const temporal = result.temporal;
    const details = document.createElement("details");
    details.className = "temporal-evidence";
    const summary = document.createElement("summary");
    const count = temporal.events.filter((event) => event.status === "retrieved").length;
    summary.textContent = `Chuỗi ${count}/${temporal.events.length} bước · ${formatNumber(temporal.start_seconds, 1)}–${formatNumber(temporal.end_seconds, 1)}s`;
    const note = document.createElement("p");
    note.textContent = "Gợi ý từ độ tương đồng, chưa xác minh hành động. Khoảng thời gian là span bằng chứng, không phải biên clip.";
    const events = document.createElement("ol");
    temporal.events.forEach((event) => {
      const row = document.createElement("li");
      const label = document.createElement("span");
      label.textContent = `${event.action} — ${event.status === "retrieved" ? "có gợi ý" : "chưa đủ bằng chứng"}`;
      row.append(label);
      if (event.image_url) {
        const link = document.createElement("a");
        link.href = event.image_url;
        link.target = "_blank";
        link.rel = "noopener";
        link.textContent = `Xem frame ${event.frame_id} tại ${formatNumber(event.pts_time, 1)}s (tab mới)`;
        row.append(link);
      }
      events.append(row);
    });
    details.append(summary, note, events);
    content.append(details);
  }
  card.append(imageButton, content);
  return card;
}

function renderResults(payload) {
  releaseResultImages();
  hoveredResult = null;
  lastPayload = payload;
  document.querySelector("#similar-back").hidden = payload.input_type !== "similar" || !similarBackPayload;
  queryVariants.replaceChildren();
  const plannerStatus = document.querySelector("#query-planner-status");
  const planner = payload.query_planner;
  plannerStatus.hidden = !planner;
  if (planner) {
    const reasons = { dns: "lỗi DNS", timeout: "quá thời gian chờ", invalid_output: "JSON không hợp lệ", unavailable: "không khả dụng" };
    plannerStatus.textContent = planner.fallback_used
      ? `Planner: ${planner.primary?.provider || "chính"} ${reasons[planner.reason] || planner.reason || "gặp lỗi"} → đã dùng OpenCode fallback · ${planner.used.model}.`
      : `Planner: ${planner.used.provider} · ${planner.used.model} · không dùng fallback.`;
  }

  (payload.query_variants || []).forEach((variant) => {
    const item = document.createElement("li");
    item.textContent = variant;
    queryVariants.append(item);
  });
  document.querySelector("#query-details").hidden = !payload.query_variants?.length;
  const context = document.querySelector("#query-context");
  const media = { image: "Ảnh", video: "Video" }[payload.input_type];
  context.hidden = !media;
  if (media) {
    const size = payload.input_type === "video"
      ? `${formatNumber(payload.media?.duration_seconds, 1)} giây · ${payload.media?.sampled_frames ?? "—"} frame mẫu`
      : `${payload.media?.width ?? "—"}×${payload.media?.height ?? "—"}`;
    const textShare = Math.round((payload.text_weight || 0) * 100);
    context.textContent = `${media} ${size} · ${textShare
      ? `kết hợp ${textShare}% text + ${100 - textShare}% ${media.toLowerCase()}`
      : "so khớp độ giống về hình ảnh"}.`;
  }

  payload.results.forEach((result) => resultsGrid.append(createResultCard(result)));
  const temporalApplied = payload.temporal?.status === "applied" && payload.temporal?.presentation !== "auxiliary";
  const temporalGrid = document.querySelector("#temporal-results-grid");
  temporalGrid.replaceChildren();
  (payload.temporal_results || []).forEach(result => temporalGrid.append(createResultCard(result)));
  document.querySelector("#temporal-results-section").hidden = !payload.temporal_results?.length;
  const resultLimit = payload.result_limit || payload.results.length;
  document.querySelector("#results-title").textContent = temporalApplied ? "Chuỗi sự kiện" : `Top ${resultLimit} frames`;
  const scoredCount = payload.results.filter((item) => item.vlm_status === "reranked" && Number.isFinite(item.vlm_score)).length;
  const vlmOff = payload.vlm_enabled === false;
  document.querySelector("#llm-scoring-note").textContent = temporalApplied
    ? "Chuỗi gợi ý chưa được LLM xác minh; chỉ hiển thị những bằng chứng tìm được, không thêm frame giả để bù số lượng."
    : payload.llm_scoring_limit === 0
      ? `${resultLimit} frame xếp theo độ giống hình ảnh, không dùng LLM.`
      : vlmOff
        ? `${resultLimit} frame · VLM đang tắt; điểm xếp hạng chỉ từ truy hồi, không chấm ảnh bằng Qwen.`
        : `${resultLimit} frame · LLM chỉ xét 20 ứng viên đầu trước khi xếp hạng lại · ${scoredCount} frame có điểm LLM hợp lệ. Các frame còn lại giữ điểm truy hồi.`;
  resultCount.textContent = `${payload.results.length} ${temporalApplied ? "đoạn gợi ý" : "kết quả"}${payload.temporal?.status === "fallback" ? " · chưa ghép được chuỗi, hiển thị frame" : ""}`;
  elapsedTime.textContent = `${payload.elapsed_seconds.toFixed(2)} giây`;
  resultsSection.hidden = false;
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

function errorDetail(payload, fallback) {
  if (typeof payload?.detail === "string") return payload.detail;
  if (Array.isArray(payload?.detail)) {
    return payload.detail.map((item) => item.msg || String(item)).join("; ");
  }
  return fallback;
}

async function refreshStatus() {
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    const status = await response.json();
    setSystemState(status.state, status.vlm_enabled);
    // Models load in the background at startup: keep checking until that ends.
    if (status.state === "loading" && !searchBusy) setTimeout(refreshStatus, 3000);
  } catch {
    setSystemState("failed");
  }
}

document.querySelector("#mode-switch").addEventListener("change", (event) => setMode(event.target.value));
queryText.addEventListener("input", updateTextCount);
queryText.addEventListener("keydown", (event) => {
  // Enter searches, Shift+Enter keeps a newline; IME composition is left alone.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && !searchButton.disabled) {
    event.preventDefault();
    form.requestSubmit();
  }
});
mediaFile.addEventListener("change", () => {
  errorPanel.hidden = true;
  const file = mediaFile.files[0];
  if (file && file.size > MODES[inputMode].maxBytes) {
    clearMedia();
    showError(`File quá lớn. ${MODES[inputMode].hint}`);
    return;
  }
  showMedia(file);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (searchBusy) return;
  const mode = inputMode;
  const settings = MODES[mode];
  const text = queryText.value.trim();
  const file = settings.media ? mediaFile.files[0] : null;
  if (settings.media && !file) return showError(mode === "image" ? "Chọn một ảnh để tìm." : "Chọn một video để tìm.");
  if (!settings.media && !text) return showError("Nhập mô tả cảnh cần tìm.");
  if (text.length > settings.maxText) return showError(`Mô tả không được quá ${settings.maxText} ký tự.`);

  errorPanel.hidden = true;
  loadingTitle.textContent = { text: "Đang tìm theo mô tả", image: "Đang tìm theo ảnh", video: "Đang tìm theo video" }[mode];
  setSystemState("loading");
  setBusy(true);
  try {
    const response = file
      ? await fetch(`/api/search/${mode}${text ? `?text=${encodeURIComponent(text)}` : ""}`, {
        // An unknown extension has no type; the server checks the bytes themselves.
        method: "POST", headers: { "Content-Type": file.type || "application/octet-stream" }, body: file,
      })
      : await fetch("/api/search", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query: text }),
      });
    const payload = await response.json();
    if (!response.ok) throw new Error(errorDetail(payload, "Không thể hoàn thành tìm kiếm."));
    renderResults(payload);
  } catch (error) {
    showError(error.message || "Không thể hoàn thành tìm kiếm.");
  } finally {
    setBusy(false);
    await refreshStatus();
  }
});

// Image-to-image search from one result: the frame's stored visual vector is the query.
let hoveredResult = null;
let lastPayload = null;
let similarBackPayload = null;

async function findSimilar(result) {
  if (searchBusy || !Number.isInteger(result.frame_id)) return;
  if (lastPayload?.input_type !== "similar") similarBackPayload = lastPayload;
  errorPanel.hidden = true;
  loadingTitle.textContent = `Đang tìm frame tương tự ${result.video_id} · IMG ${result.image_number ?? "—"}`;
  setSystemState("loading");
  setBusy(true);
  try {
    const response = await fetch("/api/similar", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: result.video_id, frame_id: result.frame_id }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(errorDetail(payload, "Không tìm được frame tương tự."));
    renderResults(payload);
    document.querySelector("#results-title").textContent = `Tương tự ${result.video_id} · IMG ${result.image_number ?? "—"}`;
  } catch (error) {
    showError(error.message || "Không tìm được frame tương tự.");
  } finally {
    setBusy(false);
    await refreshStatus();
  }
}

document.querySelector("#similar-back").addEventListener("click", () => {
  if (searchBusy || !similarBackPayload) return;
  const previous = similarBackPayload;
  similarBackPayload = null;
  renderResults(previous);
});

window.addEventListener("keydown", (event) => {
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(event.target?.tagName || "") || event.target?.isContentEditable;
  if (typing || event.ctrlKey || event.metaKey || event.altKey || (event.key !== "s" && event.key !== "S")) return;
  if (previewDialog.open || !hoveredResult) return;
  event.preventDefault();
  findSimilar(hoveredResult);
});

closePreview.addEventListener("click", () => previewDialog.close());
window.addEventListener("pagehide", () => {
  releaseResultImages();
});
previewDialog.addEventListener("click", (event) => {
  if (event.target === previewDialog) previewDialog.close();
});

setMode("text");
refreshStatus();
