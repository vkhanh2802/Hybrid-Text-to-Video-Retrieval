const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

class Element {
  constructor() {
    this.children = []; this.events = {}; this.attrs = {};
    this.value = ""; this.open = false; this.hidden = false; this.files = [];
    this.disabled = false; this.textContent = "";
  }
  addEventListener(name, handler) { (this.events[name] ||= []).push(handler); }
  async trigger(name, extra = {}) {
    const event = { preventDefault() { this.defaultPrevented = true; }, ...extra };
    await Promise.all((this.events[name] || []).map(handler => handler(event)));
  }
  setAttribute(name, value) { this.attrs[name] = value; }
  removeAttribute(name) { delete this[name]; }
  append(...items) { this.children.push(...items); }
  prepend(item) { this.children.unshift(item); }
  replaceChildren(...items) { this.children = items; }
  remove() {}
  scrollIntoView() {}
  focus() { this.focused = true; }
  showModal() { this.open = true; }
  close() { this.open = false; }
}

const scenario = process.argv[3];
const nodes = new Map();
function node(id) {
  if (!nodes.has(id)) nodes.set(id, new Element());
  return nodes.get(id);
}
const events = {}, requests = [], released = [], imageResolvers = [];
let urls = 0, searchError = null, imageObserverCallback, imageActive = 0, maxImageActive = 0;
const reply = (body, ok = true, status = 200) => ({ ok, status, json: async () => body });
const context = vm.createContext({
  console, AbortController, setTimeout: () => 1, clearTimeout: () => {},
  ...(scenario === "images" ? { IntersectionObserver: class {
    constructor(callback) { imageObserverCallback = callback; }
    observe() {}
    unobserve() {}
    disconnect() {}
  }} : {}),
  document: { querySelector: node, createElement: () => new Element() },
  window: { addEventListener: (name, fn) => { events[name] = fn; } },
  URL: { createObjectURL: () => `blob:${++urls}`, revokeObjectURL: value => released.push(value) },
  fetch: async (url, options) => {
    requests.push({ url, options });
    if (url.startsWith("/api/images/")) {
      imageActive++; maxImageActive = Math.max(maxImageActive, imageActive);
      return new Promise((resolve) => imageResolvers.push(() => {
        imageActive--; resolve({ ok: true, blob: async () => ({}) });
      }));
    }
    if (url === "/api/status") return reply({ state: "ready", vlm_enabled: true });
    if (url === "/api/similar") return reply({ input_type: "similar", elapsed_seconds: 0.5, result_limit: 2, query_variants: [], temporal_results: [],
      results: [{ rank: 1, video_id: "L01_V001", frame_id: 150, image_number: 2 }, { rank: 2, video_id: "L02_V003", frame_id: 40, image_number: 1 }] });
    if (searchError) return reply({ detail: searchError }, false, 422);
    if (url === "/api/search") return reply({ input_type: "text", elapsed_seconds: 1, query_variants: ["text"], results: [] });
    if (url.startsWith("/api/search/image")) return reply({ input_type: "image", elapsed_seconds: 1, query_variants: [],
      media: { width: 640, height: 360 }, text_weight: url.includes("text=") ? 0.7 : 0, llm_scoring_limit: 0, results: [] });
    if (url.startsWith("/api/search/video")) return reply({ input_type: "video", elapsed_seconds: 1, query_variants: [],
      media: { duration_seconds: 2, sampled_frames: 4 }, text_weight: 0, llm_scoring_limit: 0, results: [] });
    throw Error(`Unexpected request: ${url}`);
  },
});
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), context);
const flush = () => new Promise(resolve => setImmediate(resolve));
const calls = path => requests.filter(r => r.url === path);
const searches = () => requests.filter(r => r.url.startsWith("/api/search"));
const submit = () => node("#search-form").trigger("submit");
const setMode = mode => node("#mode-switch").trigger("change", { target: { value: mode } });
async function choose(file) {
  node("#media-file").files = [file];
  await node("#media-file").trigger("change");
}

const scenarios = {
  async text() {
    assert.equal(node("#media-panel").hidden, true);
    await submit();
    assert.equal(searches().length, 0);
    assert.equal(node("#error-panel").hidden, false);
    node("#query-text").value = "  A white and green lion dance  ";
    await submit();
    assert.deepEqual(JSON.parse(calls("/api/search")[0].options.body), { query: "A white and green lion dance" });
    assert.equal(node("#results-section").hidden, false);
    assert.equal(node("#error-panel").hidden, true);
    assert.equal(node("#query-text").disabled, false);
    node("#query-text").value = "x".repeat(8001);
    await submit();
    assert.equal(searches().length, 1);
  },
  async image() {
    await setMode("image");
    assert.equal(node("#media-panel").hidden, false);
    await submit();
    assert.equal(searches().length, 0); // No file yet.
    const file = { type: "image/png", size: 1000 };
    await choose(file);
    assert.equal(node("#media-image").hidden, false);
    assert.equal(node("#media-video").hidden, true);
    await submit();
    assert.equal(searches()[0].url, "/api/search/image");
    assert.equal(searches()[0].options.body, file);
    assert.equal(searches()[0].options.headers["Content-Type"], "image/png");
    assert.match(node("#query-context").textContent, /Ảnh 640×360/);
    node("#query-text").value = "áo đỏ & mũ";
    await submit();
    assert.equal(searches()[1].url, `/api/search/image?text=${encodeURIComponent("áo đỏ & mũ")}`);
    assert.match(node("#query-context").textContent, /70% text \+ 30% ảnh/);
    await choose({ type: "image/png", size: 11 * 1024 * 1024 });
    assert.equal(node("#error-panel").hidden, false);
    assert.equal(node("#media-image").hidden, true);
  },
  async video() {
    await setMode("video");
    const file = { type: "", size: 1000 };
    await choose(file);
    assert.equal(node("#media-video").hidden, false);
    await submit();
    assert.equal(searches()[0].url, "/api/search/video");
    assert.equal(searches()[0].options.headers["Content-Type"], "application/octet-stream");
    assert.match(node("#query-context").textContent, /Video 2\.0 giây · 4 frame mẫu/);
    await setMode("text"); // Leaving the mode drops the file and its preview URL.
    assert.equal(node("#media-video").hidden, true);
    assert.equal(node("#media-file").value, "");
    assert.equal(released.length, 1);
  },
  async error() {
    searchError = "Cannot decode this video";
    await setMode("video");
    await choose({ type: "video/mp4", size: 10 });
    await submit();
    assert.equal(node("#error-message").textContent, searchError);
    assert.equal(node("#error-panel").hidden, false);
    assert.equal(node("#search-button").disabled, false);
    assert.equal(searches().length, 1); // No automatic retry.
  },
  async "two-hundred"() {
    const results = Array.from({ length: 200 }, (_, i) => ({
      rank: i + 1, video_id: "L01_V001", frame_id: i, image_number: i + 1,
      vlm_status: i < 20 ? "reranked" : "unscored", vlm_score: i < 20 ? 8 : null,
    }));
    context.renderResults({ input_type: "text", elapsed_seconds: 1, results });
    assert.equal(node("#results-grid").children.length, 200);
    assert.equal(node("#results-title").textContent, "Top 200 frames");
    assert.match(node("#llm-scoring-note").textContent, /20 frame có điểm/);
    const content = node("#results-grid").children[199].children[1];
    assert.match(content.children[3].textContent, /chưa chấm LLM/);
  },
  async images() {
    const results = Array.from({ length: 200 }, (_, i) => ({
      rank: i + 1, video_id: "L01_V001", frame_id: i, image_number: i + 1,
      image_url: `/api/images/L01_V001/${i + 1}`,
    }));
    context.renderResults({ elapsed_seconds: 1, results });
    assert.equal(imageActive, 0); // No eager download of 200 images.
    imageObserverCallback(node("#results-grid").children.map(card => ({ isIntersecting: true, target: card.children[0] })));
    assert.equal(imageActive, 8);
    assert.equal(maxImageActive, 8);
    context.releaseResultImages();
    imageResolvers.forEach(resolve => resolve());
    await flush();
    assert.equal(imageActive, 0);
    assert.equal(requests.filter(r => r.url.startsWith("/api/images/")).length, 8); // Old pending queue cleared.
    assert.equal(urls, 0); // Late responses cannot create orphaned Blob URLs.
  },
  async "auxiliary-temporal"() {
    const results = Array.from({ length: 200 }, (_, i) => ({ rank: i + 1,
      video_id: "L01_V001", frame_id: i, image_number: i + 1, vlm_status: "unscored" }));
    const segments = results.slice(0, 5).map(result => ({ ...result, vlm_status: "skipped_temporal",
      temporal: { events: [{ action: "pour", status: "retrieved", frame_id: 1, pts_time: 1, image_url: "/x" }], verified: false } }));
    context.renderResults({ input_type: "text", elapsed_seconds: 1, results,
      temporal: { status: "applied", presentation: "auxiliary" }, temporal_results: segments });
    assert.equal(node("#results-grid").children.length, 200);
    assert.equal(node("#temporal-results-grid").children.length, 5);
    assert.equal(node("#temporal-results-section").hidden, false);
    assert.match(node("#result-count").textContent, /200 kết quả/);
    assert.notEqual(node("#results-title").textContent, "Chuỗi sự kiện");
    context.releaseResultImages();
    assert.equal(node("#temporal-results-grid").children.length, 0);
    assert.equal(node("#temporal-results-section").hidden, true);
  },
  async "vlm-off"() {
    context.renderResults({ input_type: "text", elapsed_seconds: 1, results: [], vlm_enabled: false });
    assert.match(node("#llm-scoring-note").textContent, /VLM đang tắt/);
    context.renderResults({ input_type: "text", elapsed_seconds: 1, results: [], vlm_enabled: true });
    assert.doesNotMatch(node("#llm-scoring-note").textContent, /VLM đang tắt/);
  },
  async similar() {
    context.renderResults({ input_type: "text", elapsed_seconds: 1, results: [{ rank: 1, video_id: "L01_V001", frame_id: 150, image_number: 2 }] });
    const card = node("#results-grid").children[0];
    await card.children[1].children.at(-1).trigger("click");
    assert.deepEqual(JSON.parse(calls("/api/similar")[0].options.body), { video_id: "L01_V001", frame_id: 150 });
    assert.equal(node("#results-grid").children.length, 2);
    assert.match(node("#results-title").textContent, /Tương tự L01_V001/);
    assert.equal(node("#similar-back").hidden, false);
    await card.trigger("mouseenter"); // hovered card + S key also triggers a similar search
    await events.keydown({ key: "s", target: { tagName: "BODY" }, preventDefault() {} });
    await flush();
    assert.equal(calls("/api/similar").length, 2);
    await events.keydown({ key: "s", target: { tagName: "TEXTAREA" }, preventDefault() {} });
    assert.equal(calls("/api/similar").length, 2); // typing in a text box never searches
    await node("#similar-back").trigger("click");
    assert.equal(node("#results-grid").children.length, 1);
    assert.equal(node("#similar-back").hidden, true);
  },
  async planner() {
    const payload = { input_type: "text", elapsed_seconds: 1, results: [],
      query_planner: { primary: { provider: "gemini" }, used: { provider: "opencode", model: "openai/gpt-6.1-sol" },
        fallback_used: true, reason: "dns" } };
    context.renderResults(payload);
    assert.equal(node("#query-planner-status").hidden, false);
    assert.match(node("#query-planner-status").textContent, /gemini lỗi DNS.*OpenCode fallback/);
    payload.query_planner = { used: { provider: "groq", model: "test" }, fallback_used: false };
    context.renderResults(payload);
    assert.match(node("#query-planner-status").textContent, /groq/);
    assert.doesNotMatch(node("#query-planner-status").textContent, /OpenCode fallback/);
    delete payload.query_planner;
    context.renderResults(payload);
    assert.equal(node("#query-planner-status").hidden, true);
  },
};

(async () => {
  await flush();
  if (!scenarios[scenario]) throw Error("Unknown test scenario");
  await scenarios[scenario]();
})().catch(error => { console.error(error); process.exitCode = 1; });
