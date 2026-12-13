(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const CONFIG_KEYS = ["IMAGE_WEIGHT", "OCR_WEIGHT", "UNKNOWN_THRESHOLD", "REVIEW_MARGIN"];
  // These values mirror DEFAULT_CONFIG in app/config.py; reset only fills the form.
  const BACKEND_DEFAULTS = {
    IMAGE_WEIGHT: 0.40,
    OCR_WEIGHT: 0.60,
    UNKNOWN_THRESHOLD: 0.35,
    REVIEW_MARGIN: 0.08,
  };
  const CATEGORY_STYLES = [
    "bg-sky-500/15 text-sky-300 border-sky-500/35 hover:bg-sky-500/25",
    "bg-amber-500/15 text-amber-300 border-amber-500/35 hover:bg-amber-500/25",
    "bg-rose-500/15 text-rose-300 border-rose-500/35 hover:bg-rose-500/25",
    "bg-purple-500/15 text-purple-300 border-purple-500/35 hover:bg-purple-500/25",
    "bg-orange-500/15 text-orange-300 border-orange-500/35 hover:bg-orange-500/25",
    "bg-yellow-500/15 text-yellow-300 border-yellow-500/35 hover:bg-yellow-500/25",
    "bg-red-500/15 text-red-300 border-red-500/35 hover:bg-red-500/25",
    "bg-teal-500/15 text-teal-300 border-teal-500/35 hover:bg-teal-500/25",
    "bg-indigo-500/15 text-indigo-300 border-indigo-500/35 hover:bg-indigo-500/25",
    "bg-pink-500/15 text-pink-300 border-pink-500/35 hover:bg-pink-500/25",
    "bg-fuchsia-500/15 text-fuchsia-300 border-fuchsia-500/35 hover:bg-fuchsia-500/25",
    "bg-cyan-500/15 text-cyan-300 border-cyan-500/35 hover:bg-cyan-500/25",
    "bg-emerald-500/15 text-emerald-300 border-emerald-500/35 hover:bg-emerald-500/25",
    "bg-blue-500/15 text-blue-300 border-blue-500/35 hover:bg-blue-500/25",
    "bg-violet-500/15 text-violet-300 border-violet-500/35 hover:bg-violet-500/25",
    "bg-lime-500/15 text-lime-300 border-lime-500/35 hover:bg-lime-500/25",
    "bg-slate-600/25 text-slate-200 border-slate-500/40 hover:bg-slate-600/35",
    "bg-zinc-700/30 text-zinc-300 border-zinc-500/40 hover:bg-zinc-700/45",
  ];
  const state = {
    categories: null,
    config: null,
    jobs: new Map(),
    selectedJobId: null,
    uploadQueue: [],
    nextQueueId: 1,
    categoryFilter: "ALL",
    search: "",
    statusFilter: "ALL",
    polling: false,
    submitting: false,
    pollTimer: null,
    passwordDrafts: new Map(),
    pollErrors: new Set(),
    toastTimer: null,
    returnFocus: null,
  };

  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (char) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    })[char]);
  }

  function number(value, fallback = 0) {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : fallback;
  }

  function int(value, fallback = 0) {
    return Math.max(0, Math.trunc(number(value, fallback)));
  }

  function apiErrorMessage(payload, status) {
    if (payload && typeof payload === "object") {
      return String(payload.detail || payload.message || `Request failed (${status})`);
    }
    return String(payload || `Request failed (${status})`);
  }

  async function api(path, options = {}) {
    const response = await fetch(path, options);
    const contentType = response.headers.get("content-type") || "";
    const payload = contentType.includes("application/json")
      ? await response.json()
      : await response.text();
    if (!response.ok) {
      throw new Error(apiErrorMessage(payload, response.status));
    }
    return payload;
  }

  function toast(message) {
    const element = $("#toast");
    element.textContent = String(message);
    element.classList.add("show");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => element.classList.remove("show"), 3200);
  }

  function displayName(label) {
    return state.categories?.display?.[label] || label || "Unknown";
  }

  function statusKind(status) {
    const normalized = String(status || "").toUpperCase();
    if (normalized.startsWith("HIGH")) return "high";
    if (normalized.startsWith("MEDIUM")) return "medium";
    if (normalized.startsWith("REVIEW")) return "review";
    if (normalized.startsWith("ERROR")) return "error";
    if (normalized.startsWith("BLANK")) return "blank";
    if (normalized.startsWith("LOW")) return "low";
    return "low";
  }

  function jobStatusKind(status) {
    const allowed = ["queued", "running", "waiting_password", "done", "error", "failed", "skipped"];
    return allowed.includes(status) ? status : "unknown";
  }

  function statusLabel(status) {
    return String(status || "unknown").replaceAll("_", " ");
  }

  function setHidden(element, hidden) {
    if (element) element.classList.toggle("hidden", hidden);
  }

  function statusBadgeClasses(status) {
    const kind = statusKind(status);
    if (kind === "high") return "bg-emerald-500/15 text-emerald-300 border-emerald-500/30";
    if (kind === "medium") return "bg-amber-500/15 text-amber-300 border-amber-500/30";
    if (kind === "review" || kind === "error") return "bg-rose-500/15 text-rose-300 border-rose-500/30";
    if (kind === "blank") return "bg-zinc-700/30 text-zinc-300 border-zinc-500/40";
    return "bg-slate-700/40 text-slate-300 border-slate-600/40";
  }

  function jobBadgeClasses(status) {
    const kind = jobStatusKind(status);
    if (kind === "done") return "bg-emerald-500/15 text-emerald-300 border-emerald-500/30";
    if (kind === "error" || kind === "failed") return "bg-rose-500/15 text-rose-300 border-rose-500/30";
    if (kind === "running" || kind === "queued") return "bg-orange-500/15 text-orange-300 border-orange-500/30";
    if (kind === "waiting_password") return "bg-amber-500/15 text-amber-300 border-amber-500/30";
    return "bg-slate-700/40 text-slate-300 border-slate-600/30";
  }

  function selectedJob() {
    return state.jobs.get(state.selectedJobId) || null;
  }

  function extensionOf(fileName) {
    const dot = String(fileName || "").lastIndexOf(".");
    return dot < 0 ? "" : String(fileName).slice(dot).toLowerCase();
  }

  function acceptedExtensions() {
    return (state.categories?.extensions || []).map((extension) => {
      const normalized = String(extension).toLowerCase();
      return normalized.startsWith(".") ? normalized : `.${normalized}`;
    });
  }

  function acceptedFormatsText() {
    return state.categories?.accepted_formats || "Loading accepted formats…";
  }

  function updateStartButton() {
    const start = $("#start-button");
    start.disabled = state.submitting || !state.uploadQueue.length || !$("#output-folder").value.trim() || !state.categories;
  }

  function switchTab(tab) {
    const validTab = tab === "configuration" ? "configuration" : "process";
    const activeTab = "inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold text-white btn-gradient transition-all";
    const idleTab = "inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 transition-all";
    $$("#tab-btn-process, #tab-btn-configuration").forEach((button) => {
      const active = button.dataset.tab === validTab;
      button.className = active ? activeTab : idleTab;
      button.setAttribute("aria-selected", String(active));
    });
    setHidden($("#view-process"), validTab !== "process");
    setHidden($("#view-configuration"), validTab !== "configuration");
    const activeRail = "w-10 h-10 rounded-xl flex items-center justify-center transition-all bg-orange-500/15 text-orange-400 border border-orange-500/40";
    const idleRail = "w-10 h-10 rounded-xl flex items-center justify-center text-slate-400 hover:text-slate-200 hover:bg-slate-800/70 transition-all";
    $("#rail-process-btn").className = validTab === "process" ? activeRail : idleRail;
    $("#rail-config-btn").className = validTab === "configuration" ? activeRail : idleRail;
    if (validTab === "configuration" && !state.config) loadConfig();
  }

  function renderJobTabs() {
    const jobs = [...state.jobs.values()].sort((a, b) => number(b.created) - number(a.created));
    const container = $("#job-list");
    if (!jobs.length) {
      container.innerHTML = "";
      container.classList.remove("flex");
      setHidden(container, true);
      return;
    }
    container.classList.add("flex");
    setHidden(container, false);
    container.innerHTML = jobs.map((job) => {
      const kind = jobStatusKind(job.status);
      const selected = job.id === state.selectedJobId;
      const dot = kind === "done" ? "bg-emerald-400" : kind === "error" ? "bg-rose-400" : "bg-orange-400";
      return `<button type="button" class="inline-flex max-w-[300px] items-center gap-2 rounded-xl border ${selected ? "border-orange-500/40 bg-orange-500/10" : "border-slate-800 bg-[#131622] hover:bg-[#191d2d]"} px-3 py-2 text-left text-xs text-slate-200 transition-colors"
        data-action="select-job" data-job-id="${esc(job.id)}" aria-pressed="${job.id === state.selectedJobId}">
        <span class="h-2 w-2 shrink-0 rounded-full ${dot}" aria-hidden="true"></span>
        <span class="max-w-[190px] truncate font-semibold" title="${esc(job.filename)}">${esc(job.filename)}</span>
        <span class="shrink-0 rounded-full border ${statusBadgeClasses(job.status)} px-2 py-0.5 text-[10px] capitalize">${esc(statusLabel(job.status))}</span>
      </button>`;
    }).join("");
  }

  function renderUploadQueue() {
    const container = $("#upload-queue");
    if (!state.uploadQueue.length) {
      container.innerHTML = "";
      updateStartButton();
      return;
    }
    container.innerHTML = state.uploadQueue.map((entry) => {
      const extension = extensionOf(entry.file.name).slice(1) || "file";
      const size = (entry.file.size / 1048576).toFixed(2);
      return `<div class="flex min-w-0 items-center gap-3 rounded-xl border border-slate-800 bg-[#0e111b] px-3 py-2.5">
        <span class="flex h-9 w-10 shrink-0 items-center justify-center rounded-lg border border-rose-500/30 bg-rose-500/15 text-[9px] font-bold uppercase tracking-wider text-rose-400">${esc(extension)}</span>
        <div class="min-w-0 flex-1">
          <div class="truncate text-sm font-semibold text-slate-100" title="${esc(entry.file.name)}">${esc(entry.file.name)}</div>
          <div class="text-xs text-slate-400">${size} MB${entry.error ? ` · <span class="text-rose-300">${esc(entry.error)}</span>` : ""}</div>
        </div>
        <button type="button" class="rounded-lg px-2 py-1 text-slate-400 hover:bg-slate-800 hover:text-rose-300" data-action="remove-upload" data-queue-id="${entry.id}"
          aria-label="Remove ${esc(entry.file.name)} from upload queue">x</button>
      </div>`;
    }).join("");
    updateStartButton();
  }

  function outputFileForPage(job, pageNumber) {
    const files = Array.isArray(job?.files) ? job.files : [];
    for (let index = 0; index < files.length; index += 1) {
      const file = files[index];
      const pages = Array.isArray(file.pages) ? file.pages.map((page) => int(page)) : [];
      const position = pages.indexOf(int(pageNumber));
      if (position >= 0) {
        return { file, documentNumber: index + 1, position: position + 1, pageCount: pages.length };
      }
    }
    return null;
  }

  function needsReviewCount(job) {
    return (Array.isArray(job?.pages) ? job.pages : []).filter((page) => {
      const status = String(page.status || "").toUpperCase();
      const label = String(page.label || "").toUpperCase();
      return status.startsWith("REVIEW")
        || status.startsWith("LOW")
        || status.startsWith("ERROR")
        || label === "UNKNOWN";
    }).length;
  }

  function elapsedSeconds(job) {
    if (job?.seconds !== null && job?.seconds !== undefined && Number.isFinite(Number(job.seconds))) {
      return Math.max(0, Number(job.seconds));
    }
    if (job?.started !== null && job?.started !== undefined && Number.isFinite(Number(job.started))) {
      return Math.max(0, Date.now() / 1000 - Number(job.started));
    }
    return null;
  }

  function renderCategoryPills(job) {
    const container = $("#category-pills");
    if (!job) {
      container.innerHTML = "";
      return;
    }
    const labels = new Set([
      ...(state.categories?.labels || []),
      ...(state.categories?.system_labels || []),
      ...Object.keys(job?.counts || {}),
      ...(Array.isArray(job?.pages) ? job.pages.map((page) => page.label).filter(Boolean) : []),
    ]);
    if (!labels.size) {
      container.innerHTML = '<span class="text-xs text-slate-400">Categories are unavailable.</span>';
      return;
    }
    const counts = job?.counts || {};
    const pageCounts = new Map();
    (Array.isArray(job?.pages) ? job.pages : []).forEach((page) => {
      if (page.label) pageCounts.set(page.label, (pageCounts.get(page.label) || 0) + 1);
    });
    container.innerHTML = [...labels].map((label, index) => {
      const count = int(counts[label], pageCounts.get(label) || 0);
      const active = state.categoryFilter === label;
      const style = CATEGORY_STYLES[index % CATEGORY_STYLES.length];
      return `<button type="button" class="inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors ${style}${active ? " ring-1 ring-white/30" : ""}${count ? "" : " opacity-60"}"
        data-action="filter-category" data-label="${esc(label)}"
        aria-pressed="${active}" title="Filter pages classified as ${esc(displayName(label))}">
        ${esc(displayName(label))}<span class="font-semibold text-white">${count}</span>
      </button>`;
    }).join("");
  }

  function matchedTerms(page) {
    const matched = page?.matched;
    if (!matched || typeof matched !== "object") return [];
    return Object.entries(matched).flatMap(([label, terms]) => {
      if (!terms || typeof terms !== "object") return [];
      return Object.keys(terms).map((term) => `${displayName(label)}: ${term}`);
    });
  }

  function pageNote(page) {
    const parts = [];
    if (page.reason) parts.push(String(page.reason));
    const terms = matchedTerms(page).slice(0, 3);
    if (terms.length) parts.push(terms.join(" · "));
    const top = Array.isArray(page.image_top) ? page.image_top[0] : null;
    if (Array.isArray(top) && top.length > 1) {
      parts.push(`Image: ${displayName(top[0])} ${(number(top[1]) * 100).toFixed(0)}%`);
    }
    return parts.join(" · ") || "No evidence note provided.";
  }

  function statusMatches(page, filter) {
    const status = String(page.status || "").toUpperCase();
    const label = String(page.label || "").toUpperCase();
    if (filter === "ALL") return true;
    if (filter === "REVIEW") return status.startsWith("REVIEW");
    if (filter === "LOW") return status.startsWith("LOW");
    if (filter === "HIGH") return status.startsWith("HIGH");
    if (filter === "MEDIUM") return status.startsWith("MEDIUM");
    if (filter === "ERROR") return status.startsWith("ERROR") || label === "ERROR";
    if (filter === "BLANK") return status.startsWith("BLANK") || label === "BLANK_PAGE";
    if (filter === "UNKNOWN") return label === "UNKNOWN";
    return true;
  }

  function renderStream(job) {
    const pages = Array.isArray(job?.pages) ? job.pages : [];
    const query = state.search.trim().toLowerCase();
    const filtered = pages.filter((page) => {
      const categoryMatches = state.categoryFilter === "ALL" || page.label === state.categoryFilter;
      const queryText = [
        `page ${page.page}`,
        displayName(page.label),
        page.status,
        page.reason,
        page.ocr_text,
        JSON.stringify(page.matched || {}),
      ].join(" ").toLowerCase();
      return categoryMatches && statusMatches(page, state.statusFilter) && (!query || queryText.includes(query));
    });
    $("#stream-heading-count").textContent = job
      ? `${filtered.length} of ${pages.length} pages`
      : "No selected job";
    $("#filter-indicator").textContent = state.categoryFilter === "ALL" ? "" : displayName(state.categoryFilter);
    setHidden($("#filter-indicator"), state.categoryFilter === "ALL");
    setHidden($("#stream-clear-filter"), state.categoryFilter === "ALL");
    const body = $("#stream-body");
    if (!job) {
      body.innerHTML = '<tr><td colspan="7" class="px-5 py-10 text-center text-sm text-slate-500">Select a job to view its page stream.</td></tr>';
      return;
    }
    if (!filtered.length) {
      body.innerHTML = `<tr><td colspan="7" class="px-5 py-10 text-center text-sm text-slate-500">${pages.length ? "No pages match these filters." : "Page results will appear here as classification progresses."}</td></tr>`;
      return;
    }
    body.innerHTML = filtered.map((page) => {
      const pageNumber = int(page.page);
      const doc = outputFileForPage(job, pageNumber);
      const docLabel = doc
        ? `Document ${doc.documentNumber} · Page ${doc.position} of ${doc.pageCount}`
        : "Not assigned yet";
      const score = (number(page.evidence_score) * 100).toFixed(1);
      const time = `${number(page.total_time).toFixed(1)}s`;
      return `<tr tabindex="0" role="button" data-action="open-page" data-page="${pageNumber}"
          aria-label="View page ${pageNumber}, ${esc(displayName(page.label))}, ${esc(page.status || "unknown")}">
        <td class="whitespace-nowrap px-5 py-3.5 font-mono text-xs font-semibold text-slate-200">Page ${String(pageNumber).padStart(2, "0")}</td>
        <td class="px-4 py-3.5">
          <div class="font-semibold text-slate-100">${esc(displayName(page.label))}</div>
          <div class="mt-1 text-[11px] text-slate-400">${esc(docLabel)}</div>
        </td>
        <td class="whitespace-nowrap px-4 py-3.5 font-mono text-xs font-semibold text-slate-200">${score}%</td>
        <td class="px-4 py-3.5"><span class="inline-flex whitespace-nowrap rounded-full border px-2.5 py-1 text-[10px] font-semibold ${statusBadgeClasses(page.status)}">${esc(page.status || "Unknown")}</span></td>
        <td class="max-w-[360px] truncate px-4 py-3.5 text-xs text-slate-400" title="${esc(pageNote(page))}">${esc(pageNote(page))}</td>
        <td class="whitespace-nowrap px-4 py-3.5 text-right font-mono text-[11px] text-slate-400">${time}</td>
        <td class="px-5 py-3.5 text-right"><button type="button" class="rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-orange-500/50 hover:text-orange-300" data-action="open-page" data-page="${pageNumber}">View Page</button></td>
      </tr>`;
    }).join("");
  }

  function renderOutputFiles(job) {
    const container = $("#output-files");
    if (!container) return;
    const files = Array.isArray(job?.files) ? job.files : [];
    if (!files.length) {
      container.innerHTML = "";
      return;
    }
    container.innerHTML = `<div class="mt-3 max-h-52 overflow-auto rounded-xl border border-slate-800">
      <table class="w-full min-w-[480px] border-collapse text-left text-xs">
      <thead><tr class="bg-[#0e111b]/70 text-[10px] uppercase tracking-wider text-slate-400"><th class="px-3 py-2.5">Folder</th><th class="px-3 py-2.5">File</th><th class="px-3 py-2.5">Pages</th></tr></thead>
      <tbody class="divide-y divide-slate-800/60">${files.map((file) => `<tr>
        <td class="px-3 py-2.5 font-semibold text-slate-200">${esc(file.folder)}</td><td class="break-all px-3 py-2.5 font-mono text-slate-300">${esc(file.file)}</td>
        <td class="px-3 py-2.5 text-slate-400">${Array.isArray(file.pages) ? file.pages.map((page) => int(page)).join(", ") : ""}</td>
      </tr>`).join("")}</tbody>
    </table></div>`;
  }

  function capturePasswordFocus() {
    const active = document.activeElement;
    if (!(active instanceof HTMLInputElement) || !active.classList.contains("password-input")) return null;
    const id = active.dataset.jobId;
    state.passwordDrafts.set(id, active.value);
    return {
      id,
      start: active.selectionStart,
      end: active.selectionEnd,
    };
  }

  function restorePasswordFocus(focus) {
    if (!focus) return;
    const input = $$(".password-input").find((element) => element.dataset.jobId === focus.id);
    if (!input) return;
    input.focus({ preventScroll: true });
    if (Number.isInteger(focus.start) && Number.isInteger(focus.end)) {
      input.setSelectionRange(focus.start, focus.end);
    }
  }

  function renderProgress() {
    const focus = capturePasswordFocus();
    const job = selectedJob();
    const container = $("#progress-card");
    const total = int(job?.total_pages);
    const done = int(job?.done_pages);
    const percent = total ? Math.max(0, Math.min(100, (done / total) * 100)) : 0;
    const files = Array.isArray(job?.files) ? job.files : [];
    const folderCount = new Set(files.map((file) => file.folder).filter(Boolean)).size;
    const seconds = elapsedSeconds(job);
    const reviewCount = needsReviewCount(job);
    const progressText = !job
      ? "No job selected"
      : total
      ? `${done} of ${total} pages classified (${Math.round(percent)}%)`
      : job.status === "queued" ? "Waiting for the classifier…" : "Preparing the document…";
    const conversion = job?.converted_with
      ? `<span class="mt-1 inline-flex items-center rounded-full border border-cyan-500/25 bg-cyan-500/10 px-2.5 py-1 text-[10px] font-medium text-cyan-300">Converted to PDF · ${esc(job.converted_with)}</span>`
      : "";
    const error = job?.error || job?.clientError;
    const password = job?.status === "waiting_password"
      ? `<div class="mt-4 rounded-xl border border-amber-500/30 bg-amber-500/5 p-3.5">
          <div class="font-semibold text-amber-200">Password required</div>
          <div class="mt-1 text-xs text-slate-400">Enter the password to continue, or skip this file.</div>
          <div class="mt-3 flex flex-wrap gap-2">
            <input class="password-input min-w-[180px] flex-1 rounded-xl border border-slate-700 bg-[#0e111b] px-3 py-2 text-sm text-slate-100 focus:border-orange-500 focus:outline-none" type="password" data-job-id="${esc(job.id)}" aria-label="Password for ${esc(job.filename)}"
              placeholder="Password" autocomplete="off" value="${esc(state.passwordDrafts.get(job.id) || "")}">
            <button type="button" class="rounded-xl bg-slate-800 px-3.5 py-2 text-xs font-semibold text-slate-100 hover:bg-slate-700" data-action="enter-password" data-job-id="${esc(job.id)}">Enter password</button>
            <button type="button" class="rounded-xl border border-slate-700 px-3.5 py-2 text-xs font-semibold text-slate-200 hover:bg-slate-800" data-action="skip-job" data-job-id="${esc(job.id)}">Skip this file</button>
          </div>
          <div class="mt-2 text-[11px] text-slate-400">${int(job.tries_left)} ${int(job.tries_left) === 1 ? "try" : "tries"} left</div>
          <div class="mt-2 text-xs text-rose-300" data-password-error="${esc(job.id)}"></div>
        </div>`
      : "";
    const output = job?.status === "done"
      ? `<div class="mt-5 border-t border-slate-800/80 pt-4">
          <div class="text-[11px] font-bold uppercase tracking-wider text-slate-400">Output</div>
          <div class="mt-2 break-all text-xs text-slate-400"><strong class="text-slate-200">Folder:</strong> <span class="font-mono text-slate-300">${esc(job.job_dir || "")}</span></div>
          <div class="mt-1 break-all text-xs text-slate-400"><strong class="text-slate-200">JSON:</strong> <span class="font-mono text-slate-300">${esc(job.json_report || "")}</span></div>
          <div class="mt-3 flex flex-wrap gap-3">
            <button type="button" class="text-xs font-medium text-cyan-400 hover:text-cyan-300" data-action="open-json">Inspect JSON</button>
            <button type="button" class="text-xs font-medium text-orange-400 hover:text-orange-300" data-action="open-folders">Folder structure</button>
            <a class="text-xs font-medium text-cyan-400 hover:text-cyan-300" href="/api/jobs/${encodeURIComponent(job.id)}/report" download>Download JSON</a>
          </div>
          <div id="output-files"></div>
        </div>`
      : "";

    container.innerHTML = `<div>
      <div class="mb-3 flex items-center justify-between gap-2">
        <span class="text-xs font-bold tracking-wider uppercase text-slate-400">Progress &amp; Results</span>
        <span class="text-xs font-medium text-slate-300">${esc(progressText)}</span>
      </div>
      <div class="mb-2.5 flex items-center justify-between gap-3">
        <div class="min-w-0">
          <h3 class="truncate font-display text-lg font-bold text-white" title="${esc(job?.filename || "")}">${esc(job?.filename || "No job selected")}</h3>
          ${conversion}
        </div>
        <span class="shrink-0 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold capitalize ${jobBadgeClasses(job?.status)}">${esc(job ? statusLabel(job.status) : "Idle")}</span>
      </div>
      <div class="h-2.5 w-full overflow-hidden rounded-full border border-slate-800 bg-[#0b0d14]" role="progressbar" aria-label="Pages classified" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(percent)}">
        <div class="h-full rounded-full bg-gradient-to-r from-emerald-400 via-teal-400 to-cyan-400 transition-all duration-300" style="width:${percent.toFixed(1)}%"></div>
      </div>
      <div class="mt-2 flex justify-between gap-3 text-[11px] text-slate-400"><span>${esc(progressText)}</span><span>${Math.round(percent)}%</span></div>
      <div class="mt-4 flex flex-wrap items-center gap-2">
        <div class="rounded-full border border-slate-800 bg-[#0e111b] px-3 py-1.5 text-xs text-slate-300">Total Pages: <strong class="font-semibold text-white">${total}</strong></div>
        <div class="rounded-full border border-slate-800 bg-[#0e111b] px-3 py-1.5 text-xs text-slate-300">Logical Documents: <strong class="font-semibold text-white">${files.length}</strong></div>
        <div class="rounded-full border border-slate-800 bg-[#0e111b] px-3 py-1.5 text-xs text-slate-300">Folders Created: <strong class="font-semibold text-white">${folderCount}</strong></div>
        <div class="rounded-full border border-slate-800 bg-[#0e111b] px-3 py-1.5 text-xs text-slate-300">Needs review: <strong class="font-semibold text-amber-300">${reviewCount}</strong></div>
        <div class="rounded-full border border-slate-800 bg-[#0e111b] px-3 py-1.5 text-xs text-slate-300">Time Elapsed: <strong class="font-semibold text-cyan-300">${seconds === null ? "—" : `${seconds.toFixed(1)}s`}</strong></div>
      </div>
      ${error ? `<div class="mt-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300" role="alert">${esc(error)}</div>` : ""}
      ${password}
      <div class="mt-5">
        <div class="mb-2.5 flex items-center justify-between">
          <span class="text-xs font-semibold text-slate-300">Document Types</span>
          <button type="button" id="progress-clear-filter" class="text-xs font-medium text-orange-400 hover:text-orange-300" data-action="clear-filter"${state.categoryFilter === "ALL" ? " hidden" : ""}>Reset filter</button>
        </div>
        <div id="category-pills" class="flex flex-wrap gap-2"></div>
        ${job && !Object.keys(job.counts || {}).length && !files.length && !job.pages?.length ? '<p class="mt-2 text-xs text-slate-500">Category counts will appear as pages are classified.</p>' : ""}
      </div>
      ${output}
      </div>`;
    setHidden($("#stream-clear-filter"), state.categoryFilter === "ALL");
    renderCategoryPills(job);
    renderOutputFiles(job);
    renderStream(job);
    restorePasswordFocus(focus);
  }

  function renderApp() {
    renderJobTabs();
    renderUploadQueue();
    renderProgress();
  }

  function setModelStatus(health) {
    const model = health?.image_model || {};
    const stateName = String(model.state || "unknown");
    const pill = $("#model-status");
    const label = {
      ready: "Image & OCR Model: Ready",
      loading: "Image & OCR Model: Loading",
      disabled: "Image & OCR Model: OCR only",
      error: "Image & OCR Model: Unavailable",
      idle: "Image & OCR Model: Not loaded",
    }[stateName] || `Image model: ${stateName}`;
    pill.title = String(model.message || "");
    const dotColor = stateName === "ready" ? "emerald" : stateName === "loading" ? "amber" : "rose";
    const borderColor = stateName === "ready" ? "emerald" : stateName === "loading" ? "amber" : "rose";
    pill.classList.remove("border-emerald-500/30", "border-amber-500/30", "border-rose-500/30");
    pill.classList.add(`border-${borderColor}-500/30`);
    $(".model-ping", pill).className = `model-ping absolute inline-flex h-full w-full animate-ping rounded-full bg-${dotColor}-400 opacity-75`;
    $(".model-dot", pill).className = `model-dot relative inline-flex h-2.5 w-2.5 rounded-full bg-${dotColor}-400`;
    $(".model-label", pill).textContent = label;
  }

  async function loadHealth() {
    try {
      setModelStatus(await api("/api/health"));
    } catch (error) {
      setModelStatus({ image_model: { state: "error", message: error.message } });
      $(".model-label", $("#model-status")).textContent = "Backend unreachable";
    }
  }

  function setConfigForm(config) {
    CONFIG_KEYS.forEach((key) => {
      const input = $(`#${key}`);
      if (input) input.value = config[key] ?? "";
    });
    checkWeightSum();
  }

  function checkWeightSum() {
    const image = Number.parseFloat($("#IMAGE_WEIGHT").value);
    const ocr = Number.parseFloat($("#OCR_WEIGHT").value);
    const banner = $("#weight-warning");
    if (!Number.isFinite(image) || !Number.isFinite(ocr)) {
      setHidden(banner, true);
      return;
    }
    const sum = image + ocr;
    setHidden(banner, Math.abs(sum - 1) <= 0.001);
    $("#weight-warning-text").textContent =
      `IMAGE_WEIGHT + OCR_WEIGHT currently sums to ${sum.toFixed(2)}. Recommended sum is 1.00.`;
  }

  async function loadConfig() {
    try {
      state.config = await api("/api/config");
      setConfigForm(state.config);
      $("#config-message").textContent = "";
    } catch (error) {
      $("#config-message").textContent = error.message;
      $("#config-message").className = "mt-3 text-xs text-rose-300";
    }
  }

  async function saveConfig() {
    const body = {};
    CONFIG_KEYS.forEach((key) => {
      body[key] = Number.parseFloat($(`#${key}`).value);
    });
    setHidden($("#saved-banner"), true);
    $("#config-message").textContent = "Saving…";
    $("#config-message").className = "mt-3 text-xs text-slate-400";
    try {
      state.config = await api("/api/config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      setConfigForm(state.config);
      $("#config-message").textContent = "";
      setHidden($("#saved-banner"), false);
      toast("Configuration saved for the next job.");
    } catch (error) {
      $("#config-message").textContent = error.message;
      $("#config-message").className = "mt-3 text-xs text-rose-300";
      toast(error.message);
    }
  }

  function resetConfigForm() {
    setConfigForm(BACKEND_DEFAULTS);
    setHidden($("#saved-banner"), true);
    $("#config-message").textContent = "Defaults loaded into the form. Click Save configuration to apply them.";
    $("#config-message").className = "mt-3 text-xs text-slate-400";
  }

  async function loadLastFolder() {
    try {
      const result = await api("/api/last-folder");
      if (result.path) $("#output-folder").value = result.path;
    } catch (error) {
      $("#folder-message").textContent = error.message;
      $("#folder-message").className = "mt-2 text-xs text-rose-300";
    }
    updateStartButton();
  }

  async function browseFolder() {
    const button = $("#browse-button");
    const message = $("#folder-message");
    button.disabled = true;
    message.textContent = "Opening the native folder picker…";
    message.className = "mt-2 text-xs text-slate-400";
    try {
      const result = await api("/api/browse-folder", { method: "POST" });
      if (!result.ok || !result.path) {
        message.textContent = result.message || "No folder selected.";
        message.className = "mt-2 text-xs text-rose-300";
        return;
      }
      $("#output-folder").value = result.path;
      message.textContent = result.message || "Folder is ready.";
      message.className = "mt-2 text-xs text-emerald-300";
    } catch (error) {
      message.textContent = error.message;
      message.className = "mt-2 text-xs text-rose-300";
      toast(error.message);
    } finally {
      button.disabled = false;
      updateStartButton();
    }
  }

  function addFiles(fileList) {
    const accepted = acceptedExtensions();
    if (!accepted.length) {
      toast("Accepted file types are still loading from the server.");
      return;
    }
    const rejected = [];
    [...fileList].forEach((file) => {
      const extension = extensionOf(file.name);
      if (!accepted.includes(extension)) {
        rejected.push(file.name);
        return;
      }
      state.uploadQueue.push({ id: state.nextQueueId++, file, error: "" });
    });
    $("#file-input").value = "";
    if (rejected.length) {
      toast(`${rejected.length} file${rejected.length === 1 ? "" : "s"} rejected. Accepted: ${acceptedFormatsText()}`);
    }
    renderUploadQueue();
  }

  async function startJobs() {
    if (!state.uploadQueue.length || !$("#output-folder").value.trim()) return;
    const start = $("#start-button");
    const message = $("#start-message");
    const selected = [...state.uploadQueue];
    const completedQueueIds = new Set();
    state.submitting = true;
    start.disabled = true;
    message.textContent = "Submitting files…";
    message.className = "text-xs text-slate-400";

    for (const entry of selected) {
      const data = new FormData();
      data.append("file", entry.file);
      data.append("output_dir", $("#output-folder").value.trim());
      let result;
      try {
        result = await api("/api/jobs", { method: "POST", body: data });
      } catch (error) {
        entry.error = error.message;
        toast(`${entry.file.name}: ${error.message}`);
        continue;
      }
      const summary = {
        ...result,
        created: Date.now() / 1000,
        pages: [],
        counts: {},
        files: [],
        total_pages: 0,
        done_pages: 0,
      };
      state.jobs.set(result.id, summary);
      state.selectedJobId = result.id;
      completedQueueIds.add(entry.id);
      renderApp();
      await refreshJob(result.id, false);
    }

    state.uploadQueue = state.uploadQueue.filter((entry) => !completedQueueIds.has(entry.id));
    renderApp();
    message.textContent = completedQueueIds.size
      ? `Submitted ${completedQueueIds.size} file${completedQueueIds.size === 1 ? "" : "s"}.`
      : "No files were submitted.";
    message.className = completedQueueIds.size ? "text-xs text-emerald-300" : "text-xs text-rose-300";
    state.submitting = false;
    updateStartButton();
    ensurePolling();
  }

  async function refreshJob(id, reportError = true) {
    try {
      const job = await api(`/api/jobs/${encodeURIComponent(id)}`);
      state.jobs.set(job.id, job);
      state.pollErrors.delete(id);
      if (job.id === state.selectedJobId) renderApp();
      else renderJobTabs();
      return job;
    } catch (error) {
      const current = state.jobs.get(id);
      if (current) current.clientError = error.message;
      if (reportError && !state.pollErrors.has(id)) {
        state.pollErrors.add(id);
        toast(`Could not refresh job: ${error.message}`);
      }
      if (id === state.selectedJobId) renderApp();
      return null;
    }
  }

  function hasPollableJobs() {
    return [...state.jobs.values()].some((job) => ["queued", "running"].includes(job.status));
  }

  function ensurePolling() {
    clearTimeout(state.pollTimer);
    if (state.polling || !hasPollableJobs()) return;
    state.pollTimer = setTimeout(pollActiveJobs, 1200);
  }

  async function pollActiveJobs() {
    if (state.polling) return;
    state.polling = true;
    const activeIds = [...state.jobs.values()]
      .filter((job) => ["queued", "running"].includes(job.status))
      .map((job) => job.id);
    await Promise.all(activeIds.map((id) => refreshJob(id)));
    state.polling = false;
    renderJobTabs();
    ensurePolling();
  }

  async function loadJobs() {
    try {
      const summaries = await api("/api/jobs");
      state.jobs = new Map((Array.isArray(summaries) ? summaries : []).map((job) => [job.id, job]));
      const active = [...state.jobs.values()].filter((job) => ["queued", "running"].includes(job.status));
      if (!state.selectedJobId) state.selectedJobId = summaries[0]?.id || null;
      await Promise.all(active.map((job) => refreshJob(job.id, false)));
      if (state.selectedJobId) await refreshJob(state.selectedJobId, false);
      renderApp();
      ensurePolling();
    } catch (error) {
      $("#jobs-load-message").textContent = error.message;
      $("#jobs-load-message").className = "text-xs text-rose-300";
      toast(`Could not load jobs: ${error.message}`);
    }
  }

  async function selectJob(id) {
    if (!state.jobs.has(id)) return;
    state.selectedJobId = id;
    state.categoryFilter = "ALL";
    renderApp();
    await refreshJob(id);
    ensurePolling();
  }

  async function submitPassword(id) {
    const input = $$(".password-input").find((element) => element.dataset.jobId === id);
    const errorElement = $(`[data-password-error="${CSS.escape(id)}"]`);
    const password = input?.value || state.passwordDrafts.get(id) || "";
    if (!password) {
      if (errorElement) errorElement.textContent = "Enter the password to continue.";
      input?.focus();
      return;
    }
    if (input) input.disabled = true;
    if (errorElement) errorElement.textContent = "";
    try {
      await api(`/api/jobs/${encodeURIComponent(id)}/password`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
      });
      state.passwordDrafts.delete(id);
      await refreshJob(id);
      ensurePolling();
    } catch (error) {
      if (errorElement) errorElement.textContent = error.message;
      toast(error.message);
      if (input) input.disabled = false;
    }
  }

  async function skipJob(id) {
    try {
      await api(`/api/jobs/${encodeURIComponent(id)}/skip`, { method: "POST" });
      state.passwordDrafts.delete(id);
      await refreshJob(id);
    } catch (error) {
      toast(error.message);
      await refreshJob(id, false);
    }
  }

  function showModal(id) {
    const modal = $(`#${id}`);
    if (!modal) return;
    state.returnFocus = document.activeElement;
    modal.classList.remove("hidden");
    modal.classList.add("flex");
    const close = $("[data-action='close-modal']", modal);
    close?.focus();
  }

  function closeModal(id) {
    const modal = $(`#${id}`);
    if (!modal || modal.classList.contains("hidden")) return;
    modal.classList.add("hidden");
    modal.classList.remove("flex");
    if (state.returnFocus instanceof HTMLElement && state.returnFocus.isConnected) state.returnFocus.focus();
  }

  function formatOcrExcerptForDisplay(text) {
    const lines = String(text).split(/\r\n|\n|\r/);
    const isBlank = (line) => line.trim() === "";
    const blankCount = lines.filter(isBlank).length;
    const hasAdjacentContentLines = lines.some(
      (line, index) => index > 0 && !isBlank(line) && !isBlank(lines[index - 1]),
    );

    if (lines.length && blankCount / lines.length > 0.4 && !hasAdjacentContentLines) {
      return lines.filter((line, index) => (
        !isBlank(line)
        || index === 0
        || index === lines.length - 1
        || isBlank(lines[index - 1])
        || isBlank(lines[index + 1])
      )).join("\n");
    }

    const formatted = [];
    for (let index = 0; index < lines.length;) {
      if (!isBlank(lines[index])) {
        formatted.push(lines[index]);
        index += 1;
        continue;
      }

      let end = index + 1;
      while (end < lines.length && isBlank(lines[end])) end += 1;
      const blankLineCount = end - index;
      const keepCount = blankLineCount >= 3 ? 1 : blankLineCount;
      formatted.push(...lines.slice(index, index + keepCount));
      index = end;
    }
    return formatted.join("\n");
  }

  function openPageDetails(pageNumber) {
    const job = selectedJob();
    const page = (Array.isArray(job?.pages) ? job.pages : []).find((item) => int(item.page) === pageNumber);
    if (!job || !page) return;
    const doc = outputFileForPage(job, pageNumber);
    const top = Array.isArray(page.image_top) ? page.image_top : [];
    const imageScore = top.find((item) => Array.isArray(item) && item[0] === page.label)
      || top.find((item) => Array.isArray(item))
      || null;
    const folderPath = doc?.file?.file
      ? String(doc.file.file)
      : doc?.file?.folder
        ? String(doc.file.folder)
        : "Output files are assigned after the job completes.";
    const matched = matchedTerms(page);
    const evidence = [
      page.reason ? String(page.reason) : "",
      matched.length ? `Matched evidence: ${matched.join("; ")}` : "",
      top.length ? `Image model top result: ${displayName(top[0][0])} ${(number(top[0][1]) * 100).toFixed(1)}%` : "",
    ].filter(Boolean).join("\n");
    const rawOcr = String(page.ocr_text || "");
    const excerpt = rawOcr.length > 5000 ? `${rawOcr.slice(0, 5000)}\n\n[Excerpt truncated]` : rawOcr;
    const documentText = doc
      ? `Logical Document #${doc.documentNumber} · Page ${doc.position} of ${doc.pageCount}`
      : "Logical document assignment is not available until output files are created.";

    $("#page-modal-title").textContent = displayName(page.label);
    $("#page-modal-subtitle").textContent = `${String(job.filename || "")} · ${documentText}`;
    $("#page-modal-number").textContent = `Page ${String(pageNumber).padStart(2, "0")}`;
    $("#page-modal-score").textContent = `${(number(page.evidence_score) * 100).toFixed(1)}%`;
    $("#page-modal-image-score").textContent = imageScore
      ? `${(number(imageScore[1]) * 100).toFixed(1)}%`
      : "Unavailable";
    $("#page-modal-status").innerHTML = `<span class="inline-flex rounded-full border px-2.5 py-1 text-[10px] font-semibold ${statusBadgeClasses(page.status)}">${esc(page.status || "Unknown")}</span>`;
    $("#page-modal-folder").textContent = folderPath;
    $("#page-modal-reason").textContent = evidence || "No reason or evidence details were returned.";
    $("#page-modal-ocr").textContent = formatOcrExcerptForDisplay(
      excerpt || "No OCR text was returned for this page.",
    );
    showModal("page-modal");
  }

  function openFolderStructure() {
    const job = selectedJob();
    $("#folder-modal-title").textContent = job ? `Output structure · ${job.filename}` : "Output structure";
    $("#folder-modal-path").textContent = job?.job_dir || "No completed job is selected.";
    const files = Array.isArray(job?.files) ? job.files : [];
    if (!job || !files.length) {
      $("#folder-tree").innerHTML = '<div class="rounded-xl border border-slate-800 bg-[#0e111b] p-4 text-sm text-slate-400">The selected job has no output files yet.</div>';
      showModal("folder-modal");
      return;
    }
    const grouped = new Map();
    files.forEach((file) => {
      const folder = String(file.folder || "unclassified");
      if (!grouped.has(folder)) grouped.set(folder, []);
      grouped.get(folder).push(file);
    });
    $("#folder-tree").innerHTML = [...grouped.entries()].map(([folder, entries]) => `
      <section class="rounded-xl border border-slate-800 bg-[#0e111b] p-3.5">
        <div class="flex items-center gap-2 text-sm font-bold text-orange-300"><span aria-hidden="true">▰</span>${esc(folder)}</div>
        ${entries.map((file) => `<div class="ml-5 mt-3 border-l border-slate-700 pl-3">
          <div class="break-all font-mono text-xs text-slate-200">${esc(file.file)}</div>
          <div class="mt-1 text-[11px] text-slate-400">Pages: ${Array.isArray(file.pages) ? file.pages.map((page) => int(page)).join(", ") : "—"}</div>
        </div>`).join("")}
      </section>`).join("");
    showModal("folder-modal");
  }

  async function openJsonReport() {
    const job = selectedJob();
    if (!job?.id || job.status !== "done") {
      toast("The JSON report is available after the job finishes.");
      return;
    }
    $("#json-modal-title").textContent = String(job.json_report || `${job.filename}.json`);
    $("#json-content").textContent = "Loading report…";
    $("#json-download").href = `/api/jobs/${encodeURIComponent(job.id)}/report`;
    $("#json-download").download = `${String(job.filename || "report").replace(/\.[^.]+$/, "")}.json`;
    showModal("json-modal");
    try {
      const report = await api(`/api/jobs/${encodeURIComponent(job.id)}/report`);
      $("#json-content").textContent = JSON.stringify(report, null, 2);
    } catch (error) {
      $("#json-content").textContent = `Could not load the JSON report: ${error.message}`;
      toast(error.message);
    }
  }

  function handleClick(event) {
    const action = event.target.closest("[data-action]");
    if (!action) return;
    const { action: name, jobId, queueId, label, page, modal, tab } = action.dataset;
    if (name === "tab") switchTab(tab);
    if (name === "scroll-stream") $("#stream-section").scrollIntoView({ behavior: "smooth", block: "start" });
    if (name === "browse") browseFolder();
    if (name === "start") startJobs();
    if (name === "select-job") selectJob(jobId);
    if (name === "remove-upload") {
      state.uploadQueue = state.uploadQueue.filter((entry) => String(entry.id) !== queueId);
      renderUploadQueue();
    }
    if (name === "filter-category") {
      state.categoryFilter = state.categoryFilter === label ? "ALL" : label;
      renderProgress();
    }
    if (name === "clear-filter") {
      state.categoryFilter = "ALL";
      renderProgress();
    }
    if (name === "enter-password") submitPassword(jobId);
    if (name === "skip-job") skipJob(jobId);
    if (name === "open-page") openPageDetails(int(page));
    if (name === "open-folders") openFolderStructure();
    if (name === "open-json") openJsonReport();
    if (name === "close-modal") closeModal(modal);
    if (name === "save-config") saveConfig();
    if (name === "reset-config") resetConfigForm();
  }

  function installFilePicker() {
    const input = $("#file-input");
    const dropzone = $("#dropzone");
    dropzone.addEventListener("click", (event) => {
      if (event.target === input || event.target.closest("button")) return;
      input.click();
    });
    $("#choose-files").addEventListener("click", () => input.click());
    input.addEventListener("change", () => addFiles(input.files));
    ["dragenter", "dragover"].forEach((name) => {
      dropzone.addEventListener(name, (event) => {
        event.preventDefault();
        dropzone.classList.add("over");
      });
    });
    ["dragleave", "drop"].forEach((name) => {
      dropzone.addEventListener(name, (event) => {
        event.preventDefault();
        dropzone.classList.remove("over");
      });
    });
    dropzone.addEventListener("drop", (event) => addFiles(event.dataTransfer.files));
  }

  function installEvents() {
    document.addEventListener("click", handleClick);
    $("#stream-search").addEventListener("input", (event) => {
      state.search = event.target.value;
      renderStream(selectedJob());
    });
    $("#status-filter").addEventListener("change", (event) => {
      state.statusFilter = event.target.value;
      renderStream(selectedJob());
    });
    $("#job-list").addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      const tab = event.target.closest("[data-action='select-job']");
      if (!tab) return;
      event.preventDefault();
      selectJob(tab.dataset.jobId);
    });
    $("#stream-body").addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      const row = event.target.closest("[data-action='open-page']");
      if (!row) return;
      event.preventDefault();
      openPageDetails(int(row.dataset.page));
    });
    $("#progress-card").addEventListener("input", (event) => {
      if (event.target.classList.contains("password-input")) {
        state.passwordDrafts.set(event.target.dataset.jobId, event.target.value);
      }
    });
    $("#progress-card").addEventListener("keydown", (event) => {
      if (event.key !== "Enter" || !event.target.classList.contains("password-input")) return;
      event.preventDefault();
      submitPassword(event.target.dataset.jobId);
    });
    $("#output-folder").addEventListener("input", updateStartButton);
    $("#IMAGE_WEIGHT").addEventListener("input", checkWeightSum);
    $("#OCR_WEIGHT").addEventListener("input", checkWeightSum);
    document.addEventListener("click", (event) => {
      const backdrop = event.target.closest(".modal-backdrop");
      if (backdrop && event.target === backdrop) closeModal(backdrop.id);
    });
    document.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      $$(".modal-backdrop:not([hidden])").forEach((modal) => closeModal(modal.id));
    });
    installFilePicker();
  }

  async function loadCategories() {
    try {
      state.categories = await api("/api/categories");
      $("#file-input").accept = acceptedExtensions().join(",");
      $("#accepted-formats").textContent = acceptedFormatsText();
    } catch (error) {
      $("#accepted-formats").textContent = `Could not load accepted formats: ${error.message}`;
      $("#accepted-formats").className = "text-rose-300";
      toast(error.message);
    }
    updateStartButton();
    if (state.selectedJobId) renderApp();
  }

  async function initialize() {
    installEvents();
    await Promise.all([loadCategories(), loadConfig(), loadLastFolder(), loadHealth(), loadJobs()]);
    setInterval(loadHealth, 8000);
  }

  initialize();
})();
