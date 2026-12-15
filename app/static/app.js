"use strict";

const byId = id => document.getElementById(id);
const deckSelect = byId("deck-select");
const pageInput = byId("page-input");
const filter = byId("doc-filter");
const strip = byId("filmstrip");
const viewport = byId("viewport");
const image = byId("main-slide-img");
const fallback = byId("fallback");
const notes = byId("notes-content");
const notesBody = byId("notes-body");
const notesPanel = byId("notes");
const resizeBar = byId("notes-resize");
const qaToggle = byId("qa-toggle");
const notice = byId("notice");
const narrow = matchMedia("(max-width: 780px)");
const decks = new Map();
let current;
let search = null;
const showingAnswer = () => search && !search.hidden;
let stripDeck = null;

function element(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

async function loadJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function chapterName(deck) {
  if (deck.chapter_order === 99) return "课程复习纲要";
  const prefix = `第${deck.chapter_order}章`;
  const title = (deck.title || deck.deck_name || "").replace(/\.pptx$/i, "")
    .split(/\s*(?:\(\d{4}-| - 副本)/)[0].replace(/^第\s*\d+\s*章\s*[:：]?\s*/, "").trim();
  return title ? `${prefix}：${title}` : prefix;
}

function slideTitle(slide) {
  return slide.title || slide.section_title || `幻灯片 ${slide.slide_no}`;
}

function stripMessage(message, retry) {
  stripDeck = null;
  const row = element("div", "empty", message);
  if (retry) {
    const button = element("button", "retry", "重试");
    button.onclick = retry;
    row.append(button);
  }
  strip.replaceChildren(row);
}

function thumbnail(slide, index, tags) {
  const {chapter_order: order, slide_no: page} = slide;
  const title = slideTitle(slide);
  const button = element("button", "thumb");
  button.id = `slide-${order}-${page}`;
  button.title = title;
  button.append(element("span", "thumb-number", String(tags ? index + 1 : page)));

  if (tags) {
    const chapter = order === 99 ? "课程复习" : `第${order}章`;
    button.append(element("span", "match-ref", `[${chapter} P.${page}]`));
  }

  const frame = element("span", "thumb-frame");
  const img = element("img");
  img.alt = "";
  img.loading = "lazy";
  img.onerror = () => frame.replaceChildren(element("span", "missing", title));
  img.src = `/api/slide-thumb/${order}/${page}`;
  frame.append(img);
  button.append(frame);
  if (tags?.length) {
    const row = element("span", "match-tags");
    for (const tag of tags) row.append(element("span", "", tag));
    button.append(row);
  } else {
    button.append(element("span", "thumb-title", title));
  }
  button.onclick = () => {
    showSlide(order, page);
    if (narrow.matches) toggleStrip(false);
  };
  return button;
}

function highlightSlide() {
  strip.querySelector("[aria-current]")?.removeAttribute("aria-current");
  const active = byId(`slide-${current.deck.chapter_order}-${current.page}`);
  if (!active) return;
  active.setAttribute("aria-current", "page");
  if (showingAnswer() && search.hits.length) {
    search.index = search.hits.findIndex(({slide}) =>
      slide.chapter_order === current.deck.chapter_order && slide.slide_no === current.page);
  }
  active.scrollIntoView({block: "nearest"});
}

function browseStrip(deck) {
  if (stripDeck === deck) return;
  byId("strip-heading").textContent = "幻灯片目录";
  byId("back").hidden = true;
  byId("deck-count").textContent = `${deck.slide_count} 张`;
  if (!deck.slides) {
    stripMessage("正在打开课件…");
    return;
  }
  stripDeck = deck;
  strip.replaceChildren(...deck.slides.map(slide => thumbnail(slide)));
}

function renderHits(hits) {
  search.hits = hits;
  if (search.hidden) return;
  stripDeck = null;
  byId("back").hidden = false;
  byId("deck-count").textContent = "";
  byId("strip-heading").textContent = `匹配幻灯片 (${hits.length})`;
  if (!hits.length) {
    stripMessage("没有匹配的幻灯片");
    return;
  }
  strip.replaceChildren(...hits.map(({slide, matched_queries}, i) => thumbnail(slide, i, matched_queries || [])));
  // A second, reranked hits event must never steal a manually chosen page.
  if (!search.navigated) {
    const first = hits[0].slide;
    showSlide(first.chapter_order, first.slide_no, false);
  } else {
    search.index = Math.min(search.index, hits.length - 1);
    highlightSlide();
  }
}

function renderFallback() {
  const slide = current.slide;
  const heading = element("h2", "", slide ? slideTitle(slide) : byId("caption").textContent);
  const list = element("ul");
  for (const line of (slide?.body_text || slide?.ocr_text || "").split(/\r?\n/)) {
    if (line.trim()) list.append(element("li", "", line.trim()));
  }
  fallback.replaceChildren(heading, list.childElementCount ? list : element("p", "muted", "暂无幻灯片图像"));
}

image.onload = () => {
  fallback.hidden = true;
  image.hidden = false;
};
image.onerror = () => {
  image.hidden = true;
  renderFallback();
  fallback.hidden = false;
};

function renderDetails() {
  const {deck, page, slide} = current;
  image.alt = slide ? slideTitle(slide) : `${deck.name} P.${page}`;
  if (!fallback.hidden) renderFallback();
  if (!showingAnswer()) {
    browseStrip(deck);
    const text = slide?.notes_text?.trim();
    byId("speaker-content").replaceChildren(element("p", text ? "" : "muted",
      text || (slide ? "当前幻灯片无讲者备注" : "")));
    byId("notes-body").scrollTop = 0;
  }
  highlightSlide();
}

async function loadDeck(deck) {
  // Share the in-flight request across rapid steps, including citation jumps.
  if (deck.loading) return;
  deck.loading = true;
  try {
    const data = await loadJSON(`/api/chapters/${deck.chapter_order}`);
    deck.slides = data.slides;
    if (current.deck === deck) {
      current.slide = deck.slides[current.page - 1];
      renderDetails();
    }
  } catch {
    if (current.deck === deck && !showingAnswer()) stripMessage("课件目录加载失败。", () => loadDeck(deck));
  } finally {
    deck.loading = false;
  }
}

function showSlide(order, page, manual = true) {
  const deck = decks.get(order);
  if (!deck || !Number.isInteger(page) || page < 1 || page > deck.slide_count) return;
  if (showingAnswer() && manual) search.navigated = true;
  const hit = search?.hits.find(h => h.slide.chapter_order === order && h.slide.slide_no === page);
  current = {deck, page, slide: deck.slides?.[page - 1] || hit?.slide};
  deckSelect.value = String(order);
  deckSelect.title = deck.name;
  pageInput.value = String(page);
  byId("page-count").textContent = deck.slide_count;
  byId("prev").disabled = page === 1;
  byId("next").disabled = page === deck.slide_count;
  byId("caption").textContent = `${deck.name} · P.${page}`;

  // Issue the full image request immediately, even on an uncached chapter.
  const src = `/api/slide-image/${order}/${page}`;
  if (image.getAttribute("src") !== src || !fallback.hidden) {
    // Keep the last frame on screen until the browser swaps in the new one.
    fallback.hidden = true;
    image.src = src;
    viewport.scrollTo(0, 0);
    fallback.scrollTop = 0;
  }
  renderDetails();
  if (!deck.slides) loadDeck(deck);
}

function step(amount) {
  showSlide(current.deck.chapter_order, current.page + amount);
}

function selectMatch(index) {
  const hit = search.hits[index];
  if (hit) showSlide(hit.slide.chapter_order, hit.slide.slide_no);
}

async function loadChapters() {
  try {
    const {chapters} = await loadJSON("/api/chapters");
    const rank = deck => deck.chapter_order === 99 ? -1 : deck.chapter_order;
    chapters.sort((a, b) => rank(a) - rank(b));
    if (!chapters.length) return stripMessage("暂无已索引的课件。", loadChapters);
    deckSelect.replaceChildren();
    for (const deck of chapters) {
      deck.name = chapterName(deck);
      decks.set(deck.chapter_order, deck);
      deckSelect.add(new Option(deck.name, deck.chapter_order));
    }
    deckSelect.disabled = pageInput.disabled = filter.disabled = false;
    showSlide(chapters[0].chapter_order, 1);
  } catch {
    toggleStrip(true);
    stripMessage("课件列表加载失败。", loadChapters);
  }
}

// Treat both slide text and answer fragments as untrusted text. A reference
// can point anywhere in the course, even if that page was never a top hit.
function citation(label) {
  const [, order, page] = label.match(/(?:第\s*(\d+)\s*章|课程复习(?:纲要)?)\s*P\.?\s*(\d+)/i);
  const chapter = Number(order ?? 99);
  const button = element("button", "citation", label);
  button.disabled = !decks.has(chapter) || Number(page) < 1 || Number(page) > decks.get(chapter).slide_count;
  if (search?.context && !search.context.has(`${chapter}/${Number(page)}`)) {
    button.classList.add("unverified");
    button.title = "本次输入未包含此页，请点击核对原文";
    button.append(" 待核对");
  }
  button.onclick = () => showSlide(chapter, Number(page));
  return button;
}

const cite = /\[\s*(?:第\s*\d+\s*章|课程复习(?:纲要)?)\s*P\.?\s*\d+\s*\]/i;

function markdownInline(parent, line, citationsOnly = false) {
  const formatting = citationsOnly ? "" : "\\*\\*.+?\\*\\*|`[^`]+`|";
  const tokens = new RegExp(formatting + cite.source, "gi");
  let cursor = 0;
  for (const match of line.matchAll(tokens)) {
    parent.append(line.slice(cursor, match.index));
    const token = match[0];
    if (token.startsWith("**")) {
      const strong = element("strong");
      markdownInline(strong, token.slice(2, -2));
      parent.append(strong);
    } else if (token.startsWith("`")) {
      const code = token.slice(1, -1);
      if (cite.test(code)) markdownInline(parent, code, true);
      else parent.append(element("code", "", code));
    } else {
      parent.append(citation(token));
    }
    cursor = match.index + token.length;
  }
  parent.append(line.slice(cursor));
}

function cells(line) {
  return line.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map(value => value.trim());
}

function tableRow(line, header) {
  const row = element("tr");
  for (const value of cells(line)) {
    const cell = element(header ? "th" : "td");
    markdownInline(cell, value.replaceAll("\\|", "|").replace(/<br\s*\/?>/gi, "\n"));
    row.append(cell);
  }
  return row;
}

function answerBlocks(text) {
  const fragment = document.createDocumentFragment();
  const lines = text.split(/\r?\n/);
  const stack = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    if (line.includes("|") && lines[i + 1]?.includes("|") &&
        cells(lines[i + 1]).every(cell => /^:?-{3,}:?$/.test(cell))) {
      stack.length = 0;
      const wrapper = element("div", "table-wrap");
      const table = element("table");
      table.append(tableRow(line, true));
      i++;
      while (lines[i + 1]?.includes("|")) table.append(tableRow(lines[++i], false));
      wrapper.append(table);
      fragment.append(wrapper);
      continue;
    }

    const bullet = line.match(/^(?:[-*+•▪]|(\d+)[.)、])\s+/);
    if (!bullet) {
      stack.length = 0;
      const heading = line.match(/^#{1,6}\s+/);
      const block = element(heading ? "h3" : "p");
      markdownInline(block, heading ? line.slice(heading[0].length) : line);
      fragment.append(block);
      continue;
    }

    const indent = lines[i].search(/\S/);
    const tag = bullet[1] ? "ol" : "ul";
    while (stack.length && stack.at(-1).indent > indent) stack.pop();
    if (stack.at(-1)?.indent === indent && stack.at(-1).tag !== tag) stack.pop();
    if (stack.at(-1)?.indent !== indent) {
      const list = element(tag);
      if (tag === "ol") list.start = Number(bullet[1]);
      (stack.at(-1)?.list.lastElementChild ?? fragment).append(list);
      stack.push({ indent, tag, list });
    }
    const item = element("li");
    markdownInline(item, line.slice(bullet[0].length));
    stack.at(-1).list.append(item);
  }
  return fragment;
}

// Decode bytes incrementally. UTF-8 characters, CRLF pairs and event boundaries
// can all be split across network reads, including between two hits updates.
async function* readEvents(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += done ? "\n\n" : value;
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop();
      for (const frame of frames) {
        const lines = frame.split(/\r?\n/);
        const type = lines.find(line => line.startsWith("event:"))?.slice(6).trim();
        const data = lines.filter(line => line.startsWith("data:"))
          .map(line => line.replace(/^data: ?/, "")).join("\n");
        if (type && data) yield { type, payload: JSON.parse(data) };
      }
      if (done) return;
    }
  } finally {
    reader.cancel().catch(() => {}); // The request may already have been aborted.
  }
}

// A model selection belongs to this tab. The actual answer can be different
// after failover, and a speed test never changes either one.
const selectionKey = "lecture.preferredModel";
let preferredModel = sessionStorage.getItem(selectionKey) || "";
let models = [];
let probing = "";
let statusVersion = 0;
const localOnly = () => preferredModel.startsWith("local:");
const scopeTitles = {online: "付费模型", company: "公司内网", local: "本机离线"};
function modelName(m) {
  if (m.local) return `仅本机 · ${m.name}`;
  return m.scope === "company" ? `公司内网 · ${m.name}` : m.name;
}
const duration = ms => ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(2)} s`;

function updateSelection() {
  const selected = models.find(m => m.id === preferredModel);
  const label = selected ? modelName(selected) : !preferredModel ? "自动选择"
    : localOnly() ? "仅本机（不可用）" : "所选模型不可用";
  byId("status-text").textContent = label;
  byId("status").title = `当前选择 · ${label}，点击切换模型或测速`;
  const hints = {
    company: "本机检索，内网节点自动切换。全部不可用时由本机答题。",
    local: "仅在本机检索和答题，已关闭联网测速。",
    online: "同一模型自动切换渠道，均不可用时尝试本机。",
  };
  byId("route-hint").textContent = hints[selected?.scope] || (preferredModel
    ? "当前模型不可用，请重新选择。" : "同一模型优先切换渠道，再按配置顺序尝试其他模型。");
  for (const button of byId("route-data").querySelectorAll("button")) {
    button.disabled = Boolean(probing) || (localOnly() && !button.value.startsWith("local:"));
    button.textContent = probing === button.value ? "测速中" : "测速";
  }
}

function renderModels() {
  const list = byId("route-data");
  const focused = list.contains(document.activeElement) ? document.activeElement : null;
  const choices = [{id: "", name: "自动选择"}];
  for (const scope of Object.keys(scopeTitles)) {
    choices.push(...models.filter(model => model.scope === scope));
  }
  if (!choices.some(m => m.id === preferredModel)) {
    choices.push({id: preferredModel, local: localOnly(), name: "所选模型暂不可用", missing: true});
  }
  list.replaceChildren();
  let lastScope;
  for (const model of choices) {
    if (model.scope && lastScope !== model.scope) {
      list.append(element("h3", "scope-heading", scopeTitles[model.scope]));
      lastScope = model.scope;
    }
    const row = element("div", "route-row");
    const label = element("label");
    const radio = element("input");
    radio.type = "radio";
    radio.name = "answer-model";
    radio.value = model.id;
    radio.checked = preferredModel === model.id;
    radio.disabled = Boolean(model.missing);
    radio.onchange = () => {
      preferredModel = radio.value;
      sessionStorage.setItem(selectionKey, preferredModel);
      updateSelection();
    };
    const name = element("span", "model-name", model.name);
    label.append(radio, name);
    if (model.scope === "company") {
      name.append(element("small", "replicas", ` · ${model.count} 个节点`));
    }
    row.append(label);
    if (model.id && !model.missing) {
      const sample = model.sample;
      const speed = element("span", "model-speed", "未实测");
      if (sample) {
        const time = new Date(sample.measured_at * 1000).toLocaleTimeString("zh-CN", {hour12: false});
        const parts = [sample.source === "probe" ? "测速" : "答题", time];
        if (sample.ttft_ms != null) parts.push(`首字 ${duration(sample.ttft_ms)}`);
        parts.push(`共 ${duration(sample.total_ms)}`);
        if (sample.ok) {
          speed.textContent = `${sample.chars_per_sec.toFixed(1)} 字/秒`;
          speed.classList.add("measured");
          if (sample.tokens_per_sec != null) parts.push(`${sample.tokens_per_sec.toFixed(1)} token/s`);
        } else {
          speed.textContent = sample.error;
          speed.classList.add("failed");
        }
        row.append(element("small", "measurement", parts.join(" · ")));
      }
      if (!model.available) speed.append(" · 冷却中");
      const button = element("button", "probe");
      button.type = "button";
      button.value = model.id;
      button.setAttribute("aria-label", `测速 ${modelName(model)}`);
      button.onclick = () => probeModel(model.id);
      row.append(speed, button);
    }
    list.append(row);
    if (focused && focused.value === model.id) row.querySelector(focused.tagName)?.focus({preventScroll: true});
  }
  updateSelection();
}

async function loadRoutes() {
  const version = ++statusVersion;
  try {
    const data = await loadJSON("/api/models/status");
    if (version !== statusVersion) return;
    models = data.models;
    // Keep an existing selection when upgrading the former online DeepSeek-Local entry.
    const companyId = preferredModel.replace(/^online:/, "company:");
    if (!models.some(m => m.id === preferredModel) && models.some(m => m.id === companyId)) {
      preferredModel = companyId;
      sessionStorage.setItem(selectionKey, companyId);
    }
    byId("route-error").textContent = "";
    renderModels();
  } catch {
    if (version === statusVersion) byId("route-error").textContent = "无法刷新模型状态，请重新打开面板。";
  }
}

async function probeModel(id) {
  if (probing || (localOnly() && !id.startsWith("local:"))) return;
  probing = id;
  byId("route-error").textContent = "";
  updateSelection();
  try {
    const response = await fetch("/api/models/probe", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({model_id: id, offline: localOnly()}),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "测速失败，请重试。");
    recordSample(data);
  } catch (error) {
    byId("route-error").textContent = error.message || "测速连接中断，请重试。";
  } finally {
    probing = "";
    updateSelection();
  }
}

function recordSample({model_id, sample}) {
  const model = models.find(m => m.id === model_id);
  if (model && sample && (!model.sample || sample.measured_at >= model.sample.measured_at)) {
    ++statusVersion;
    model.sample = sample;
    renderModels();
  }
}

function showRoute(data) {
  const name = data.local ? `本机 · ${data.model_name}` : modelName({name: data.model_name, scope: data.scope});
  const parts = [name, `首字 ${duration(data.ttft_ms)}`];
  if (data.sample?.ok) parts.push(`${data.sample.chars_per_sec.toFixed(1)} 字/秒`);
  if (data.partial) parts.push("未完成");
  byId("last-route").textContent = "本次答题 · " + parts.join(" · ");
  byId("note-label").textContent = [search.kind, ...parts].join(" · ");
}

function toggleRouting(open) {
  byId("status").setAttribute("aria-expanded", String(open));
  byId("routing").hidden = !open;
  if (open) loadRoutes();
}

function toggleStrip(open) {
  byId("menu").setAttribute("aria-expanded", String(open));
  byId("sidebar").hidden = !open;
  byId("curtain").hidden = !(open && narrow.matches);
  if (open && current) highlightSlide();
}

// The split is measured against the workspace, leaving room for the slide.
let savedHeight = Number(localStorage.getItem("lecture.notesHeight")) || null;
let drag = null;
function sizeNotes(height = savedHeight) {
  const total = notesPanel.parentElement.clientHeight;
  const max = Math.max(55, Math.floor(total * 0.78));
  const min = Math.min(94, max);
  const px = Math.min(max, Math.max(min, Math.round(height ?? Math.min(230, total * 0.45))));
  notesPanel.style.setProperty("--notes-height", `${px}px`);
  resizeBar.setAttribute("aria-valuemin", min);
  resizeBar.setAttribute("aria-valuemax", max);
  resizeBar.setAttribute("aria-valuenow", px);
  resizeBar.setAttribute("aria-valuetext", `${px} 像素`);
  return px;
}

function saveHeight(height) {
  savedHeight = sizeNotes(height);
  localStorage.setItem("lecture.notesHeight", savedHeight);
}

function resetHeight() {
  savedHeight = null;
  localStorage.removeItem("lecture.notesHeight");
  sizeNotes();
}

function setNotes(open, remember = true) {
  notesPanel.classList.toggle("collapsed", !open);
  byId("notes-toggle").setAttribute("aria-expanded", String(open));
  resizeBar.hidden = notesBody.hidden = !open;
  if (remember) localStorage.setItem("lecture.notesOpen", String(open));
}

resizeBar.onpointerdown = event => {
  if (event.button !== 0 || drag) return;
  drag = {id: event.pointerId, y: event.clientY, height: notesPanel.offsetHeight};
  resizeBar.setPointerCapture(event.pointerId);
  resizeBar.classList.add("dragging");
};
resizeBar.onpointermove = event => {
  if (drag?.id === event.pointerId) sizeNotes(drag.height + drag.y - event.clientY);
};
resizeBar.onpointerup = event => {
  if (drag?.id !== event.pointerId) return;
  saveHeight(drag.height + drag.y - event.clientY);
  resizeBar.releasePointerCapture(event.pointerId);
};
resizeBar.onlostpointercapture = () => {
  drag = null;
  resizeBar.classList.remove("dragging");
  sizeNotes();
};
resizeBar.ondblclick = resetHeight;
resizeBar.onkeydown = event => {
  const step = event.shiftKey ? 48 : 16;
  const heights = {ArrowUp: notesPanel.offsetHeight + step, ArrowDown: notesPanel.offsetHeight - step,
    Home: 0, End: Infinity};
  if (event.key === "Enter") resetHeight();
  else if (Object.hasOwn(heights, event.key)) saveHeight(heights[event.key]);
  else return;
  event.preventDefault();
  event.stopPropagation();
};
new ResizeObserver(() => sizeNotes()).observe(notesPanel.parentElement);

// Original notes and the streamed answer have separate DOM and lifetimes.
function showQuestionUI() {
  const active = Boolean(showingAnswer());
  byId("speaker-content").hidden = active;
  byId("answer-body").hidden = !active;
  byId("notes-title").textContent = active ? "答题结果" : "讲者备注";
  byId("note-label").hidden = byId("last-route").hidden = !active;
  qaToggle.hidden = !search;
  qaToggle.setAttribute("aria-expanded", String(active));
  qaToggle.querySelector("span").textContent = active ? "隐藏问答" : "恢复问答";
  byId("clear").hidden = !filter.value && !active;
}

function toggleQuestion() {
  if (!search) return;
  toggleRouting(false);
  filter.blur();
  if (search.hidden) {
    search.hidden = false;
    filter.value = search.draft;
    showQuestionUI();
    setNotes(search.wasOpen, false);
    if (search.hits.length || search.finished) renderHits(search.hits);
    else {
      byId("strip-heading").textContent = "匹配幻灯片 (0)";
      byId("deck-count").textContent = "";
      byId("back").hidden = false;
      stripMessage("正在查找…");
    }
    if (search.anchor) showSlide(search.anchor.chapter, search.anchor.page, false);
    notesBody.scrollTop = search.scroll;
    toggleStrip(search.stripOpen);
    return;
  }
  // Leave the network stream running in the answer container. While browsing,
  // delayed hit updates must not replace the current slide or its notes.
  Object.assign(search, {
    hidden: true, draft: filter.value, wasOpen: !notesBody.hidden,
    scroll: notesBody.scrollTop, stripOpen: !byId("sidebar").hidden,
    anchor: search.navigated || search.hits.length
      ? {chapter: current.deck.chapter_order, page: current.page} : null,
  });
  filter.value = "";
  showQuestionUI();
  setNotes(false, false);
  if (narrow.matches) toggleStrip(false);
  renderDetails();
}

function toggleZoom() {
  const zoomed = viewport.classList.toggle("zoomed");
  byId("zoom").setAttribute("aria-pressed", String(zoomed));
  byId("zoom").querySelector("span").textContent = zoomed ? "适应窗口 (Z)" : "放大 (Z)";
  viewport.scrollTo(0, 0);
}

function endSearch() {
  filter.value = "";
  filter.blur();
  byId("clear").hidden = true;
  toggleRouting(false);
  if (narrow.matches) toggleStrip(false);
  if (!search) return;
  search.controller.abort();
  search = null;
  showQuestionUI();
  notes.replaceChildren();
  notice.textContent = "";
  byId("note-label").textContent = "";
  byId("last-route").textContent = "";
  showSlide(current.deck.chapter_order, current.page);
}

async function startSearch(query) {
  search?.controller.abort();
  search = {controller: new AbortController(), hits: [], index: 0, navigated: false};
  const {signal} = search.controller;
  filter.blur();
  toggleRouting(false);
  toggleStrip(!narrow.matches);
  byId("deck-count").textContent = "";
  byId("strip-heading").textContent = "匹配幻灯片 (0)";
  byId("back").hidden = false;
  byId("clear").hidden = false;
  stripMessage("正在查找…");
  showQuestionUI();
  notes.replaceChildren();
  byId("notes-body").scrollTop = 0;
  notice.textContent = "";
  byId("note-label").textContent = "";
  byId("last-route").textContent = "正在等待模型回复…";

  let markdown = "";
  let frame;
  let route = {};
  function paintAnswer() {
    frame = null;
    if (signal.aborted) return;
    // A delta between pointerdown and click must not detach the pressed chip.
    if (notes.querySelector(".citation:active")) {
      frame = requestAnimationFrame(paintAnswer);
      return;
    }
    const next = answerBlocks(markdown);
    // Leave completed blocks in place while the last paragraph streams in.
    let i = 0;
    while (next.firstChild && notes.children[i]?.isEqualNode(next.firstChild)) {
      next.firstChild.remove();
      i++;
    }
    while (notes.children.length > i) notes.lastChild.remove();
    notes.append(next);
  }

  function fail(message) {
    byId("last-route").textContent = "本次答题未完成";
    if (!byId("routing").hidden) loadRoutes();
    if (!search.hidden && !search.hits.length) stripMessage("没有匹配的幻灯片");
    notice.textContent = message;
  }

  try {
    const response = await fetch("/api/query/stream", {
      method: "POST",
      headers: {"Content-Type": "application/json", Accept: "text/event-stream"},
      body: JSON.stringify({
        query,
        preferred_model: preferredModel || null,
        offline: localOnly(),
      }),
      signal,
    });
    if (response.status === 400) {
      const data = await response.json();
      if (!signal.aborted) fail(data.detail);
      return;
    }
    if (!response.ok || !response.body) throw new Error();
    for await (const {type, payload} of readEvents(response.body)) {
      if (signal.aborted) return;
      switch (type) {
        case "meta":
          search.kind = payload.question_type_label || "";
          byId("note-label").textContent = search.kind;
          break;
        case "hits":
          renderHits(payload.hits);
          break;
        case "model":
          route = payload;
          if (payload.context_slides) {
            search.context = new Set(payload.context_slides.map(s => `${s.chapter_order}/${s.slide_no}`));
          }
          showRoute(route);
          break;
        case "delta":
          markdown += payload.text;
          if (frame == null) frame = requestAnimationFrame(paintAnswer);
          break;
        case "done":
          showRoute({...route, ...payload});
          recordSample(payload);
          if (!byId("routing").hidden) loadRoutes();
          if (payload.partial) {
            notice.textContent = "内容不完整，请参阅幻灯片原文。";
          } else if (route.context_slides?.length && !cite.test(markdown)) {
            notice.textContent = "回答未标注出处。本次提供的课件页 ";
            for (const s of route.context_slides) {
              const chapter = s.chapter_order === 99 ? "课程复习" : `第${s.chapter_order}章`;
              notice.append(citation(`[${chapter} P.${s.slide_no}]`));
            }
          }
          return;
        case "error":
          fail(payload.message || "备注暂不可用。");
          return;
      }
    }
    throw new Error("Incomplete stream");
  } catch {
    if (!signal.aborted) fail("查找连接中断，请重新提交。");
  } finally {
    if (!signal.aborted) search.finished = true;
    if (frame != null) {
      cancelAnimationFrame(frame);
      paintAnswer();
    }
  }
}

byId("prev").onclick = () => step(-1);
byId("next").onclick = () => step(1);
pageInput.onfocus = () => pageInput.select();
pageInput.onblur = () => { pageInput.value = String(current.page); };
byId("stepper").onsubmit = event => {
  event.preventDefault();
  showSlide(current.deck.chapter_order, Number(pageInput.value));
  pageInput.blur();
};
deckSelect.onchange = () => {
  const order = Number(deckSelect.value);
  deckSelect.blur();
  if (!search?.hidden) endSearch();
  showSlide(order, 1);
};
byId("zoom").onclick = toggleZoom;
qaToggle.onclick = toggleQuestion;
byId("notes-toggle").onclick = () => setNotes(notesBody.hidden);
byId("menu").onclick = () => toggleStrip(byId("sidebar").hidden);
byId("curtain").onclick = () => toggleStrip(false);
byId("clear").onclick = byId("back").onclick = endSearch;
byId("status").onclick = () => toggleRouting(byId("routing").hidden);

// A click on a slide or button can leave it focused. Keep Tab available
// there, but let keyboard users tab through controls without getting stuck.
let pointerFocus = null;
document.addEventListener("focusout", () => { pointerFocus = null; });
document.addEventListener("click", event => {
  if (event.target.closest("#routing, #status")) return;
  toggleRouting(false);
  pointerFocus = event.detail && event.target.closest("button, #viewport, #notes-body")
    ? document.activeElement : null;
});

filter.addEventListener("paste", event => {
  const pasted = event.clipboardData?.getData("text");
  if (pasted && /[\r\n]/.test(pasted)) {
    event.preventDefault();
    const normalized = pasted.replace(/\s*[\r\n]+\s*/g, "  ").trim();
    filter.setRangeText(normalized, filter.selectionStart, filter.selectionEnd, "end");
    byId("clear").hidden = !filter.value && !showingAnswer();
  }
});
filter.oninput = () => { byId("clear").hidden = !filter.value && !showingAnswer(); };
byId("search").onsubmit = event => {
  event.preventDefault();
  const query = filter.value.trim();
  if (query && current) startSearch(query);
  else endSearch();
};

document.addEventListener("keydown", event => {
  if (event.isComposing || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key === "Escape") {
    event.preventDefault();
    if (!byId("routing").hidden) {
      toggleRouting(false);
      byId("status").focus();
      return;
    }
    document.activeElement.blur();
    endSearch();
    return;
  }
  if (!current || event.target.closest("input, textarea, select, [contenteditable]")) return;
  switch (event.key.toLowerCase()) {
    case "/":
      filter.focus();
      filter.select();
      break;
    case "arrowleft":
    case "pageup":
      step(-1);
      break;
    case "arrowright":
    case "pagedown":
      step(1);
      break;
    case "arrowup":
    case "arrowdown": {
      const amount = event.key === "ArrowUp" ? -1 : 1;
      if (showingAnswer()) selectMatch(search.index + amount);
      else step(amount);
      break;
    }
    case "tab":
      if (!search || event.shiftKey || !byId("routing").hidden) return;
      if (event.target !== document.body && event.target !== pointerFocus) return;
      if (!event.repeat) toggleQuestion();
      break;
    case "n":
      if (!event.repeat) setNotes(notesBody.hidden);
      break;
    case "z":
      toggleZoom();
      break;
    default:
      if (!showingAnswer() || !/^[1-9]$/.test(event.key)) return;
      selectMatch(Number(event.key) - 1);
  }
  event.preventDefault();
});

narrow.addEventListener("change", () => toggleStrip(!narrow.matches));
toggleStrip(!narrow.matches);
sizeNotes();
setNotes(localStorage.getItem("lecture.notesOpen") !== "false", false);
showQuestionUI();
updateSelection();
loadRoutes();
loadChapters();
