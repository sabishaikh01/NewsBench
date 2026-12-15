import { startGlobe } from "./globe.js";

const $ = (id) => document.getElementById(id);
const categories = [
  {
    label: "World",
    id: "world",
    text: "The United Nations held an emergency meeting in Geneva as world leaders called for a new peace agreement between the two nations.",
  },
  { label: "Sports", id: "sports", text: "India defeated Australia to win the cricket World Cup." },
  {
    label: "Business",
    id: "business",
    text: "Global shares rose on Monday after the central bank announced a cut in interest rates, boosting investor confidence.",
  },
  {
    label: "Sci/Tech",
    id: "tech",
    text: "A new generation of AI-powered chips is expected to bring faster processing to smartphones and laptops while reducing energy use.",
  },
];
const singleLimit = 4096;
const batchLimit = 32;
const topics = new Map(categories.map((item) => [item.label, item]));
const motion = matchMedia("(prefers-reduced-motion: reduce)");
const narrow = matchMedia("(max-width: 767px)");
const drafts = {
  single: { text: categories[3].text, result: null, index: 0 },
  batch: { text: "", result: null, index: 0 },
};
const records = [];
let mode = "single";
let checking = false;
let pending = null;
let animation = 0;
let toastTimer;

function element(type, className, content) {
  const node = document.createElement(type);
  if (className) node.className = className;
  if (content != null) node.textContent = content;
  return node;
}

function icon(id) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  svg.classList.add("ic");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "/assets/icons.svg#" + id);
  svg.append(use);
  return svg;
}

function toast(value) {
  clearTimeout(toastTimer);
  $("toast").textContent = value;
  $("toast").hidden = false;
  toastTimer = setTimeout(() => {
    $("toast").hidden = true;
  }, 2600);
}

function animate(node) {
  if (!motion.matches)
    node.animate(
      [
        { opacity: 0.3, transform: "translateY(5px)" },
        { opacity: 1, transform: "translateY(0)" },
      ],
      { duration: 300, easing: "ease-out" },
    );
}

function applyTheme() {
  const dark = document.documentElement.dataset.theme === "dark";
  $("theme").replaceChildren(icon(dark ? "sun" : "moon"));
  $("theme").title = "Switch to " + (dark ? "light" : "dark") + " mode";
  $("theme").setAttribute("aria-label", $("theme").title);
  document.querySelector('meta[name="theme-color"]').content = dark ? "#101526" : "#f6f8fc";
}
$("theme").onclick = () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem("newsbench-theme", theme);
  } catch {
    /* Optional setting */
  }
  applyTheme();
};

function popover(trigger, panel) {
  function set(value) {
    $(trigger).setAttribute("aria-expanded", String(value));
    $(panel).hidden = !value;
  }
  $(trigger).onclick = () => set($(panel).hidden);
  document.addEventListener("click", (e) => {
    if (!$(panel).contains(e.target) && !$(trigger).contains(e.target)) set(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$(panel).hidden) {
      set(false);
      $(trigger).focus();
    }
  });
}
popover("status", "server-details");
popover("explain", "tips");

function health(ok, version) {
  $("status").dataset.state = ok ? "online" : "offline";
  $("status-label").textContent = ok ? "Model online" : "Offline";
  $("health-message").textContent = ok
    ? "Ready to classify articles. Active version"
    : "Cannot reach the model. Check the server and try again.";
  $("version").textContent = ok ? version : "";
}
async function checkHealth() {
  if (checking) return;
  checking = true;
  $("refresh").disabled = true;
  $("refresh").querySelector("svg").classList.add("spin");
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 4500);
  try {
    const response = await fetch("/health", { signal: controller.signal, cache: "no-store" });
    const body = await response.json();
    health(response.ok && body.status === "ok", body.version);
  } catch {
    health(false);
  } finally {
    clearTimeout(timeout);
    checking = false;
    $("refresh").disabled = false;
    $("refresh").querySelector("svg").classList.remove("spin");
  }
}
$("refresh").onclick = checkHealth;
window.addEventListener("online", checkHealth);
window.addEventListener("offline", () => health(false));
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) checkHealth();
});
setInterval(() => {
  if (!document.hidden) checkHealth();
}, 45000);

function percent(value) {
  if (value > 0 && value < 0.001) return "<0.1%";
  if (value < 1 && value > 0.9995) return ">99.9%";
  return (100 * value).toFixed(1) + "%";
}
function percentageRows(pred) {
  const ranked = categories
    .slice()
    .sort((a, b) => pred.probabilities[b.label] - pred.probabilities[a.label]);
  const bars = [];
  $("probabilities").replaceChildren(
    ...ranked.map((item) => {
      const fraction = pred.probabilities[item.label];
      const row = element("li");
      row.dataset.topic = item.id;
      const text = element("span");
      text.append(icon(item.id), item.label);
      const line = element("span", "bar");
      line.setAttribute("aria-hidden", "true");
      const fill = element("b");
      line.append(fill);
      bars.push({ fill, fraction });
      row.append(text, line, element("strong", "", percent(fraction)));
      return row;
    }),
  );
  return bars;
}
function displayPrediction(pred) {
  cancelAnimationFrame(animation);
  $("waiting").hidden = true;
  $("result").hidden = false;
  $("copy").disabled = false;
  const item = topics.get(pred.label);
  $("result").dataset.topic = item.id;
  $("topic-icon").replaceChildren(icon(item.id));
  $("topic").textContent = pred.label;
  const draft = drafts[mode];
  $("topic-label").textContent =
    mode === "batch"
      ? "Article " + (draft.index + 1) + " of " + draft.result.texts.length
      : "Predicted topic";
  const bars = percentageRows(pred);
  const ring = document.querySelector(".progress");
  animate(document.querySelector(".topic"));
  const started = performance.now();
  function draw(now) {
    const ratio = motion.matches ? 1 : Math.max(0, Math.min(1, (now - started) / 710));
    const eased = 1 - Math.pow(1 - ratio, 3);
    ring.setAttribute("stroke-dashoffset", String(100 - pred.confidence * 100 * eased));
    $("score").textContent = percent(pred.confidence * eased);
    bars.forEach(({ fill, fraction }, i) => {
      fill.style.width = 100 * fraction * Math.max(0, eased * (1 + i * 0.3) - i * 0.3) + "%";
    });
    if (ratio < 1) animation = requestAnimationFrame(draw);
  }
  draw(started);
  $("announcement").textContent = pred.label + " with " + percent(pred.confidence) + " confidence.";
}

function blank(kind = "default") {
  cancelAnimationFrame(animation);
  $("waiting").hidden = false;
  $("result").hidden = true;
  $("batch-results").hidden = true;
  $("copy").disabled = true;
  const messages = {
    default: [
      "scan",
      "Ready to classify",
      mode === "single"
        ? "Enter an article or choose an example to see its predicted topic and confidence."
        : "Enter a batch to see a prediction and topic probabilities for each article.",
    ],
    loading: ["spinner", "Classifying…", "Calculating probabilities for all four topics."],
    error: ["alert", "Prediction unavailable", "Check the message below the article and try again."],
  };
  const [glyph, title, note] = messages[kind];
  const glyphNode = icon(glyph);
  if (kind === "loading") glyphNode.classList.add("spin");
  $("waiting").querySelector(".empty-icon").replaceChildren(glyphNode);
  $("waiting").querySelector("h3").textContent = title;
  $("waiting").querySelector("p").textContent = note;
}

function getTexts() {
  const value = $("text").value.trim();
  if (!value) return [];
  return mode === "single"
    ? [value]
    : value
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean);
}
function validation(texts) {
  if (texts.length > batchLimit) return "Use at most 32 articles in one batch.";
  const i = texts.findIndex((text) => [...text].length > singleLimit);
  if (i !== -1)
    return (mode === "batch" ? "Article " + (i + 1) : "This article") + " exceeds 4,096 characters.";
  return "";
}
function errorMessage(message = "") {
  $("error").textContent = message;
  $("error").hidden = !message;
  $("text").setAttribute("aria-invalid", String(Boolean(message)));
}
function updateEditor() {
  const texts = getTexts();
  const batch = mode === "batch";
  const error = validation(texts);
  const count = [...$("text").value].length;
  $("counter").textContent = batch
    ? texts.length + " / 32 articles"
    : count.toLocaleString("en-US") + " / 4,096";
  $("counter").classList.toggle("warn", Boolean(error));
  $("paste").hidden = count > 0 || !navigator.clipboard?.readText;
  $("clear").hidden = count === 0;
  document.querySelectorAll(".chips button").forEach((chip, i) => {
    chip.setAttribute("aria-pressed", String(!batch && categories[i].text === $("text").value));
  });
  $("submit").disabled = !!pending || !texts.length || !!error;
  $("submit").classList.toggle("busy", Boolean(pending));
  $("submit").setAttribute("aria-busy", String(!!pending));
  $("submit")
    .querySelector("svg")
    .replaceWith(icon(pending ? "spinner" : "sparkles"));
  $("action-label").textContent = pending
    ? "Classifying…"
    : batch
      ? texts.length > 1
        ? "Classify " + texts.length + " articles"
        : "Classify batch"
      : "Classify article";
  errorMessage(error);
}
function cancelRequest() {
  pending?.abort();
  pending = null;
}
function edit() {
  cancelRequest();
  drafts[mode] = { text: $("text").value, result: null, index: 0 };
  blank();
  updateEditor();
}
function restoreMode(next) {
  cancelRequest();
  mode = next;
  const batch = mode === "batch";
  $("single").setAttribute("aria-pressed", String(!batch));
  $("batch").setAttribute("aria-pressed", String(batch));
  $("input-title").querySelector("span").textContent = batch ? "Batch input" : "Article input";
  $("text-label").textContent = batch ? "News articles, one per line" : "News headline or article";
  $("text").placeholder = batch
    ? "Paste one headline or article per line…"
    : "Paste a headline or article here…";
  $("examples").hidden = batch;
  $("batch-options").hidden = !batch;
  $("text").value = drafts[mode].text;
  updateEditor();
  showResult();
}

function showResult() {
  const { result, index } = drafts[mode];
  if (!result) {
    blank();
    return;
  }
  displayPrediction(result.predictions[index]);
  $("batch-results").hidden = mode !== "batch";
  if (mode === "batch") {
    $("batch-title").textContent = "Batch results (" + result.texts.length + ")";
    $("articles").replaceChildren(
      ...result.predictions.map((pred, i) => {
        const row = lineItem(result.texts[i], pred, pred.label, percent(pred.confidence));
        row.prepend(element("span", "index", String(i + 1).padStart(2, "0")));
        row.setAttribute("aria-pressed", String(i === index));
        row.classList.toggle("selected", i === index);
        row.onclick = () => {
          drafts.batch.index = i;
          showResult();
          $("articles").children[i].focus({ preventScroll: true });
          document
            .querySelector(".result-card")
            .scrollIntoView({ behavior: motion.matches ? "instant" : "smooth", block: "nearest" });
        };
        return row;
      }),
    );
  }
}
function lineItem(title, pred, detail, summary) {
  const row = element("button", "record");
  row.type = "button";
  const label = element("span", "row-text");
  const caption = element("small", "", detail);
  if (pred) {
    caption.dataset.topic = topics.get(pred.label).id;
    caption.prepend(icon(topics.get(pred.label).id));
  } else {
    caption.prepend(icon("layers"));
  }
  label.append(element("b", "", title), caption);
  row.append(label, element("span", "value", summary), icon("right"));
  return row;
}

async function classify({ demo = false, reveal = false } = {}) {
  const texts = getTexts();
  if (!texts.length || validation(texts)) {
    updateEditor();
    return;
  }
  cancelRequest();
  const request = new AbortController();
  const batch = mode === "batch";
  pending = request;
  // Keep an unchanged submission usable until the new response arrives.
  // Editing the text always invalidates its result immediately.
  const timer = setTimeout(() => request.abort(), 15000);
  const delay = setTimeout(() => {
    if (pending === request) blank("loading");
  }, 180);
  updateEditor();
  try {
    const res = await fetch(batch ? "/batch" : "/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(batch ? { texts } : { text: texts[0] }),
      signal: request.signal,
    });
    if (!res.ok) {
      if (res.status === 422) throw new Error("invalid");
      throw new Error("failed");
    }
    const json = await res.json();
    if (request !== pending) return;
    const predictions = batch ? json.predictions : [json];
    if (
      predictions.length !== texts.length ||
      predictions.some(
        (p) =>
          !topics.has(p.label) ||
          !Number.isFinite(p.confidence) ||
          categories.some((t) => !Number.isFinite(p.probabilities?.[t.label])),
      )
    )
      throw new Error("invalid-response");
    const result = { texts, predictions, mode, timestamp: Date.now() };
    drafts[mode].result = result;
    drafts[mode].index = 0;
    if (!demo) {
      records.unshift(result);
      if (records.length > 20) records.pop();
      if (!$("history").hidden) renderHistory();
    }
    health(true, predictions[0].version);
    pending = null;
    updateEditor();
    showResult();
    if (reveal && narrow.matches && !$("classifier").hidden) {
      $("text").blur();
      document
        .querySelector(".result-card")
        .scrollIntoView({ behavior: motion.matches ? "instant" : "smooth", block: "start" });
    }
  } catch (error) {
    if (pending !== request) return;
    pending = null;
    drafts[mode].result = null;
    updateEditor();
    blank("error");
    const invalid = error.message === "invalid";
    errorMessage(
      invalid
        ? "Check that each article contains readable text within the size limit."
        : request.signal.aborted
          ? "The request timed out. Try again."
          : "Couldn’t get a prediction. Check the model status and try again.",
    );
    if (!invalid) checkHealth();
  } finally {
    clearTimeout(timer);
    clearTimeout(delay);
  }
}
function fill(value) {
  $("text").value = value;
  edit();
}
for (const item of categories) {
  const chip = element("button", "chip");
  chip.type = "button";
  chip.dataset.topic = item.id;
  chip.append(icon(item.id), item.label);
  chip.onclick = () => {
    fill(item.text);
    classify({ reveal: true });
  };
  document.querySelector(".chips").append(chip);
}
$("text").oninput = edit;
$("text").onkeydown = (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !pending) {
    e.preventDefault();
    classify({ reveal: true });
  }
};
$("article-form").onsubmit = (e) => {
  e.preventDefault();
  classify({ reveal: true });
};
$("clear").onclick = () => {
  fill("");
  $("text").focus();
};
$("single").onclick = () => {
  if (mode !== "single") restoreMode("single");
};
$("batch").onclick = () => {
  if (mode !== "batch") restoreMode("batch");
};
$("load-batch").onclick = () => {
  fill(categories.map((c) => c.text).join("\n"));
  classify({ reveal: true });
};
$("paste").onclick = async () => {
  const draft = drafts[mode];
  try {
    const text = await navigator.clipboard.readText();
    if (draft === drafts[mode] && text) fill(text);
  } catch {
    toast("Use your device’s paste command in the text box.");
  }
  $("text").focus();
};
$("import").onclick = () => $("upload").click();
$("upload").onchange = async () => {
  const file = $("upload").files[0];
  if (!file) return;
  $("upload").value = "";
  if (file.size > 1024 * 1024 || !/\.txt$/i.test(file.name)) {
    toast("Choose a .txt file under 1 MB.");
    return;
  }
  const draft = drafts.batch;
  try {
    const data = await file.text();
    if (mode === "batch" && draft === drafts.batch) fill(data);
  } catch {
    toast("Unable to read this file.");
  }
};
$("copy").onclick = async () => {
  const { result, index } = drafts[mode];
  if (!result) return;
  const p = result.predictions[index];
  const text = [
    p.label + " · " + percent(p.confidence) + " confidence",
    ...Object.entries(p.probabilities).map(([key, v]) => key + ": " + percent(v)),
    "NewsBench · " + p.version,
  ].join("\n");
  try {
    await navigator.clipboard.writeText(text);
    toast("Prediction copied");
  } catch {
    toast("Clipboard access is unavailable in this browser.");
  }
};
function csvCell(value) {
  const content = /^[\s]*[=+@-]/.test(value) ? "'" + value : value;
  return '"' + content.replaceAll('"', '""') + '"';
}
$("export").onclick = () => {
  const result = drafts.batch.result;
  if (!result) return;
  const lines = [["Article", "Topic", "Confidence", ...categories.map((item) => item.label), "Version"]];
  result.predictions.forEach((p, i) =>
    lines.push([
      result.texts[i],
      p.label,
      String(p.confidence),
      ...categories.map((item) => String(p.probabilities[item.label])),
      p.version,
    ]),
  );
  const csv = lines.map((line) => line.map(csvCell).join(",")).join("\r\n");
  const link = element("a");
  link.href = URL.createObjectURL(new Blob(["\ufeff" + csv], { type: "text/csv;charset=utf-8" }));
  link.download = "newsbench-predictions.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};

function renderHistory() {
  $("no-history").hidden = records.length > 0;
  $("remove-all").hidden = records.length === 0;
  $("history-items").replaceChildren(
    ...records.map((result) => {
      const batch = result.mode === "batch";
      const p = result.predictions[0];
      const time = new Date(result.timestamp).toLocaleTimeString(undefined, {
        hour: "2-digit",
        minute: "2-digit",
      });
      const row = lineItem(
        result.texts[0],
        batch ? null : p,
        (batch ? "Batch" : p.label) + " · " + time,
        batch
          ? result.texts.length + (result.texts.length === 1 ? " article" : " articles")
          : percent(p.confidence),
      );
      row.onclick = () => {
        drafts[result.mode] = { text: result.texts.join("\n"), result, index: 0 };
        restoreMode(result.mode);
        location.hash = "classify";
      };
      return row;
    }),
  );
}
$("remove-all").onclick = () => {
  $("confirm").returnValue = "";
  $("confirm").showModal();
};
$("confirm").onclose = () => {
  if ($("confirm").returnValue !== "clear") return;
  records.length = 0;
  renderHistory();
  toast("History cleared");
};
function navigate() {
  const history = location.hash === "#history";
  $("classifier").hidden = history;
  $("history").hidden = !history;
  $("nav-history").removeAttribute("aria-current");
  $("nav-classify").removeAttribute("aria-current");
  $(history ? "nav-history" : "nav-classify").setAttribute("aria-current", "page");
  $("hero-title").replaceChildren(
    history ? "Prediction " : "News ",
    element("em", "", history ? "history" : "classifier"),
  );
  $("subtitle").textContent = history
    ? "Reopen any of the last 20 runs from this tab."
    : "Identify the topic of a headline or article in seconds.";
  if (history) renderHistory();
  if (location.hash !== "#workspace") window.scrollTo(0, 0);
}
if (/Mac|iPad|iPhone/.test(navigator.platform)) $("hotkey").textContent = "⌘ ↵";
applyTheme();
startGlobe($("globe"), $("motion"), motion);
window.addEventListener("hashchange", navigate);
navigate();
restoreMode("single");
checkHealth();
classify({ demo: true });
