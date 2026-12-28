"use strict";
/* Fills the page from the JSON in #content. All text is set as text, never as markup. */
(() => {
  const content = JSON.parse(document.getElementById("content").textContent), { records } = content;
  const $ = id => document.getElementById(id);
  const WORDS = { passed: "Passed", review: "Review", failed: "Failed", info: "Info" };
  const SVG = "http://www.w3.org/2000/svg";
  const SHAPES = {
    passed: "M4 3h16a1 1 0 0 1 1 1v16a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1zm6.700 13.400L17.600 9.500l-1.700-1.700-5.200 5.200-2.500-2.500-1.700 1.700z",
    review: "M12 2 1 21.500h22zm-1.200 7h2.400v6.300h-2.400zm0 7.800h2.400v2.400h-2.400z",
    failed: "M7.900 2h8.200L22 7.900v8.200L16.100 22H7.900L2 16.100V7.900zm.900 5.100L7.100 8.800l3.200 3.200-3.200 3.200 1.700 1.700 3.200-3.200 3.200 3.200 1.700-1.700-3.200-3.200 3.200-3.200-1.700-1.700-3.200 3.200z",
    info: "M7 7h10v10H7z",
  };

  /* Element with attributes and children: make("p", {class: "lead"}, "text"). */
  function make(tag, attributes = {}, ...children) {
    const element = document.createElement(tag);
    for (const [name, value] of Object.entries(attributes)) if (value !== null && value !== undefined) element.setAttribute(name, value);
    element.append(...children.filter(child => child !== null && child !== undefined));
    return element;
  }
  function draw(tag, attributes, ...children) {
    const element = document.createElementNS(SVG, tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    element.append(...children);
    return element;
  }
  const mark = status => draw("svg", { viewBox: "0 0 24 24", class: `mark ${status}`, "aria-hidden": "true" }, draw("path", { d: SHAPES[status], fill: "currentColor", "fill-rule": "evenodd" }));
  const tip = text => make("button", { type: "button", class: "tip", "data-tip": text, "aria-label": `Explanation: ${text}` },
    draw("svg", { viewBox: "0 0 16 16", "aria-hidden": "true" }, draw("circle", { cx: 8, cy: 8, r: 7.25 }), draw("path", { d: "M8 7.25v4.25" }), draw("circle", { class: "dot", cx: 8, cy: 4.75, r: 1 })));
  /* Text with the button of its explanation. The button stays on the line of the last word. */
  function labelled(text, explanation) {
    if (!explanation) return [text];
    const at = text.lastIndexOf(" ") + 1;
    return [text.slice(0, at), make("span", { class: "together" }, text.slice(at), tip(explanation))];
  }
  /* Lines of a text below each other. A line that defines a term ("Support: ...") starts with the term in bold. */
  const lines = text => text.split("\n").map(line => {
    const [, term, meaning] = line.match(/^([^:.]{2,40}): (.+)$/) ?? [];
    return make("span", { class: "line" }, ...(term ? [make("b", {}, term), `: ${meaning}`] : [line]));
  });
  const capital = text => (text.charAt(0).toUpperCase() + text.slice(1)).replace(/(\d) (µm|mm|%)/g, "$1\u00a0$2");   // a number stays with its unit
  const worst = checks => ["failed", "review", "passed"].find(status => checks.some(check => check.status === status)) || "passed";
  function table(columns, rows, attributes = {}) {
    const head = columns.some(Boolean) ? make("thead", {}, make("tr", {}, ...columns.map(column => make("th", { scope: "col" }, column)))) : null;
    return make("div", { class: "scroll" }, make("table", { ...attributes, style: `--columns:${columns.length}` }, head, make("tbody", {}, ...rows)));
  }

  // ---------------------------------------------------------------- tooltips
  const tooltip = $("tooltip");
  /* The explanation stands beside its button, on the side with room; above or below it only if neither side has room (narrow screens). */
  const showTip = target => explain(target.dataset.tip, target.getBoundingClientRect());
  function explain(text, at) {
    const at_ = text.indexOf("\n");                                                      // the first of several lines is the title
    tooltip.replaceChildren(...(at_ < 0 ? [make("span", { class: "line" }, text)] : [make("b", { class: "line" }, text.slice(0, at_)), ...lines(text.slice(at_ + 1))]));
    tooltip.hidden = false;
    const size = tooltip.getBoundingClientRect(), gap = 10, header = 66;
    const within = (value, low, high) => Math.max(low, Math.min(high, value)), right = at.right + gap, left = at.left - gap - size.width;
    const beside = right + size.width <= innerWidth - gap ? right : left >= gap ? left : null, above = at.top - size.height - gap;
    const x = beside ?? within(at.left + at.width / 2 - size.width / 2, gap, innerWidth - size.width - gap);
    const y = beside === null ? (above > header ? above : at.bottom + gap) : within(at.top + at.height / 2 - size.height / 2, header, innerHeight - size.height - gap);
    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${y}px`;
  }
  for (const [on, off] of [["pointerover", "pointerout"], ["focusin", "focusout"]]) {
    document.addEventListener(on, event => { const target = event.target.closest?.("[data-tip]"); if (target) showTip(target); });
    document.addEventListener(off, () => { tooltip.hidden = true; });
  }
  document.addEventListener("keydown", event => { if (event.key === "Escape") tooltip.hidden = true; });
  addEventListener("scroll", () => { tooltip.hidden = true; }, { passive: true });

  // ---------------------------------------------------------------- verdict
  const checks = records.flatMap(record => record.checks.map(check => ({ ...check, step: record.title })));
  const judged = checks.filter(check => check.status !== "info"), good = judged.filter(check => check.status === "passed").length;
  const statement = {
    passed: ["No sign of a failed alignment", `All ${judged.length} checks with a limit passed.`],
    review: ["The alignment needs a review", `${good} of ${judged.length} checks with a limit passed. Look at the animation before you use the result.`],
    failed: ["The alignment has probably failed", `${good} of ${judged.length} checks with a limit passed. Do not use the result without a closer look.`],
  }[content.verdict];
  document.title = `${content.title} – MANTA quality control`;
  $("title").textContent = content.title;
  $("status").classList.add(content.verdict);
  $("status").append(mark(content.verdict), make("div", {}, make("strong", {}, statement[0]), make("span", {}, statement[1])));
  $("reasons").append(...content.reasons.map(reason => make("li", {}, capital(reason))));
  $("pill").classList.add(content.verdict);
  $("pill").append(mark(content.verdict), WORDS[content.verdict]);
  $("highlights").append(...content.highlights.map(([name, value, explanation]) => make("div", {}, make("dt", {}, ...labelled(name, explanation)), make("dd", {}, value))));

  // ---------------------------------------------------------------- progress: one row per step and per part of a step, on a line that fills with the animation
  const scenes = content.animation?.scenes ?? [], rows = [], rail = document.querySelector("#progress .rail");
  const TICKS = { passed: "M2.500 7.500 5.500 10.500 11.500 3.500", review: "M7 2v6M7 10v2", failed: "M3 3l8 8M11 3l-8 8" };
  let player = null;
  /* Picture of a step: an SVG of the package, coloured by the page (see .icon in the style). */
  function icon(text) {
    const place = make("span", { class: "icon", "aria-hidden": "true" });
    if (text) place.append(document.importNode(new DOMParser().parseFromString(text, "image/svg+xml").documentElement, true));
    return place;
  }
  function addRow(row, status, title, aside, ...below) {
    const box = make("span", { class: "box" }, draw("svg", { viewBox: "0 0 14 14", "aria-hidden": "true" }, draw("path", { d: TICKS[status] })));
    row.element = make("li", { class: `row ${row.kind} ${status}` }, box, ...(row.kind === "part" ? [] : [icon(row.icon)]), make("span", { class: "name" }, ...title), aside, ...below);
    row.element.addEventListener("click", event => { if (!event.target.closest(".tip")) playRow(row); });
    rows.push(row);
    document.querySelector("#progress ol").append(row.element);
  }
  const duration = seconds => (seconds < 0.05 ? "< 0.1" : seconds < 9.95 ? seconds.toFixed(1) : Math.round(seconds)) + " s", go = text => make("button", { type: "button", class: "go" }, text);
  for (const record of records) {
    if (scenes.length && !scenes.some(scene => scene.step === record.name)) continue;     // a step in which no cell moves can be left out of the animation
    addRow({ kind: "whole", step: record.name, icon: record.icon }, worst(record.checks), [go(record.title)], make("span", { class: "aside" }, duration(record.seconds)), make("span", { class: "outcome" }, capital(record.outcome)));
    for (const stage of record.stages) {
      // The passes of a sequence are all listed; of a choice only what was chosen, with the alternatives in the explanation
      const listed = stage.options.map((option, i) => ({ ...option, i })).filter(option => option.taken), others = stage.options.filter(option => !option.taken);
      const short = (label, former) => (former && label.split(" ")[0] === former.split(" ")[0] ? label.slice(label.indexOf(" ") + 1) : label);     // "level 2, 3, 4"
      const labels = new Map(listed.map((option, k) => [option.i, make("span", {}, short(option.label, listed[k - 1]?.label))]));
      const detail = option => `${capital(option.label)}: ${option.detail || (option.taken ? "used" : "not used")}`;
      const explanation = [stage.title, stage.explanation, ...listed.map(detail), ...others.map(option => `${detail(option)} (${stage.kind === "choice" ? "tested, not used" : "skipped"})`)].filter(Boolean).join("\n");
      addRow({ kind: "part", step: record.name, stage: stage.title, labels }, "passed", [go(stage.title), tip(explanation)], make("span", { class: "aside" }, ...labels.values()));
    }
  }
  addRow({ kind: "end", icon: content.icon }, content.verdict, [go("Result")], make("span", { class: "aside" }, WORDS[content.verdict]));

  // Rows and scenes belong together through the step and the part; the last scene, which shows the result, belongs to the last row
  const starts = [0], sceneRow = scenes.map((scene, i) => {
    starts.push(starts[i] + 1000 * scene.seconds);
    if (i === scenes.length - 1 && scene.stage === undefined) return rows.length - 1;
    return Math.max(0, rows.findIndex(row => row.step === scene.step && (scene.stage === undefined ? row.kind === "whole" : row.stage === scene.stage)));
  });
  if (content.animation) ["source", "target"].forEach((name, i) => $("progress").style.setProperty(`--${name}`, content.animation.colors[i]));
  let places = [], filled = -1, finished = null, shownScene = -1;
  /* From where to where the line grows during a row: rows without a scene of their own belong to the next one that has a scene. */
  function measure() {
    const middle = rows.map(row => { const box = row.element.firstChild; return row.element.offsetTop + box.offsetTop + box.offsetHeight / 2; });
    rail.style.top = `${middle[0]}px`; rail.style.height = `${middle[middle.length - 1] - middle[0]}px`;
    const used = [...new Set(sceneRow)].sort((a, b) => a - b), full = middle[middle.length - 1] - middle[0];
    const top = used.map((row, k) => (middle[k ? used[k - 1] + 1 : 0] - middle[0]) / full);
    places = used.map((row, k) => ({ row, from: top[k], to: k + 1 < used.length ? top[k + 1] : 1, start: starts[sceneRow.indexOf(row)], end: starts[sceneRow.lastIndexOf(row) + 1] }));
    filled = -1;
  }
  function showProgress(time, index) {
    const place = places.find(entry => entry.row === sceneRow[index]), last = place.row === rows.length - 1, share = Math.min(1, (time - place.start) / (place.end - place.start));
    const fill = last ? 1 : place.from + (place.to - place.from) * share, over = time >= starts[scenes.length];
    if (Math.abs(fill - filled) > 1e-4) { filled = fill; rail.firstChild.style.transform = `scaleY(${fill})`; }
    if (index === shownScene && over === finished) return;
    shownScene = index; finished = over;
    const { step, option } = scenes[index], whole = last ? -1 : rows.findIndex(row => row.kind === "whole" && row.step === step);
    rows.forEach((row, i) => {
      const now = !over && (i === place.row || i === whole);
      row.element.classList.toggle("now", !over && i === place.row); row.element.classList.toggle("done", over || (i < place.row && !now));
      row.element.classList.toggle("open", now && i !== place.row);
      if (i === place.row && !over) row.element.setAttribute("aria-current", "step"); else row.element.removeAttribute("aria-current");
      row.labels?.forEach((label, k) => label.classList.toggle("now", i === place.row && !over && k === option));
    });
  }
  /* Play from the start of a row; without motion, show its end. */
  function playRow(row) {
    if (row.step) selectStep(row.step);
    if (!player) return;
    const at = rows.indexOf(row), first = sceneRow.findIndex(entry => entry === at || (row.kind === "whole" && rows[entry].step === row.step));
    if (first < 0) return;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { player.pause(); player.goto(first, true); } else { player.goto(first); player.play(); }
  }

  // ---------------------------------------------------------------- runtime: every step and its parts on one time axis, and the use of the computer on the same axis
  {
    const total = records.reduce((sum, record) => sum + record.seconds, 0) || 1, percent = seconds => { const share = 100 * seconds / total; return share < 1 ? "< 1 %" : `${Math.round(share)} %`; };
    const raw = total / 6, power = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(k => k * power).find(value => value >= raw), slowest = records.reduce((a, b) => (b.seconds > a.seconds ? b : a));
    const ticks = Array.from({ length: Math.floor(total / step + 1e-9) + 1 }, (_, i) => i * step), at = seconds => `${100 * seconds / total}%`, digits = Math.max(0, -Math.floor(Math.log10(step)));
    const axis = () => make("div", { class: "time axis" }, make("span", {}), make("div", { class: "lane" }, ...ticks.map((tick, i) => make("span", { style: `left:${at(tick)}` }, `${tick.toFixed(digits)}${i === ticks.length - 1 ? " s" : ""}`))));
    const spans = [];                                                                    // {name, start, end} of every step, or of its parts if it has some
    const lane = (kind, title, start, seconds) => make("div", { class: `time ${kind}` }, make("span", {}, title),
      make("div", { class: "lane" }, make("i", { style: `left:${at(start)};width:${at(seconds)}` })), make("b", {}, duration(seconds)), make("span", { class: "part-of" }, percent(seconds)));
    let begin = 0;
    for (const record of records) {
      $("times").append(lane("whole", record.title, begin, record.seconds));
      let start = begin;
      for (const [title, seconds] of record.parts) {
        $("times").append(lane("piece", title, start, seconds));
        spans.push({ name: `${record.title}: ${title.toLowerCase()}`, start, end: start += seconds });
      }
      if (!record.parts.length) spans.push({ name: record.title, start: begin, end: begin + record.seconds });
      begin += record.seconds;
    }
    $("slowest").textContent = `${duration(total)} in total. The longest step was “${slowest.title}” with ${percent(slowest.seconds)} of the time.`;
    const chart = $("times"), { usage } = content, n = usage?.cpu.length ?? 0;
    const ceiling = values => { const top = Math.max(...values, 1e-3), unit = 10 ** Math.floor(Math.log10(top)); return [1, 1.5, 2, 3, 4, 5, 6, 8, 10].map(k => Number((k * unit).toPrecision(3))).find(value => value >= top * 1.02) ?? 10 * unit; };
    const show = (value, unit) => `${unit === "%" ? Math.round(value) : value.toFixed(!value || value >= 9.95 ? 0 : value < 0.995 ? 2 : 1)}\u00a0${unit}`;
    const series = !usage ? [] : [
      ["CPU", "cores", usage.cpu, `Processor cores in use by this process. It could use ${usage.cores}.`, Math.max(usage.cores, Math.ceil(Math.max(...usage.cpu) - 0.05))],
      ["Memory", "GB", usage.memory, "Main memory that the process held."],
      ["GPU", "%", usage.gpu, "Share of the time in which the GPU was busy, while the process held memory on it. Other programs on the same GPU count as well.", 100],
      ["GPU memory", "GB", usage.gpu_memory, "Memory that PyTorch held on the GPU. It keeps memory for later use, so this stays high after a computation."],
    ].filter(([, , values]) => values);
    const heading = (title, first, second) => make("div", { class: "time heading" }, make("span", {}, title), make("span", {}), make("span", {}, first), make("span", { class: "part-of" }, second));
    chart.prepend(heading("", "time", "share"));
    if (series.length) {
      chart.append(heading(usage.gpu_memory ? usage.gpu ? "" : "The load of the GPU could not be read (package nvidia-ml-py)." : "No GPU was found.", "peak", "mean"), ...series.map(([name, unit, values, explanation, top = ceiling(values)]) => {
        const line = values.map((value, i) => { const y = (100 * (1 - Math.min(value / top, 1))).toFixed(1); return `${i ? "L" : "M"}${i},${y}L${i + 1},${y}`; }).join("");
        const picture = draw("svg", { viewBox: `0 0 ${n} 100`, preserveAspectRatio: "none", "aria-hidden": "true" }, draw("path", { class: "area", d: `${line}L${n},100L0,100z` }), draw("path", { class: "curve", d: line }));
        return make("div", { class: "time measure" }, make("span", {}, ...labelled(name, explanation)), make("div", { class: "lane" }, make("u", {}, `${top}\u00a0${unit}`), make("u", {}, "0"), picture),
          make("b", {}, show(Math.max(...values), unit)), make("span", { class: "part-of" }, show(values.reduce((a, b) => a + b, 0) / n, unit)));
      }));
    }
    // One axis for everything: its lines and the starts of the steps and parts run through all rows
    chart.append(axis(), make("div", { class: "time guides", "aria-hidden": "true" }, make("span", {}), make("div", { class: "lane" }, ...ticks.map(tick => make("s", { style: `left:${at(tick)}` })),
      ...spans.slice(1).filter(({ start, end }) => end - start > 0.01 * total).map(({ start }) => make("s", { class: "start", style: `left:${at(start)}` })))));
    chart.setAttribute("aria-label", [...records.map(record => `${record.title}: ${duration(record.seconds)}`), ...series.map(([name, unit, values]) => `${name}: at most ${show(Math.max(...values), unit)}`)].join(", "));
    const cursor = chart.querySelector(".cursor"), guides = chart.querySelector(".guides .lane");
    chart.addEventListener("pointermove", event => {
      const box = guides.getBoundingClientRect(), share = (event.clientX - box.left) / box.width, frame = chart.getBoundingClientRect();
      cursor.hidden = share < 0 || share > 1 || event.clientY < box.top || event.clientY > box.bottom;
      if (cursor.hidden) { if (!event.target.closest("[data-tip]")) tooltip.hidden = true; return; }
      const time = share * total, i = Math.min(n - 1, Math.floor(share * n)), span = spans.find(({ end }) => time <= end) ?? spans[spans.length - 1];
      Object.assign(cursor.style, { left: `${event.clientX - frame.left - 1}px`, top: `${box.top - frame.top - 1}px`, height: `${box.height}px` });
      explain([`${time.toFixed(1)} s, ${span.name}`, ...series.map(([name, unit, values]) => `${name}: ${show(values[i], unit)}`)].join("\n"), new DOMRect(event.clientX - 4, event.clientY - 8, 8, 16));
    });
    chart.addEventListener("pointerleave", () => { cursor.hidden = true; tooltip.hidden = true; });
  }

  // ---------------------------------------------------------------- checks
  const checkRow = check => make("tr", { class: check.status },
    ...(check.status === "info" ? [] : [make("td", { class: "state" }, mark(check.status), WORDS[check.status])]), make("td", { class: "strong where" }, ...labelled(check.name, check.explanation)),
    make("td", {}, capital(check.message)), make("td", { class: "number" }, check.value), ...(check.status === "info" ? [] : [make("td", { class: "number" }, check.limit)]), make("td", { class: "where" }, check.step));
  const order = ["failed", "review", "passed"];
  $("judged").append(table(["", "Check", "Result", "Value", "Limit", "Step"], [...judged].sort((a, b) => order.indexOf(a.status) - order.indexOf(b.status)).map(checkRow)));
  $("measured").append(table(["Measurement", "Result", "Value", "Step"], checks.filter(check => check.status === "info").map(checkRow)));

  // ---------------------------------------------------------------- diagnostics: figures are drawn when they come into view and removed again, because a browser allows few WebGL canvases
  const drawn = new Set();
  const watcher = new IntersectionObserver(seen => {
    for (const { target, isIntersecting } of seen) {
      if (isIntersecting && !drawn.has(target)) {
        drawn.add(target);
        const { data, layout } = JSON.parse($(target.dataset.figure).textContent);
        const ranges = Object.fromEntries(Object.entries(layout).filter(([key, axis]) => /^[xy]axis/.test(key) && axis.range).map(([key, axis]) => [`${key}.range`, [...axis.range]]));   // copies, because Plotly changes them
        Plotly.newPlot(target, data, layout, { displayModeBar: false, scrollZoom: true, doubleClick: "reset", responsive: false }).then(() => {
          const reset = target.closest("figure").querySelector(".reset");
          target.on("plotly_relayout", change => { reset.hidden = !Object.keys(change).some(key => /range/.test(key)); });
          target.on("plotly_doubleclick", () => { reset.hidden = true; });
          reset.onclick = () => Plotly.relayout(target, structuredClone(ranges)).then(() => { reset.hidden = true; });
        });
      } else if (!isIntersecting && drawn.has(target)) { drawn.delete(target); Plotly.purge(target); }
    }
  }, { rootMargin: "300px 0px" });
  const ready = Promise.resolve(document.fonts?.load("16px Inter")).catch(() => {});    // Plotly measures its text, so the font has to be there
  const linkTo = figure => make("a", { href: `#${figure.id}-view` }, figure.title);
  for (const record of records.filter(entry => entry.figures.length)) {
    $("contents").append(make("div", {}, make("b", {}, record.title), make("span", {}, ...record.figures.map(linkTo))));
    $("figures").append(make("h3", { class: "group" }, record.title), ...record.figures.map(figure => {
      const plot = make("div", { style: `width:${figure.width}px;height:${figure.height}px`, "data-figure": figure.id });
      ready.then(() => watcher.observe(plot));
      // The wheel zooms with Ctrl or Command only, as in the animation, so that the page still scrolls
      plot.addEventListener("wheel", event => { if (event.ctrlKey || event.metaKey) event.preventDefault(); else event.stopPropagation(); }, { capture: true, passive: false });
      return make("figure", { id: `${figure.id}-view` }, make("figcaption", {}, make("h4", {}, figure.title), make("button", { type: "button", class: "reset", hidden: "" }, "Reset view")), make("p", { class: "reading" }, ...lines(figure.explanation)), make("div", { class: "plot" }, plot));
    }));
  }
  if (!$("figures").childElementCount) { $("diagnostics").remove(); document.querySelector('nav a[href="#diagnostics"]').remove(); }

  // ---------------------------------------------------------------- steps
  const settingRow = (decision, step) => make("tr", {}, make("td", {}, make("code", {}, decision.setting)), make("td", { class: "strong" }, decision.value),
    make("td", {}, decision.default), make("td", { class: `origin-${decision.origin}` }, { default: "Default", inferred: "Rule", user: "You" }[decision.origin]), make("td", {}, capital(decision.reason)), step ? make("td", { class: "where" }, step) : null);
  let current = "";
  function selectStep(name) {
    if (name === current) return;
    current = name;
    const record = records.find(entry => entry.name === name), changed = record.decisions.filter(decision => decision.origin !== "default");
    document.querySelectorAll("#tabs button").forEach(tab => { const selected = tab.dataset.step === name; tab.setAttribute("aria-selected", selected); tab.tabIndex = selected ? 0 : -1; });
    $("panel").setAttribute("aria-labelledby", `tab-${name}`);
    $("panel").replaceChildren(
      make("p", { class: "finding" }, `${capital(record.outcome)}.`), make("p", { class: "lead" }, `${record.explanation} Run time: ${record.seconds < 10 ? record.seconds.toFixed(1) : Math.round(record.seconds)} s.`),
      ...(changed.length ? [make("h3", {}, "Settings that differ from the default"), table(["Setting", "Value", "Default", "Chosen by", "Reason"], changed.map(decision => settingRow(decision)))] : []),
      ...record.tables.map(entry => make("div", {}, make("h3", {}, ...labelled(entry.title, entry.explanation)),
        table(entry.columns, entry.rows.map(row => make("tr", {}, ...row.map((cell, i) => make("td", { class: i ? "number" : "strong" }, cell)))), { class: "even" }))),
      ...(record.figures.length ? [make("p", { class: "see" }, "Figures: ", ...record.figures.flatMap((figure, k) => [k ? ", " : "", linkTo(figure)]))] : []));
  }
  for (const record of records) {
    const tab = make("button", { type: "button", role: "tab", id: `tab-${record.name}`, "data-step": record.name, "aria-controls": "panel" }, record.title);
    tab.addEventListener("click", () => selectStep(record.name));
    $("tabs").append(tab);
  }
  $("tabs").addEventListener("keydown", event => {
    const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key], tabs = [...$("tabs").children];
    if (!move) return;
    const next = tabs[(tabs.indexOf(document.activeElement) + move + tabs.length) % tabs.length];
    next.focus(); selectStep(next.dataset.step);
  });

  // ---------------------------------------------------------------- settings and record
  let shown = "changed";
  function fillSettings() {
    const search = $("search").value.trim().toLowerCase();
    const rows = records.flatMap(record => record.decisions.filter(decision => (search || shown === "all" || decision.origin !== "default")
      && [decision.setting, decision.value, decision.reason].join(" ").toLowerCase().includes(search)).map(decision => settingRow(decision, record.title)));
    $("table").replaceChildren(rows.length ? table(["Setting", "Value", "Default", "Chosen by", "Reason", "Step"], rows) : make("p", { class: "lead" }, search ? "No setting matches the search." : "Every setting has its default value."));
  }
  document.querySelectorAll("[data-show]").forEach(button => button.addEventListener("click", () => {
    shown = button.dataset.show;
    document.querySelectorAll("[data-show]").forEach(other => other.setAttribute("aria-pressed", other === button));
    fillSettings();
  }));
  $("search").addEventListener("input", fillSettings);
  fillSettings();
  $("environment").append(...Object.entries(content.environment).map(([name, value]) => make("div", {}, make("dt", {}, capital(name)), make("dd", {}, value))));

  // ---------------------------------------------------------------- provenance: one row per step with what it made; every version of the data has a lane that leads to the steps that read it
  {
    const { entity = {}, activity = {}, used = {}, wasGeneratedBy = {}, wasDerivedFrom = {} } = content.provenance ?? {}, ids = Object.keys(entity);
    if (!Object.keys(activity).length || !ids.length) { $("provenance").remove(); document.querySelector('nav a[href="#provenance"]').remove(); } else {
      const steps = Object.keys(activity).map(id => ({ id, title: activity[id]["prov:label"], used: [], made: [] })), stepOf = new Map(steps.map(step => [step.id, step]));
      const maker = new Map(), readers = new Map(ids.map(id => [id, []])), origins = new Map();
      for (const link of Object.values(used)) { stepOf.get(link["prov:activity"]).used.push(link["prov:entity"]); readers.get(link["prov:entity"]).push(link["prov:activity"]); }
      for (const link of Object.values(wasGeneratedBy)) { stepOf.get(link["prov:activity"]).made.push(link["prov:entity"]); maker.set(link["prov:entity"], link["prov:activity"]); }
      for (const link of Object.values(wasDerivedFrom)) origins.set(link["prov:generatedEntity"], [...(origins.get(link["prov:generatedEntity"]) ?? []), link["prov:usedEntity"]]);
      const derived = [...origins.keys()], given = ids.filter(id => !maker.has(id) && !origins.has(id));
      const rows_ = [{ title: "Given", used: [], made: given }, ...steps, ...(derived.length ? [{ title: "Result", used: [...new Set(derived.flatMap(id => origins.get(id)))], made: derived }] : [])];
      const graph = $("graph"), W = { step: 168, gap: 10, box: 48, below: 46, lane: 9 }, name = id => entity[id]["prov:label"], short = id => (entity[id]["manta:fingerprint"] ?? "").slice(7, 15);
      const boxes = new Map();
      const box = (id, kind, first, second) => { const button = make("button", { type: "button", class: `box ${kind}` }, make("b", {}, first), make("span", {}, second)); button.addEventListener("click", () => select(id)); boxes.set(id, button); graph.append(button); };
      for (const step of steps) box(step.id, "step", step.title, duration(activity[step.id]["manta:seconds"]));
      for (const id of ids) { const at = name(id).lastIndexOf(", "); box(id, "data", at < 0 ? name(id) : name(id).slice(0, at), [at < 0 ? "" : name(id).slice(at + 2), short(id)].filter(Boolean).join(" · ")); }
      const labels = rows_.filter(row => !row.id).map(row => { const label = make("div", { class: "end-of" }, row.title); graph.append(label); return [row, label]; });
      const picture = draw("svg", { "aria-hidden": "true" }); graph.prepend(picture);
      let links = [];                                                                    // {from, to, element}: data is read by a step, or made by it
      function arrange() {
        const lastRead = id => rows_.reduce((last, row, r) => (row.used.includes(id) ? r : last), -1), lanes = [], lane = new Map(), rowOf = new Map(rows_.flatMap((row, r) => row.made.map(id => [id, r])));
        for (const [id, r] of rowOf) { const last = lastRead(id); if (last < 0) continue; let k = lanes.findIndex(end => end <= r); if (k < 0) k = lanes.length; lanes[k] = last; lane.set(id, k); }
        const left = W.step + 26 + lanes.length * W.lane + 16, most = Math.max(...rows_.map(row => row.made.length)), width = Math.max(graph.parentElement.clientWidth, left + most * 146 + (most - 1) * W.gap), w = Math.min(196, (width - left - (most - 1) * W.gap) / most);
        const pitch = W.box + W.below, top = r => 14 + r * pitch, x = k => left + k * (w + W.gap), laneX = id => W.step + 26 + (lanes.length - 1 - lane.get(id)) * W.lane, height = top(rows_.length - 1) + W.box + 4;
        graph.style.width = `${width}px`; graph.style.height = `${height}px`; picture.setAttribute("width", width); picture.setAttribute("height", height); picture.replaceChildren(); links = [];
        const put = (element, px, py, pw) => Object.assign(element.style, { left: `${px}px`, top: `${py}px`, width: `${pw}px`, height: `${W.box}px` });
        labels.forEach(([row, label]) => put(label, 0, top(rows_.indexOf(row)), W.step));
        const line = (from, to, d, end, kind) => { const element = draw("g", { class: `link ${kind}` }, draw("path", { d }), draw("path", { class: "head", d: end })); picture.append(element); links.push({ from, to, element }); };
        rows_.forEach((row, r) => {
          if (row.id) put(boxes.get(row.id), 0, top(r), W.step);
          row.made.forEach((id, k) => {
            put(boxes.get(id), x(k), top(r), w);
            const y = top(r) - 8, to = x(k) + w / 2;
            if (r) line(row.id ?? id, id, row.id || origins.has(id) ? `M${W.step},${top(r) + 7}H${left - 8}V${y}H${to}V${top(r) - 1}` : "", `M${to - 4},${top(r) - 6}L${to},${top(r) - 1}L${to + 4},${top(r) - 6}`, "made");
          });
        });
        rows_.forEach((row, r) => row.used.forEach((id, k) => {
          const from = rowOf.get(id), slot = rows_[from].made.indexOf(id), start = x(slot) + 14, bus = top(from) + W.box + 8 + 5 * slot, y = top(r) + 15 + (k + 0.5) * (W.box - 18) / row.used.length;
          line(id, row.id ?? row.made[0], `M${start},${top(from) + W.box}V${bus}H${laneX(id)}V${y}H${W.step + 1}`, `M${W.step + 6},${y - 3.5}L${W.step + 1},${y}L${W.step + 6},${y + 3.5}`, "used");
        }));
        mark();
      }
      /* Everything from which a box was made. */
      function lineage(id, found = new Set([id])) {
        const before_ = activity[id] ? stepOf.get(id).used : origins.get(id) ?? (maker.has(id) ? [maker.get(id)] : []);
        for (const other of before_) if (!found.has(other)) { found.add(other); lineage(other, found); }
        return found;
      }
      let chosen = derived[0] ?? steps[steps.length - 1].id;
      function mark() {
        const found = lineage(chosen);
        boxes.forEach((element, id) => { element.classList.toggle("chosen", id === chosen); element.classList.toggle("traced", found.has(id)); element.setAttribute("aria-pressed", id === chosen); });
        links.forEach(({ from, to, element }) => { const on = found.has(from) && found.has(to) && (from !== chosen || from === to); element.classList.toggle("traced", on); if (on) picture.append(element); });
      }
      function select(id) {
        chosen = id; mark();
        const facts = activity[id] ?? entity[id], jumpTo = other => { const button = make("button", { type: "button", class: "jump" }, activity[other] ? activity[other]["prov:label"] : name(other)); button.addEventListener("click", () => { select(other); boxes.get(other).focus({ preventScroll: true }); }); return button; };
        const entry = (title, ...parts) => (parts.length ? [make("dt", {}, title), make("dd", {}, ...parts)] : []), several = texts => (texts ?? []).flatMap(text => lines(text));
        const settings = Object.entries(facts).filter(([key]) => key.startsWith("manta:setting.")).map(([key, value]) => `${key.slice(14)} = ${Array.isArray(value) ? value.join(", ") : value}`);
        const tested = Object.entries(facts).filter(([key]) => key.startsWith("manta:tested.")).flatMap(([key, value]) => [make("dt", {}, key.slice(13).replaceAll("_", " ")), make("dd", {}, ...value.map(text => make("span", { class: "line" }, text)))]);
        const sources = [...lineage(id)].filter(other => other !== id && given.includes(other));
        $("details").replaceChildren(make("h3", {}, activity[id] ? facts["prov:label"] : name(id)), make("p", { class: "kind" }, activity[id] ? "Step" : given.includes(id) ? "Data, as given" : "Data"), make("dl", {},
          ...entry("Size", ...(facts["manta:summary"] ? [facts["manta:summary"]] : [])), ...entry("SHA-256 of the content", ...(facts["manta:fingerprint"] ? [make("code", { class: "digest" }, facts["manta:fingerprint"].slice(7))] : [])),
          ...entry("Made by", ...(maker.has(id) ? [jumpTo(maker.get(id))] : [])), ...entry("Made from", ...(origins.get(id) ?? []).map(jumpTo)), ...entry("Read by", ...(readers.get(id) ?? []).map(jumpTo)),
          ...(activity[id] ? [...entry("Outcome", capital(facts["manta:outcome"])), ...entry("Started", new Date(facts["prov:startTime"]).toLocaleString("en-GB", { timeZone: "UTC" }) + " UTC, took " + duration(facts["manta:seconds"])),
            ...entry("Read", ...stepOf.get(id).used.map(jumpTo)), ...entry("Made", ...stepOf.get(id).made.map(jumpTo)), ...entry("Chosen by a rule or by you", ...several(facts["manta:chosen"])), ...tested, ...entry("Checks", ...several(facts["manta:check"])),
            ...entry("Settings", make("details", {}, make("summary", {}, `${settings.length} in total`), ...settings.map(text => make("span", { class: "line" }, text))))].flat() : []),
          ...entry("Traced back to", ...sources.map(jumpTo))));
        $("details").scrollTop = 0;
      }
      select(chosen);
      new ResizeObserver(arrange).observe(graph.parentElement); arrange();
      $("save").addEventListener("click", () => {
        const link = make("a", { href: URL.createObjectURL(new Blob([JSON.stringify(content.provenance, null, 1)], { type: "application/json" })), download: `${content.title.replace(/[^\w-]+/g, "_").replace(/^_+|_+$/g, "")}_provenance.json` });
        link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      });
    }
  }

  // ---------------------------------------------------------------- animation
  if (scenes.length) {
    measure();
    player = createPlayer($("player"), content.animation, showProgress);
    new ResizeObserver(() => { measure(); if (player) showProgress(player.time, player.sceneAt(player.time)); }).observe($("progress"));
  } else { $("player").remove(); new ResizeObserver(measure).observe($("progress")); }
  if (!player) { rows.forEach(row => row.element.classList.add("done")); rail.firstChild.style.transform = "scaleY(1)"; }
  selectStep(records[records.length - 1].name);

  // ---------------------------------------------------------------- export
  const exporter = $("export");
  exporter.addEventListener("click", async () => {
    if (exporter.disabled) return;
    exporter.disabled = true;
    player?.pause();
    try {
      const page = () => [PAGE, ...[...document.querySelectorAll("body > script")].slice(1).map(script => script.outerHTML), "</body>\n</html>\n"].join("\n");
      const { name, blob, notes } = await createExport(content, page, text => { exporter.textContent = `${text} …`; });
      const link = make("a", { href: URL.createObjectURL(blob), download: name });
      link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 60000);
      exporter.textContent = "Export"; exporter.dataset.state = "done";
      if (notes.length) explain(notes.join(" "), exporter.getBoundingClientRect());
    } catch (error) {
      exporter.textContent = "Export"; exporter.dataset.state = "failed";
      explain(`The export failed: ${error.message}`, exporter.getBoundingClientRect());
    } finally { exporter.disabled = false; }
  });
})();
