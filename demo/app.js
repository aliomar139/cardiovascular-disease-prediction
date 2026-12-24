(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const model = globalThis.CARDIO_MODEL;
  const results = globalThis.CARDIO_RESULTS;
  if (!model || !results || !globalThis.Cardio) {
    $("load-error").hidden = false;
    $("verdict").textContent = "The model is not available";
    return;
  }
  const { LIMITS, bmi, predict, validate } = globalThis.Cardio;

  const NUMBERS = ["age_years", "height", "weight", "ap_hi", "ap_lo"];
  const LEVELS = ["cholesterol", "gluc"];
  const HABITS = ["smoke", "alco", "active"];
  const EXAMPLES = {
    low: { age_years: 42, gender: "1", height: 168, weight: 62, ap_hi: 110, ap_lo: 70, cholesterol: 1, gluc: 1, smoke: "0", alco: "0", active: "1" },
    mixed: { age_years: 54, gender: "2", height: 174, weight: 84, ap_hi: 130, ap_lo: 80, cholesterol: 2, gluc: 1, smoke: "0", alco: "0", active: "1" },
    high: { age_years: 61, gender: "1", height: 160, weight: 88, ap_hi: 160, ap_lo: 95, cholesterol: 3, gluc: 2, smoke: "0", alco: "0", active: "0" },
  };
  const UNITS = { age_years: "years", height: "cm", weight: "kg", ap_hi: "mmHg", ap_lo: "mmHg" };
  const OPTIONS = {
    cholesterol: [[1, "Normal"], [2, "Above normal"], [3, "Well above"]],
    gluc: [[1, "Normal"], [2, "Above normal"], [3, "Well above"]],
    smoke: [["0", "No"], ["1", "Yes"]],
    alco: [["0", "No"], ["1", "Yes"]],
    active: [["0", "No"], ["1", "Yes"]],
    gender: [["1", "Female"], ["2", "Male"]],
  };
  const percent = (value) => `${Math.round(value * 100)}%`;
  const exact = (value) => `${(value * 100).toFixed(1)}%`;
  // Screen readers announce every change here, so skip identical text.
  const setText = (node, text) => { if (node.textContent !== text) node.textContent = text; };
  const count = (value) => value.toLocaleString("en-US");
  const state = { record: null, cutoff: 0.5, highlighted: "CatBoost" };

  // Form
  function readForm() {
    const record = { gender: $("gender").value };
    for (const name of NUMBERS) record[name] = $(name).value.trim() === "" ? NaN : Number($(name).value);
    for (const name of LEVELS) record[name] = Number($(name).value);
    for (const name of HABITS) record[name] = $(name).checked ? "1" : "0";
    return record;
  }

  function fillForm(record) {
    for (const [name, value] of Object.entries(record)) {
      if (HABITS.includes(name)) $(name).checked = value === "1";
      else $(name).value = value;
    }
  }

  function showErrors(errors) {
    for (const name of NUMBERS) {
      const input = $(name);
      let message = $(`${name}-error`);
      if (errors[name]) {
        if (!message) {
          message = document.createElement("p");
          message.id = `${name}-error`;
          message.className = "error";
          input.closest(".field").append(message);
        }
        message.textContent = errors[name];
        input.setAttribute("aria-invalid", "true");
        input.setAttribute("aria-describedby", message.id);
      } else {
        message?.remove();
        input.removeAttribute("aria-invalid");
        input.removeAttribute("aria-describedby");
      }
    }
  }

  // Result
  function showResult() {
    const cut = state.cutoff;
    $("scale-cut").style.left = `calc(${cut * 100}% - 1px)`;
    $("cut-label").textContent = `Cut-off ${cut.toFixed(2)}`;
    $("probability").classList.toggle("idle", !state.record);
    if (!state.record) {
      setText($("probability"), "–");
      setText($("verdict"), "Correct the marked fields to get a prediction");
      $("context").textContent = "";
      $("scale-fill").style.clipPath = "";
      return;
    }
    // Round once, so the number, the verdict and the score band always agree.
    const probability = Math.round(predict(model, state.record) * 1000) / 1000;
    setText($("probability"), exact(probability));
    $("scale-fill").style.clipPath = `inset(0 ${100 - probability * 100}% 0 0 round 4px)`;
    setText($("verdict"), probability >= cut
      ? "Predicts the positive label, cardiovascular disease recorded"
      : "Predicts the negative label, no cardiovascular disease recorded");
    const bin = Math.min(Math.floor(probability * 10), 9);
    const [records, positives] = results.calibration[bin];
    $("context").textContent = `Of ${count(records)} test records scored ${bin * 10}% to ${bin * 10 + 10}%, ${percent(positives / records)} had the positive label.`;
  }

  // Small SVG helpers
  function svg(tag, attributes = {}, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    if (text !== undefined) node.textContent = text;
    return node;
  }
  // Draw at the real width so text keeps its size on phones.
  function canvas(holder, height, label) {
    const width = Math.max(280, Math.round(holder.clientWidth));
    const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
    holder.replaceChildren(root);
    return { root, width, height };
  }
  const tip = $("tip");
  function showTip(event, text) {
    tip.textContent = text;
    tip.hidden = false;
    const box = tip.getBoundingClientRect();
    const left = Math.min(event.clientX + 16, innerWidth - box.width - 8);
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${Math.max(8, event.clientY - box.height - 12)}px`;
  }
  const hideTip = () => { tip.hidden = true; };
  addEventListener("scroll", hideTip, { passive: true });

  function percentAxis(root, x0, x1, y) {
    for (const value of [0, 0.25, 0.5, 0.75, 1]) {
      root.append(svg("line", { class: "grid", x1: x0, x2: x1, y1: y(value), y2: y(value) }));
      root.append(svg("text", { x: x0 - 8, y: y(value) + 5, "text-anchor": "end" }, percent(value)));
    }
  }

  // How one field changes the prediction
  function varied(name) {
    if (OPTIONS[name]) return OPTIONS[name].map(([value]) => [value, predict(model, { ...state.record, [name]: value })]);
    let [low, high] = LIMITS[name];
    if (name === "ap_hi") low = Math.max(low, state.record.ap_lo + 1);
    if (name === "ap_lo") high = Math.min(high, state.record.ap_hi - 1);
    const points = [];
    const values = new Set([state.record[name]]);
    for (let value = low; value <= high; value++) values.add(value);
    for (const value of [...values].sort((a, b) => a - b)) {
      points.push([value, predict(model, { ...state.record, [name]: value })]);
    }
    return points;
  }

  function note(name, points) {
    const chances = points.map(([, chance]) => chance);
    const range = `For this record, the prediction runs from ${percent(Math.min(...chances))} to ${percent(Math.max(...chances))}.`;
    if ((name === "smoke" || name === "alco") && chances[1] < chances[0]) return `${range} The lower value for “Yes” is a pattern in this dataset, not a health benefit. The next section explains it.`;
    if (name === "height" || name === "weight") return `${range} BMI is recalculated at each step.`;
    return range;
  }

  function drawBars({ root, left, right, top, bottom, y, name, label, points }) {
    percentAxis(root, left, right, y);
    const step = (right - left) / points.length;
    points.forEach(([value, chance], index) => {
      const middle = left + step * (index + 0.5);
      const bar = Math.min(72, step * 0.6);
      const now = value === state.record[name];
      const tall = Math.max(y(0) - y(chance), 4);
      root.append(svg("path", {
        class: now ? "bar now" : "bar",
        d: `M${middle - bar / 2} ${y(0)}v${4 - tall}q0-4 4-4h${bar - 8}q4 0 4 4v${tall - 4}z`,
      }));
      root.append(svg("text", { class: "strong", x: middle, y: y(chance) - 8, "text-anchor": "middle" }, exact(chance)));
      root.append(svg("text", { x: middle, y: bottom + 20, "text-anchor": "middle" }, OPTIONS[name][index][1]));
      if (now) root.append(svg("text", { x: middle, y: bottom + 38, "text-anchor": "middle" }, "this record"));
      const hit = svg("rect", { x: left + step * index, y: top, width: step, height: bottom - top, fill: "transparent" });
      hit.addEventListener("pointermove", (event) => showTip(event, `${label}, ${OPTIONS[name][index][1].toLowerCase()}: ${exact(chance)}`));
      hit.addEventListener("pointerleave", hideTip);
      root.append(hit);
    });
  }

  function drawCurve({ root, width, left, right, top, bottom, y, name, label, points }) {
    const current = predict(model, state.record);
    const low = points[0][0], high = points[points.length - 1][0];
    const x = (value) => left + ((value - low) / Math.max(high - low, 1)) * (right - left);
    // Shade the values that only 1% of training records reach at each end.
    const [common0, common1] = results.common_range[name];
    if (common0 > low) root.append(svg("rect", { class: "thin", x: left, y: top, width: x(Math.min(common0, high)) - left, height: bottom - top }));
    if (common1 < high) root.append(svg("rect", { class: "thin", x: x(Math.max(common1, low)), y: top, width: right - x(Math.max(common1, low)), height: bottom - top }));
    percentAxis(root, left, right, y);
    const spacing = [1, 2, 5, 10, 20, 50].find((size) => (high - low) / size <= width / 80) || 50;
    for (let value = Math.ceil(low / spacing) * spacing; value <= high; value += spacing) {
      root.append(svg("text", { x: x(value), y: bottom + 20, "text-anchor": "middle" }, value));
    }
    root.append(svg("text", { x: right, y: bottom + 40, "text-anchor": "end" }, `${label}, ${UNITS[name]}`));
    if (common0 > low || common1 < high) {
      root.append(svg("rect", { class: "thin", x: left, y: bottom + 30, width: 12, height: 12 }));
      root.append(svg("text", { x: left + 20, y: bottom + 41 }, "little data"));
    }
    root.append(svg("line", { class: "cut-line", x1: left, x2: right, y1: y(state.cutoff), y2: y(state.cutoff) }));
    root.append(svg("path", { class: "line", d: points.map(([value, chance], i) => `${i ? "L" : "M"}${x(value).toFixed(1)} ${y(chance).toFixed(1)}`).join("") }));
    const nowX = x(state.record[name]);
    root.append(svg("circle", { class: "dot", cx: nowX, cy: y(current), r: 6 }));
    const room = nowX > left + 140;
    root.append(svg("text", { class: "strong", x: nowX + (room ? -12 : 12), y: y(current) - 10, "text-anchor": room ? "end" : "start" }, `This record, ${exact(current)}`));
    const hair = svg("line", { class: "hair", y1: top, y2: bottom, visibility: "hidden" });
    root.append(hair);
    const hit = svg("rect", { x: left, y: top, width: right - left, height: bottom - top, fill: "transparent" });
    hit.addEventListener("pointermove", (event) => {
      const box = hit.getBoundingClientRect();
      const pointed = low + ((event.clientX - box.left) / box.width) * (high - low);
      const [value, chance] = points.reduce((best, point) => (Math.abs(point[0] - pointed) < Math.abs(best[0] - pointed) ? point : best));
      hair.setAttribute("x1", x(value));
      hair.setAttribute("x2", x(value));
      hair.setAttribute("visibility", "visible");
      showTip(event, `${value} ${UNITS[name]}: ${percent(chance)}`);
    });
    hit.addEventListener("pointerleave", () => { hideTip(); hair.setAttribute("visibility", "hidden"); });
    root.append(hit);
  }

  function drawResponse() {
    const holder = $("response");
    const name = $("vary").value;
    const table = $("response-table");
    hideTip();
    $("response-values").hidden = !state.record;
    if (!state.record) {
      const message = document.createElement("p");
      message.textContent = "Correct the marked fields in the record to see this chart.";
      holder.replaceChildren(message);
      table.replaceChildren();
      $("vary-note").textContent = "";
      return;
    }
    const label = $("vary").selectedOptions[0].textContent;
    const points = varied(name);
    $("vary-note").textContent = note(name, points);
    const { root, width, height } = canvas(holder, 340, `Predicted probability as ${label.toLowerCase()} changes. ${note(name, points)}`);
    const left = 48, right = width - 16, top = 24, bottom = height - 48;
    const y = (value) => bottom - value * (bottom - top);

    const plot = { root, width, left, right, top, bottom, y, name, label, points };
    if (OPTIONS[name]) drawBars(plot);
    else drawCurve(plot);

    const every = Math.max(1, Math.ceil(points.length / 12));
    const rows = points.filter((_, index) => index % every === 0).map(([value, chance]) => {
      const shown = OPTIONS[name] ? OPTIONS[name].find(([code]) => code === value)[1] : `${value} ${UNITS[name]}`;
      return `<tr><td>${shown}</td><td>${exact(chance)}</td></tr>`;
    });
    table.innerHTML = `<thead><tr><th scope="col">${label}</th><th scope="col">Predicted probability</th></tr></thead><tbody>${rows.join("")}</tbody>`;
  }

  // Cut-off
  function drawOutcomes() {
    const [found, alarms] = results.thresholds[Math.round(state.cutoff * 100)];
    const { positives, negatives } = results;
    const group = (title, right, rightLabel, wrong, wrongLabel, total) => `
      <div class="outcome">
        <h3>${title}</h3>
        <div class="split" aria-hidden="true"><span style="width:${(right / total) * 100}%"></span><span class="wrong" style="width:${(wrong / total) * 100}%"></span></div>
        <div class="split-text"><div><b>${count(right)}</b><span>${rightLabel}, ${percent(right / total)}</span></div><div><b>${count(wrong)}</b><span>${wrongLabel}, ${percent(wrong / total)}</span></div></div>
      </div>`;
    $("outcomes").innerHTML =
      group(`${count(positives)} test records with the positive label`, found, "found", positives - found, "missed", positives) +
      group(`${count(negatives)} test records with the negative label`, negatives - alarms, "correctly left out", alarms, "false alarms", negatives);
    $("cutoff-value").textContent = state.cutoff.toFixed(2);
    $("cutoff-reset").disabled = state.cutoff === 0.5;
  }

  // Model comparison
  function drawScores() {
    const rows = [...results.models].sort((a, b) => b.test_auc - a.test_auc).map((item) => {
      const on = item.name === state.highlighted;
      return `<tr class="${on ? "on" : ""}"><td><button type="button" data-model="${item.name}" aria-pressed="${on}">${item.name}</button></td><td>${item.test_auc.toFixed(3)}</td><td>${(item.accuracy * 100).toFixed(1)}%</td></tr>`;
    });
    $("scores").innerHTML = `<thead><tr><th scope="col">Model</th><th scope="col">Test ROC-AUC</th><th scope="col">Accuracy</th></tr></thead><tbody>${rows.join("")}</tbody>`;
  }

  function drawRoc() {
    const chosen = results.models.find((item) => item.name === state.highlighted);
    const { root, width, height } = canvas($("roc"), 420, `ROC curves for five models on the test records. ${chosen.name} is highlighted, with ROC-AUC ${chosen.test_auc.toFixed(3)}.`);
    const left = 48, right = width - 16, top = 32, bottom = height - 48;
    const x = (value) => left + value * (right - left);
    const y = (value) => bottom - value * (bottom - top);
    percentAxis(root, left, right, y);
    for (const value of [0, 0.25, 0.5, 0.75, 1]) root.append(svg("text", { x: x(value), y: bottom + 20, "text-anchor": "middle" }, percent(value)));
    root.append(svg("text", { x: left, y: 16 }, "Positive records found"));
    root.append(svg("text", { x: right, y: bottom + 40, "text-anchor": "end" }, "Negative records flagged by mistake"));
    root.append(svg("line", { class: "cut-line", x1: x(0), y1: y(0), x2: x(1), y2: y(1) }));
    root.append(svg("text", { x: x(0.62), y: y(0.62) + 28 }, "guessing"));
    const path = (item) => item.tpr.map((value, i) => `${i ? "L" : "M"}${x(i / 100).toFixed(1)} ${y(value).toFixed(1)}`).join("");
    for (const item of results.models) if (item !== chosen) root.append(svg("path", { class: "line quiet", d: path(item) }));
    root.append(svg("path", { class: "line", d: path(chosen) }));
    root.append(svg("text", { class: "strong", x: x(0.42), y: y(chosen.tpr[40]) - 16, "text-anchor": "end" }, chosen.name));
    const dot = svg("circle", { class: "dot", r: 5, visibility: "hidden" });
    root.append(dot);
    const hit = svg("rect", { x: left, y: top, width: right - left, height: bottom - top, fill: "transparent" });
    hit.addEventListener("pointermove", (event) => {
      const box = hit.getBoundingClientRect();
      const index = Math.min(100, Math.max(0, Math.round(((event.clientX - box.left) / box.width) * 100)));
      dot.setAttribute("cx", x(index / 100));
      dot.setAttribute("cy", y(chosen.tpr[index]));
      dot.setAttribute("visibility", "visible");
      showTip(event, `${chosen.name}: finds ${percent(chosen.tpr[index])} at ${index}% false alarms`);
    });
    hit.addEventListener("pointerleave", () => { hideTip(); dot.setAttribute("visibility", "hidden"); });
    root.append(hit);
  }

  function showFacts() {
    const auc = Object.fromEntries(results.models.map((item) => [item.name, item.test_auc]));
    const facts = {
      "smoke-lower": percent(results.share_lowered.smoke),
      "alco-lower": percent(results.share_lowered.alco),
      "smoke-yes": percent(results.smoking_label_rate[1]),
      "smoke-no": percent(results.smoking_label_rate[0]),
      gap: (auc.CatBoost - auc["Logistic Regression"]).toFixed(3),
    };
    document.querySelectorAll("[data-fact]").forEach((node) => { node.textContent = facts[node.dataset.fact]; });
  }

  // Events
  function update() {
    const record = readForm();
    const errors = validate(record);
    showErrors(errors);
    $("bmi").textContent = errors.height || errors.weight ? "–" : bmi(record).toFixed(1);
    state.record = Object.keys(errors).length ? null : record;
    document.querySelectorAll("[data-example]").forEach((button) => {
      const example = EXAMPLES[button.dataset.example];
      button.setAttribute("aria-pressed", String(Object.keys(example).every((name) => example[name] === record[name])));
    });
    showResult();
    drawResponse();
  }
  function setCutoff(value) {
    state.cutoff = value;
    $("cutoff").value = value;
    showResult();
    drawResponse();
    drawOutcomes();
  }
  $("record").addEventListener("input", update);
  $("record").addEventListener("submit", (event) => event.preventDefault());
  $("record").addEventListener("click", (event) => {
    const example = event.target.dataset.example;
    if (example) { fillForm(EXAMPLES[example]); update(); }
  });
  $("vary").addEventListener("change", drawResponse);
  $("cutoff").addEventListener("input", (event) => setCutoff(Number(event.target.value)));
  $("cutoff-reset").addEventListener("click", () => { setCutoff(0.5); $("cutoff").focus(); });
  $("scores").addEventListener("click", (event) => {
    const name = event.target.dataset.model;
    if (!name) return;
    state.highlighted = name;
    drawScores();
    drawRoc();
    document.querySelector(`[data-model="${name}"]`).focus();
  });
  let lastWidth = innerWidth;
  addEventListener("resize", () => {
    if (innerWidth === lastWidth) return;
    lastWidth = innerWidth;
    drawResponse();
    drawRoc();
  });

  fillForm(EXAMPLES.mixed);
  // Browsers may restore the slider after a reload, so set it here too.
  $("cutoff").value = state.cutoff;
  showFacts();
  update();
  drawOutcomes();
  drawScores();
  drawRoc();
})();
