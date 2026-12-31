"use strict";
(function () {
  const data = window.SITE_DATA;

  function el(tag, props, ...children) {
    const node = Object.assign(document.createElement(tag), props || {});
    node.append(...children.filter((c) => c !== null && c !== undefined));
    return node;
  }
  const link = (text, path) => el("a", { href: data.repo_url + path }, text);
  const fixed = (v, digits) => (v === null || v === undefined ? "n/a" : v.toFixed(digits));
  const row = (cells, tag) => el("tr", null, ...cells.map((c) => el(tag || "td", null, c)));
  const table = (head, rows) =>
    el("div", { className: "scroll" }, el("table", null, el("thead", null, row(head, "th")), el("tbody", null, ...rows)));

  function select(id, label, options) {
    const node = el("select", { id }, ...options.map(([value, text]) => el("option", { value }, text)));
    return { node, wrapper: el("label", { htmlFor: id }, label, node) };
  }

  function renderCohort(cohort) {
    const id = (name) => cohort.id + "-" + name;
    const model = select(id("model"), "Model", cohort.models.map((m, i) => [String(i), m.name]));
    const quant = select(id("quant"), "Quantization", []);
    const workload = cohort.rule === "workload";
    const budgets = workload ? ["2", "4"] : ["6", "8", "12", "16", "24"];
    const budget = select(id("budget"), "GPU memory budget", budgets.map((b) => [b, b + (workload ? " GiB" : " GB")]));
    const context = workload ? select(id("context"), "Context", [["8192", "8k"], ["32768", "32k"]]) : null;
    const task = workload ? select(id("workload"), "Workload", data.workloads.map((w, i) => [String(i), w])) : null;

    const detail = el("div", { id: id("detail") });
    const pick = el("p", { className: "pick", id: id("pick") });

    const current = () => cohort.models[Number(model.node.value)];

    function fillQuants() {
      quant.node.replaceChildren(...current().quants.map((q) => el("option", { value: q.quant }, q.quant)));
    }

    function drawDetail() {
      const m = current();
      const q = m.quants.find((x) => x.quant === quant.node.value);
      const ref = m.quants[0];
      const summary = table(
        ["Selected", "File GB", "CUDA buffers 8k (MiB)", "CUDA buffers 32k (MiB)", "Decode tok/s", "Prefill tok/s", "Macro accuracy %"],
        [row([q.quant, fixed(q.size_gb, 2), fixed(q.vram_8k, 1), fixed(q.vram_32k, 1), fixed(q.tg128, 1), fixed(q.pp512, 1), fixed(q.macro, 2)])]
      );
      const tasks = table(
        ["Task category", "Accuracy %", "Correct / items", ref.quant + " reference %", "Change (pp)"],
        data.suites.map((name, i) =>
          row([name, fixed(q.scores[i], 2), q.passed[i] + " / " + q.items[i], fixed(ref.scores[i], 2), fixed(100 * (q.passed[i] - ref.passed[i]) / q.items[i], 2)])
        )
      );
      const all = table(
        ["Quant", "8k MiB", "32k MiB", "tok/s", ...data.suites, "Macro %"],
        m.quants.map((x) => {
          const tr = row([x.quant, fixed(x.vram_8k, 0), fixed(x.vram_32k, 0), fixed(x.tg128, 1), ...x.scores.map((s) => fixed(s, 1)), fixed(x.macro, 2)]);
          if (x === q) tr.className = "selected";
          return tr;
        })
      );
      detail.replaceChildren(
        summary,
        el("h3", null, "Accuracy by task category"),
        tasks,
        el("h3", null, "All quantizations of " + m.name),
        all,
        el("p", { className: "small" }, "Report: ", link(m.report, m.report))
      );
    }

    function drawPick() {
      const m = current();
      const b = budget.node.value;
      if (workload) {
        const found = m.picks[context.node.value][b][Number(task.node.value)];
        pick.textContent = found
          ? "Top pick under these illustrative weights: " + found.quant + " (weighted accuracy " + found.accuracy.toFixed(2) + "%). A retrospective exercise that can change with the item mix, not a general recommendation."
          : "No quantization of this model fits this budget.";
      } else {
        const found = m.picks[b];
        const drop = m.drop ? "Quality drops at " + m.drop.quant + " (" + m.drop.suite + " hit hardest)." : "No quality drop among tested quantizations.";
        pick.textContent = (found ? "Recommended: " + found + " at 8k context. " : "No quantization of this model fits this budget. ") + drop;
      }
    }

    model.node.addEventListener("change", () => { fillQuants(); drawDetail(); drawPick(); });
    quant.node.addEventListener("change", drawDetail);
    for (const control of [budget, context, task]) {
      if (control) control.node.addEventListener("change", drawPick);
    }

    const rule = workload
      ? ["Rule: among quants whose measured buffers plus 512 MiB fit, take the fastest within 1 point of the best weighted accuracy. ",
         "Weights (coding, math, reasoning, long context, tools, instructions): balanced 1,1,1,1,1,1; code/numeric 3,3,3,1,1,1; tool/document 1,1,1,3,3,3. These are illustrative. Source: ",
         link("workload priorities", "reports/workload-priority-choice.md"), "."]
      : ["Rule: the smallest file within 1 point of the best retained quality that fits, leaving 0.5 GB spare, at 8k context. ",
         "The repository states no workload-weighted rule for this cohort. Source: ", link("README", "README.md"), "."];

    const section = el(
      "section", { id: cohort.id },
      el("h2", null, cohort.title),
      el("span", { className: "label" }, cohort.label),
      el("p", null, cohort.note),
      el("p", { className: "small" },
        cohort.checkpoints + (cohort.checkpoints === 1 ? " checkpoint, " : " checkpoints, ") + cohort.configurations + " configurations, " + cohort.outcomes.toLocaleString("en-US") + " task outcomes. ",
        ...cohort.links.flatMap(([text, path]) => [link(text, path), " "])),
      el("div", { className: "controls" }, model.wrapper, quant.wrapper),
      detail,
      el("h3", null, "Recommendation by hardware" + (workload ? " and workload" : "")),
      el("div", { className: "controls" }, budget.wrapper, context && context.wrapper, task && task.wrapper),
      pick,
      el("p", { className: "small" }, ...rule, " A fit of measured CUDA buffers is not a guarantee of fit or speed on another card.")
    );
    document.getElementById("cohorts").append(section);
    fillQuants();
    drawDetail();
    drawPick();
  }

  const t = data.totals;
  document.getElementById("totals").textContent =
    "Comparable six-suite data: " + t.checkpoints + " checkpoints, " + t.configurations + " configurations, " +
    t.outcomes.toLocaleString("en-US") + " task outcomes. The historical ladder is not counted.";
  data.cohorts.forEach(renderCohort);
  document.getElementById("exclusions").append(
    ...data.exclusions.map(([name, why, path]) => el("li", null, name + ": " + why + " ", link("source", path)))
  );
  document.getElementById("reports").append(...data.reports.map(([text, path]) => el("li", null, link(text, path))));
})();
