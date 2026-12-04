(function () {
  const methodText = [
    "DeltaV interleaves textual reasoning with an initial visual state and compact, history-conditioned visual updates encoded by VU-Tok.",
    "VU-Router assigns training budgets from temporal visual variation and reconstruction gains. At inference, DeltaV generates each update until a visual end token; intermediate images can be decoded for visualization."
  ];

  const reasoningAblation = {
    columns: ["Setting", "Zebra-CoT", "Struct-CoT", "VStar", "EMMA", "ChartQA", "VisuLogic", "Avg.", "MMBench", "MME-P"],
    rows: [
      ["Qwen3-VL-2B", "18.2", "28.1", "71.7", "21.6", "77.3", "11.5", "38.1", "77.5", "1481.6"],
      ["Text-only", "33.6", "47.1", "70.7", "23.9", "49.6", "23.1", "41.3", "77.6", "1462.1"],
      ["Latent", "36.3", "44.6", "67.5", "20.9", "71.3", "24.9", "44.3", "74.7", "1432.0"],
      ["Full-image", "32.3", "47.4", "71.2", "24.5", "75.7", "19.9", "45.2", "78.2", "1498.0"],
      ["Visual-update (DeltaV)", "36.7", "53.3", "74.9", "25.4", "77.8", "26.5", "49.1", "78.5", "1525.5"]
    ],
    best: new Set(["Zebra-CoT", "Struct-CoT", "VStar", "EMMA", "ChartQA", "VisuLogic", "Avg.", "MMBench", "MME-P"].map((column) => "Visual-update (DeltaV)|" + column))
  };

  function clean(text) {
    return (text || "").replace(/\s+/g, " ").trim();
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function findHeadingBlock(title) {
    const heading = Array.from(document.querySelectorAll(".mdx-content h2"))
      .find((node) => clean(node.textContent) === title);
    if (!heading) return null;
    return heading.closest("p") || heading;
  }

  function replaceRange(start, end, replacement) {
    if (!start || !end || start.parentNode !== end.parentNode) return false;
    const parent = start.parentNode;
    let node = start;
    while (node && node !== end) {
      const next = node.nextSibling;
      parent.removeChild(node);
      node = next;
    }
    parent.insertBefore(replacement, end);
    return true;
  }

  function buildHeading(title) {
    const header = el("div", "vimo-paper-heading");
    header.appendChild(el("h2", "", title));
    return header;
  }

  function buildFigure(options) {
    const figure = el("figure", "vimo-paper-figure " + (options.className || ""));
    const img = el("img", "", "");
    img.src = options.src;
    img.alt = options.alt;
    img.loading = "lazy";
    figure.appendChild(img);

    if (options.caption) {
      figure.appendChild(el("figcaption", "", options.caption));
    }

    return figure;
  }

  function buildTable(data) {
    const table = el("table", "vimo-paper-table !mt-0");
    const thead = el("thead");
    const headRow = el("tr");

    data.columns.forEach((column, index) => {
      const th = el("th", index === 0 ? "vimo-paper-setting" : "", column);
      th.scope = "col";
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = el("tbody");
    data.rows.forEach((row) => {
      const tr = el("tr");
      data.columns.forEach((column, index) => {
        const td = el("td", index === 0 ? "vimo-paper-setting" : "", row[index]);
        if (index > 0 && data.best.has(row[0] + "|" + column)) {
          const span = el("span", "font-semibold", row[index]);
          td.textContent = "";
          td.appendChild(span);
        }
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);

    return table;
  }

  function buildTableBlock(title, data, note) {
    const block = el("div", "vimo-paper-table-block vimo-paper-wide");
    block.appendChild(el("h3", "vimo-paper-table-title", title));

    const scroll = el("div", "overflow-x-auto pb-4 scrollbar-thin");
    const container = el("div", "table-container !mt-0 vimo-paper-table-container");
    container.appendChild(buildTable(data));
    scroll.appendChild(container);
    block.appendChild(scroll);

    if (note) {
      block.appendChild(el("p", "vimo-paper-note", note));
    }
    return block;
  }

  function buildMethodSection() {
    const section = el("section", "vimo-paper-section vimo-method-section");
    section.id = "vimo-method-section";
    section.appendChild(buildHeading("Method"));

    const copy = el("div", "vimo-paper-copy");
    methodText.forEach((paragraph) => copy.appendChild(el("p", "", paragraph)));
    copy.appendChild(el("div", "vimo-paper-equation", "Y = {Z0, X0, \u0394Z1, X1, \u0394Z2, ...}"));
    section.appendChild(copy);

    section.appendChild(buildFigure({
      className: "vimo-method-figure",
      src: "/static/media/vimo-method.png?v=20261204",
      alt: "Overview of DeltaV visual state update modeling",
      caption: "VU-Tok encodes the initial visual state and subsequent updates. DeltaV generates text and visual updates autoregressively."
    }));

    return section;
  }

  function buildEmergingSection() {
    const section = el("section", "vimo-paper-section vimo-emerging-section");
    section.id = "vimo-emerging-section";
    section.appendChild(buildHeading("Analysis"));

    section.appendChild(buildTableBlock(
      "Comparison of Reasoning Paradigms",
      reasoningAblation,
      "Fine-tuned variants share initialization, training data, and training steps. Avg.: six reasoning benchmarks."
    ));

    return section;
  }

  function installMethodSection() {
    if (document.querySelector("#vimo-method-section")) return true;
    const start = findHeadingBlock("Method");
    const end = findHeadingBlock("Emerging Properties");
    return replaceRange(start, end, buildMethodSection());
  }

  function installEmergingSection() {
    if (document.querySelector("#vimo-emerging-section")) return true;
    const start = findHeadingBlock("Emerging Properties");
    const end = document.querySelector("#benchmark");
    return replaceRange(start, end, buildEmergingSection());
  }

  function installDatasetSection() {
    if (document.querySelector("#vimo-dataset-section")) return true;
    const method = document.querySelector("#vimo-method-section");
    if (!method) return false;

    const section = el("section", "vimo-paper-section");
    section.id = "vimo-dataset-section";
    section.appendChild(buildHeading("Struct-CoT"));
    const figure = buildFigure({
      src: "/static/media/structcot-overview.png",
      alt: "Struct-CoT dataset comparison and task distribution",
      caption: "Struct-CoT compared with existing interleaved reasoning datasets, with 44 task domains across seven categories."
    });
    const image = figure.querySelector("img");
    const link = el("a");
    link.setAttribute("href", "/static/media/structcot-overview.png");
    link.target = "_blank";
    link.rel = "noopener";
    link.setAttribute("aria-label", "View the Struct-CoT overview at full resolution");
    image.replaceWith(link);
    link.appendChild(image);
    section.appendChild(figure);
    method.insertAdjacentElement("afterend", section);
    return true;
  }

  function installPaperSections() {
    const methodReady = installMethodSection();
    const emergingReady = installEmergingSection();
    const datasetReady = installDatasetSection();
    return methodReady && emergingReady && datasetReady;
  }

  function start() {
    if (installPaperSections()) return;

    let attempts = 0;
    const timer = window.setInterval(() => {
      attempts += 1;
      if (installPaperSections() || attempts > 100) {
        window.clearInterval(timer);
      }
    }, 100);

    const root = document.querySelector("#root");
    if (root) {
      const observer = new MutationObserver(() => installPaperSections());
      observer.observe(root, { childList: true, subtree: true });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start, { once: true });
  } else {
    start();
  }
})();
