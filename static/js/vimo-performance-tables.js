(function () {
  const reasoningColumns = [
    { key: "model", label: "Model" },
    { key: "params", label: "#Param" },
    { key: "z2d", label: "2D", group: "Zebra-CoT" },
    { key: "z3d", label: "3D", group: "Zebra-CoT" },
    { key: "zscience", label: "Science", group: "Zebra-CoT" },
    { key: "zstrategy", label: "Strategy", group: "Zebra-CoT" },
    { key: "zoverall", label: "Overall", group: "Zebra-CoT" },
    { key: "sstrategy", label: "Strategy Planning", group: "Struct-CoT" },
    { key: "sspatial", label: "Spatial Planning", group: "Struct-CoT" },
    { key: "slogic", label: "Logic", group: "Struct-CoT" },
    { key: "smath", label: "Math", group: "Struct-CoT" },
    { key: "sscience", label: "Science", group: "Struct-CoT" },
    { key: "svisual", label: "Visual Search", group: "Struct-CoT" },
    { key: "sjigsaw", label: "Jigsaw Restoration", group: "Struct-CoT" },
    { key: "soverall", label: "Overall", group: "Struct-CoT" }
  ];

  const reasoningRows = [
    ["GPT-5.2", "-", "71.6", "20.8", "53.2", "56.4", "50.5", "42.5", "26.0", "39.5", "69.5", "48.0", "83.5", "58.5", "52.5"],
    ["Gemini-3.1-Pro", "-", "74.0", "18.0", "68.8", "58.0", "54.7", "72.0", "20.0", "51.0", "70.5", "52.0", "81.5", "64.0", "58.7"],
    ["Qwen3-VL", "2B", "42.8", "10.4", "14.8", "4.8", "18.2", "2.5", "14.0", "3.5", "34.0", "23.5", "83.5", "35.5", "28.1"],
    ["Qwen3-VL", "8B", "50.8", "14.0", "41.2", "17.2", "30.8", "19.0", "17.0", "10.5", "53.5", "35.0", "81.0", "44.5", "37.2"],
    ["InternVL3.5", "8B", "33.2", "10.4", "25.2", "18.4", "21.8", "3.5", "23.5", "18.5", "31.5", "33.5", "77.0", "39.5", "32.4"],
    ["Bagel", "14B", "44.0", "10.4", "32.4", "14.4", "25.3", "15.5", "21.5", "16.0", "37.5", "35.5", "82.0", "44.0", "36.0"],
    ["Monet", "7B", "52.0", "12.4", "15.6", "23.2", "25.8", "0.5", "27.5", "22.5", "18.0", "30.0", "80.0", "37.0", "30.8"],
    ["ThinkMorph", "14B", "47.2", "11.2", "24.4", "18.0", "25.2", "20.0", "19.5", "28.0", "42.0", "26.5", "81.5", "46.5", "37.7"],
    ["DeltaV", "2B", "67.2", "18.4", "25.2", "36.0", "36.7", "50.0", "42.0", "66.0", "35.0", "38.0", "85.5", "56.5", "53.3", "vimo"]
  ];

  const understandingColumns = [{"key": "model", "label": "Model"}, {"key": "params", "label": "#Param"}, {"key": "vstar", "label": "VStar"}, {"key": "emma", "label": "EMMA"}, {"key": "chartqa", "label": "ChartQA"}, {"key": "visulogic", "label": "VisuLogic"}, {"key": "mmbench", "label": "MMBench"}, {"key": "mmep", "label": "MME-P"}];

  const understandingRows = [
    ["Qwen3-VL", "2B", "71.7", "21.6", "77.3", "11.5", "77.5", "1481.6"],
    ["Qwen3-VL", "8B", "83.8", "30.5", "83.4", "22.5", "85.8", "1729.0"],
    ["InternVL3.5", "8B", "69.1", "15.2", "86.3", "29.7", "82.7", "1687.6"],
    ["Bagel", "14B", "70.2", "28.7", "79.8", "28.9", "83.8", "1664.7"],
    ["Monet", "7B", "75.9", "22.0", "52.0", "10.6", "71.9", "1636.6"],
    ["ThinkMorph", "14B", "64.4", "22.4", "85.0", "6.5", "78.0", "1477.4"],
    ["DeltaV", "2B", "74.9", "25.4", "77.8", "26.5", "78.5", "1525.5", "vimo"]
  ];

  const reasoningBest = new Set();
  const understandingBest = new Set();

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function renderCell(row, columns, index, bestCells, tag) {
    const cell = el(tag || "td", "", row[index]);
    const key = columns[index].key;
    const model = row[0];

    if (index === 0 || index === 1) {
      cell.classList.add("vimo-sticky-col");
    }
    if (index === 0) {
      cell.classList.add("vimo-model-cell");
    }
    if (bestCells.has(model + "|" + row[1] + "|" + key)) {
      const span = el("span", "font-semibold", row[index]);
      cell.textContent = "";
      cell.appendChild(span);
    }
    return cell;
  }

  function buildGroupedHeader(table, columns) {
    const thead = el("thead");
    const groupRow = el("tr", "vimo-table-group-row");

    const modelHead = el("th", "vimo-sticky-col", "Model");
    modelHead.scope = "col";
    modelHead.rowSpan = 2;
    groupRow.appendChild(modelHead);

    const paramHead = el("th", "vimo-sticky-col", "#Param");
    paramHead.scope = "col";
    paramHead.rowSpan = 2;
    groupRow.appendChild(paramHead);

    const zebraHead = el("th", "", "Zebra-CoT");
    zebraHead.scope = "colgroup";
    zebraHead.colSpan = 5;
    groupRow.appendChild(zebraHead);

    const structHead = el("th", "", "Struct-CoT");
    structHead.scope = "colgroup";
    structHead.colSpan = 8;
    groupRow.appendChild(structHead);

    const subRow = el("tr", "vimo-table-sub-row");
    columns.slice(2).forEach((column) => {
      const th = el("th", "", column.label);
      th.scope = "col";
      subRow.appendChild(th);
    });

    thead.appendChild(groupRow);
    thead.appendChild(subRow);
    table.appendChild(thead);
  }

  function buildFlatHeader(table, columns) {
    const thead = el("thead");
    const row = el("tr");
    columns.forEach((column, index) => {
      const th = el("th", index < 2 ? "vimo-sticky-col" : "", column.label);
      th.scope = "col";
      row.appendChild(th);
    });
    thead.appendChild(row);
    table.appendChild(thead);
  }

  function buildTable(options) {
    const table = el("table", "vimo-benchmark-table !mt-0");
    if (options.grouped) {
      buildGroupedHeader(table, options.columns);
    } else {
      buildFlatHeader(table, options.columns);
    }

    const tbody = el("tbody");
    options.rows.forEach((row) => {
      const tr = el("tr");
      const marker = row[options.columns.length];
      if (marker === "group-start") tr.classList.add("vimo-group-start");
      if (marker === "vimo") tr.classList.add("vimo-row-highlight");

      options.columns.forEach((_, index) => {
        tr.appendChild(renderCell(row, options.columns, index, options.bestCells));
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    return table;
  }

  function buildTableBlock(title, table, note) {
    const block = el("div", "mb-12");
    const heading = el("h3", "text-xl md:text-2xl font-medium mb-6 text-center text-gray-800", title);
    const wrapper = el("div", "mt-6");
    const scroll = el("div", "overflow-x-auto pb-4 scrollbar-thin");
    const container = el("div", "table-container !mt-0 vimo-table-container");

    container.appendChild(table);
    scroll.appendChild(container);
    wrapper.appendChild(scroll);
    block.appendChild(heading);
    block.appendChild(wrapper);

    if (note) {
      block.appendChild(el("div", "text-xs text-gray-500 text-center mt-1 vimo-table-note", note));
    }

    return block;
  }

  function buildBenchmarkContent() {
    const container = el("div", "container mx-auto");
    const title = el("div", "text-center mb-10");
    title.appendChild(el("h2", "text-2xl md:text-3xl font-medium mb-4 text-gray-900", "Benchmark"));
    container.appendChild(title);

    container.appendChild(buildTableBlock(
      "Multimodal Reasoning",
      buildTable({
        columns: reasoningColumns,
        rows: reasoningRows,
        grouped: true,
        bestCells: reasoningBest
      }),
      "Selected models; final-answer accuracy (%). Struct-CoT: 1,400 test samples; Zebra-CoT: 1,000."
    ));

    container.appendChild(buildTableBlock(
      "External Reasoning and Understanding",
      buildTable({
        columns: understandingColumns,
        rows: understandingRows,
        grouped: false,
        bestCells: understandingBest
      })
    ));

    return container;
  }

  function installBenchmarkTables() {
    const benchmark = document.querySelector("#benchmark");
    if (!benchmark || benchmark.dataset.vimoBenchmark === "true") return false;
    benchmark.textContent = "";
    benchmark.dataset.vimoBenchmark = "true";
    benchmark.appendChild(buildBenchmarkContent());
    return true;
  }

  function start() {
    if (installBenchmarkTables()) return;

    let attempts = 0;
    const timer = window.setInterval(() => {
      attempts += 1;
      if (installBenchmarkTables() || attempts > 100) {
        window.clearInterval(timer);
      }
    }, 100);

    const root = document.querySelector("#root");
    if (root) {
      const observer = new MutationObserver(() => installBenchmarkTables());
      observer.observe(root, { childList: true, subtree: true });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start, { once: true });
  } else {
    start();
  }
})();
