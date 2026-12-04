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
    {"group": "Understanding-centric MLLMs"},
    ["GPT-5.2", "-", "71.6", "20.8", "53.2", "56.4", "50.5", "42.5", "26.0", "39.5", "69.5", "48.0", "83.5", "58.5", "52.5"],
    ["Gemini-3.1-Pro", "-", "74.0", "18.0", "68.8", "58.0", "54.7", "72.0", "20.0", "51.0", "70.5", "52.0", "81.5", "64.0", "58.7"],
    ["Gemini-3.0-Flash", "-", "69.2", "18.4", "65.6", "53.6", "51.7", "51.5", "22.0", "38.5", "67.5", "45.5", "84.5", "58.0", "52.5"],
    ["Qwen3-VL", "2B", "42.8", "10.4", "14.8", "4.8", "18.2", "2.5", "14.0", "3.5", "34.0", "23.5", "83.5", "35.5", "28.1"],
    ["Qwen3-VL", "8B", "50.8", "14.0", "41.2", "17.2", "30.8", "19.0", "17.0", "10.5", "53.5", "35.0", "81.0", "44.5", "37.2"],
    ["InternVL3.5", "2B", "31.2", "10.4", "16.8", "20.0", "19.6", "10.0", "21.0", "20.0", "27.5", "35.0", "77.0", "41.5", "33.1"],
    ["InternVL3.5", "8B", "33.2", "10.4", "25.2", "18.4", "21.8", "3.5", "23.5", "18.5", "31.5", "33.5", "77.0", "39.5", "32.4"],
    ["Qwen2.5-VL", "72B", "43.2", "18.0", "25.2", "28.4", "28.7", "14.5", "23.5", "28.0", "43.5", "38.5", "83.5", "50.0", "40.2"],
    {"group": "General ULMMs"},
    ["Chameleon", "7B", "19.6", "3.2", "6.4", "11.2", "10.1", "5.0", "9.0", "5.0", "8.5", "6.5", "23.5", "13.0", "10.1"],
    ["Anole", "7B", "14.0", "2.0", "5.6", "10.4", "8.0", "5.5", "8.5", "5.0", "6.0", "7.0", "20.5", "12.0", "9.2"],
    ["Janus-Pro", "1B", "31.2", "4.8", "4.8", "18.0", "14.7", "6.0", "10.5", "9.5", "10.5", "14.5", "74.0", "29.0", "22.0"],
    ["Janus-Pro", "7B", "34.0", "9.2", "8.8", "22.4", "18.6", "4.0", "10.0", "17.0", "7.5", "17.0", "73.5", "32.5", "23.1"],
    ["OmniGen2", "7B", "27.2", "1.2", "11.6", "11.2", "12.8", "0.5", "14.0", "3.5", "16.5", "16.5", "78.0", "30.5", "22.8"],
    ["Bagel", "14B", "44.0", "10.4", "32.4", "14.4", "25.3", "15.5", "21.5", "16.0", "37.5", "35.5", "82.0", "44.0", "36.0"],
    ["Emu3.5", "34B", "12.4", "3.2", "6.4", "9.6", "7.9", "3.5", "28.5", "4.0", "17.0", "15.0", "23.0", "21.5", "16.1"],
    {"group": "Latent Interleaved Reasoning Models"},
    ["Monet", "7B", "52.0", "12.4", "15.6", "23.2", "25.8", "0.5", "27.5", "22.5", "18.0", "30.0", "80.0", "37.0", "30.8"],
    ["Mirage", "8B", "3.2", "2.0", "9.2", "10.8", "6.3", "1.0", "19.0", "3.5", "28.5", "22.5", "12.5", "25.0", "16.0"],
    ["VPT-Det", "2B", "38.4", "1.6", "6.0", "22.4", "17.1", "8.0", "28.0", "9.5", "13.5", "21.0", "79.5", "39.0", "28.4"],
    {"group": "Explicit Interleaved Reasoning ULMMs"},
    ["Bagel-Zebra-CoT", "14B", "-", "-", "-", "-", "-", "9.0", "15.0", "20.5", "29.0", "31.5", "88.5", "46.0", "34.2"],
    ["ThinkMorph", "14B", "47.2", "11.2", "24.4", "18.0", "25.2", "20.0", "19.5", "28.0", "42.0", "26.5", "81.5", "46.5", "37.7"],
    ["DeltaV", "2B", "67.2", "18.4", "25.2", "36.0", "36.7", "50.0", "42.0", "66.0", "35.0", "38.0", "85.5", "56.5", "53.3", "vimo"]
  ];

  const understandingColumns = [{"key": "model", "label": "Model"}, {"key": "params", "label": "#Param"}, {"key": "vstar", "label": "VStar"}, {"key": "emma", "label": "EMMA"}, {"key": "chartqa", "label": "ChartQA"}, {"key": "visulogic", "label": "VisuLogic"}, {"key": "mmbench", "label": "MMBench"}, {"key": "mmep", "label": "MME-P"}];

  const understandingRows = [
    {"group": "Understanding-centric MLLMs"},
    ["Qwen3-VL", "2B", "71.7", "21.6", "77.3", "11.5", "77.5", "1481.6"],
    ["Qwen3-VL", "8B", "83.8", "30.5", "83.4", "22.5", "85.8", "1729.0"],
    ["InternVL3.5", "2B", "68.1", "10.1", "80.8", "26.0", "78.2", "1552.0"],
    ["InternVL3.5", "8B", "69.1", "15.2", "86.3", "29.7", "82.7", "1687.6"],
    {"group": "General ULMMs"},
    ["Chameleon", "7B", "32.5", "8.6", "4.0", "4.5", "6.5", "573.4"],
    ["Anole", "7B", "34.0", "6.7", "3.8", "3.7", "5.8", "510.8"],
    ["Janus-Pro", "1B", "43.5", "19.2", "37.9", "25.0", "60.2", "1397.5"],
    ["Janus-Pro", "7B", "39.3", "21.6", "44.0", "17.5", "66.7", "1509.4"],
    ["OmniGen2", "7B", "41.4", "14.7", "14.3", "0.1", "76.4", "1588.1"],
    ["Bagel", "14B", "70.2", "28.7", "79.8", "28.9", "83.8", "1664.7"],
    ["Emu3.5", "34B", "-", "-", "5.6", "11.4", "10.9", "808.9"],
    {"group": "Latent Interleaved Reasoning Models"},
    ["Monet", "7B", "75.9", "22.0", "52.0", "10.6", "71.9", "1636.6"],
    ["Mirage", "8B", "13.6", "14.0", "2.8", "0.4", "12.1", "549.3"],
    ["VPT-Det", "2B", "43.5", "20.1", "19.1", "25.6", "73.3", "1516.5"],
    {"group": "Explicit Interleaved Reasoning ULMMs"},
    ["Bagel-Zebra-CoT", "14B", "64.9", "20.6", "42.1", "0.0", "74.6", "1647.0"],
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
      if (row.group) {
        tr.classList.add("vimo-model-group");
        const cell = el("td", "", row.group);
        cell.colSpan = options.columns.length;
        tr.appendChild(cell);
        tbody.appendChild(tr);
        return;
      }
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
      "Final-answer accuracy (%). Struct-CoT: 1,400 test samples; Zebra-CoT: 1,000. Bagel-Zebra-CoT is omitted on Zebra-CoT because its training data include the test split."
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
