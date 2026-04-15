const state = {
  samples: [],
  selectedSample: null,
  trace: [],
  history: [],
  animationTimer: null,
};

const els = {
  hiddenLayers: document.querySelector("#hiddenLayers"),
  activation: document.querySelector("#activation"),
  initializer: document.querySelector("#initializer"),
  epochs: document.querySelector("#epochs"),
  epochOutput: document.querySelector("#epochOutput"),
  learningRate: document.querySelector("#learningRate"),
  lrOutput: document.querySelector("#lrOutput"),
  algorithm: document.querySelector("#algorithm"),
  batchSize: document.querySelector("#batchSize"),
  sampleCount: document.querySelector("#sampleCount"),
  speed: document.querySelector("#speed"),
  classifyBtn: document.querySelector("#classifyBtn"),
  trainBtn: document.querySelector("#trainBtn"),
  resetNetwork: document.querySelector("#resetNetwork"),
  statusLine: document.querySelector("#statusLine"),
  architectureTitle: document.querySelector("#architectureTitle"),
  networkSvg: document.querySelector("#networkSvg"),
  sampleStrip: document.querySelector("#sampleStrip"),
  selectedPreview: document.querySelector("#selectedPreview"),
  sampleLabel: document.querySelector("#sampleLabel"),
  sampleName: document.querySelector("#sampleName"),
  predictionValue: document.querySelector("#predictionValue"),
  probabilityList: document.querySelector("#probabilityList"),
  lossValue: document.querySelector("#lossValue"),
  accuracyValue: document.querySelector("#accuracyValue"),
  epochValue: document.querySelector("#epochValue"),
  historyChart: document.querySelector("#historyChart"),
  parameterBars: document.querySelector("#parameterBars"),
  paramCaption: document.querySelector("#paramCaption"),
};

function networkLayers() {
  const hidden = els.hiddenLayers.value
    .split(",")
    .map((part) => Number.parseInt(part.trim(), 10))
    .filter((value) => Number.isFinite(value) && value > 0)
    .slice(0, 4)
    .map((value) => Math.max(4, Math.min(value, 96)));
  return [784, ...(hidden.length ? hidden : [56, 36]), 10];
}

function payload() {
  return {
    sampleId: state.selectedSample?.id,
    hiddenLayers: networkLayers().slice(1, -1),
    activation: els.activation.value,
    initializer: els.initializer.value,
    epochs: Number.parseInt(els.epochs.value, 10),
    learningRate: Number.parseFloat(els.learningRate.value),
    algorithm: els.algorithm.value,
    batchSize: Number.parseInt(els.batchSize.value, 10),
    sampleCount: Number.parseInt(els.sampleCount.value, 10),
    seed: 7,
  };
}

function setStatus(message) {
  els.statusLine.textContent = message;
}

function setBusy(isBusy) {
  document.body.classList.toggle("is-busy", isBusy);
}

function updateControlLabels() {
  els.epochOutput.value = `${els.epochs.value} epochs`;
  els.lrOutput.value = Number.parseFloat(els.learningRate.value).toFixed(3);
  els.architectureTitle.textContent = networkLayers()
    .map((value, index) => (index === 0 ? "784" : value))
    .join(" \u2192 ");
  renderNetwork(state.trace);
}

function svgEl(name, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
  return node;
}

function layerDisplayCounts(layers) {
  return layers.map((count, index) => {
    if (index === 0) return 16;
    if (index === layers.length - 1) return 10;
    return Math.min(count, 18);
  });
}

function renderNetwork(trace = []) {
  const layers = networkLayers();
  const displayCounts = layerDisplayCounts(layers);
  const width = Math.max(720, els.networkSvg.clientWidth || 720);
  const height = Math.max(360, els.networkSvg.clientHeight || 420);
  const paddingX = 58;
  const paddingY = 56;
  const layerGap = (width - paddingX * 2) / Math.max(1, layers.length - 1);

  els.networkSvg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  els.networkSvg.innerHTML = "";

  const coordinates = displayCounts.map((count, layerIndex) => {
    const x = paddingX + layerGap * layerIndex;
    const gap = (height - paddingY * 2) / Math.max(1, count - 1);
    return Array.from({ length: count }, (_, neuronIndex) => ({
      x,
      y: paddingY + gap * neuronIndex,
      layerIndex,
      neuronIndex,
    }));
  });

  for (let layerIndex = 0; layerIndex < coordinates.length - 1; layerIndex += 1) {
    coordinates[layerIndex].forEach((from, fromIndex) => {
      coordinates[layerIndex + 1].forEach((to, toIndex) => {
        if ((fromIndex + toIndex) % Math.ceil(Math.max(1, coordinates[layerIndex].length / 8)) !== 0) return;
        els.networkSvg.appendChild(
          svgEl("line", {
            class: "link-line",
            "data-layer": layerIndex,
            x1: from.x,
            y1: from.y,
            x2: to.x,
            y2: to.y,
          }),
        );
      });
    });
  }

  coordinates.forEach((layer, layerIndex) => {
    const label = layerIndex === 0 ? "input pixels" : layerIndex === coordinates.length - 1 ? "digits" : `${layers[layerIndex]} ${els.activation.value}`;
    els.networkSvg.appendChild(
      svgEl("text", {
        class: "layer-label",
        x: layer[0].x,
        y: 24,
      }),
    ).textContent = label;

    layer.forEach((point, neuronIndex) => {
      const traceLayer = trace[layerIndex] || [];
      const traceValue = traceLayer.length ? traceLayer[Math.floor((neuronIndex / Math.max(1, layer.length - 1)) * (traceLayer.length - 1))] : 0;
      const radius = 4.8 + traceValue * 3.4;
      const color = traceValue > 0.65 ? "#f3bc3c" : traceValue > 0.25 ? "#087f8c" : "#9aa7ad";
      els.networkSvg.appendChild(
        svgEl("circle", {
          class: "neuron",
          "data-layer": layerIndex,
          cx: point.x,
          cy: point.y,
          r: radius.toFixed(2),
          fill: color,
          opacity: layerIndex === 0 ? 0.76 : 0.92,
        }),
      );
    });
  });
}

function animateTrace(trace) {
  clearInterval(state.animationTimer);
  state.trace = trace || [];
  renderNetwork(state.trace);

  const maxLayer = networkLayers().length - 1;
  let activeLayer = 0;
  const step = () => {
    document.querySelectorAll(".link-line, .neuron").forEach((node) => node.classList.remove("active"));
    document.querySelectorAll(`.neuron[data-layer="${activeLayer}"]`).forEach((node) => node.classList.add("active"));
    document.querySelectorAll(`.link-line[data-layer="${Math.max(0, activeLayer - 1)}"]`).forEach((node) => node.classList.add("active"));
    activeLayer = activeLayer >= maxLayer ? 0 : activeLayer + 1;
  };
  step();
  state.animationTimer = setInterval(step, Number.parseInt(els.speed.value, 10));
}

function renderSamples(samples) {
  els.sampleStrip.innerHTML = "";
  samples.forEach((sample) => {
    const button = document.createElement("button");
    button.className = "sample-card";
    button.type = "button";
    button.dataset.id = sample.id;
    button.innerHTML = `<img src="${sample.preview}" alt="Digit ${sample.label}"><span>${sample.label}</span>`;
    button.addEventListener("click", () => selectSample(sample.id));
    els.sampleStrip.appendChild(button);
  });
}

function selectSample(sampleId) {
  state.selectedSample = state.samples.find((sample) => sample.id === sampleId) || state.samples[0];
  if (!state.selectedSample) return;

  document.querySelectorAll(".sample-card").forEach((button) => {
    button.classList.toggle("selected", button.dataset.id === state.selectedSample.id);
  });
  els.selectedPreview.src = state.selectedSample.preview;
  els.sampleLabel.textContent = `Digit ${state.selectedSample.label}`;
  els.sampleName.textContent = state.selectedSample.name;
}

function renderProbabilities(probabilities = []) {
  els.probabilityList.innerHTML = "";
  for (let digit = 0; digit < 10; digit += 1) {
    const value = probabilities[digit] || 0;
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span>${digit}</span>
      <div class="prob-track"><div class="prob-fill" style="width:${(value * 100).toFixed(1)}%"></div></div>
      <span>${(value * 100).toFixed(0)}%</span>
    `;
    els.probabilityList.appendChild(row);
  }
}

function renderParameters(summary = []) {
  els.parameterBars.innerHTML = "";
  summary.forEach((layer, index) => {
    const intensity = Math.min(100, Math.max(4, layer.std * 120));
    const row = document.createElement("div");
    row.className = "param-row";
    row.innerHTML = `
      <span>L${index + 1}</span>
      <div class="param-track"><div class="param-fill" style="width:${intensity}%"></div></div>
      <span>${layer.std.toFixed(3)}</span>
    `;
    els.parameterBars.appendChild(row);
  });
  els.paramCaption.textContent = summary.length ? "Weight standard deviation by layer." : "Weights initialize after classification or training.";
}

function drawHistory(history = []) {
  const canvas = els.historyChart;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#fbfcfa";
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "#d9e0dc";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i += 1) {
    const y = (height / 4) * i;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  if (!history.length) {
    ctx.fillStyle = "#62717f";
    ctx.font = "700 18px system-ui";
    ctx.fillText("Training history appears here", 22, 92);
    return;
  }

  const padding = 22;
  const maxLoss = Math.max(...history.map((item) => item.loss), 1);

  const plotLine = (values, color, scaleFn) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    values.forEach((value, index) => {
      const x = padding + (index / Math.max(1, values.length - 1)) * (width - padding * 2);
      const y = padding + scaleFn(value) * (height - padding * 2);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };

  plotLine(history.map((item) => item.loss), "#ef6f61", (value) => value / maxLoss);
  plotLine(history.map((item) => item.accuracy), "#087f8c", (value) => 1 - value);

  ctx.fillStyle = "#172026";
  ctx.font = "800 12px system-ui";
  ctx.fillText("loss", width - 76, 24);
  ctx.fillStyle = "#087f8c";
  ctx.fillText("accuracy", width - 76, 42);
}

function applyPrediction(result) {
  els.predictionValue.textContent = result.prediction;
  renderProbabilities(result.probabilities);
  renderParameters(result.weightSummary);
  animateTrace(result.trace);
}

async function classifySelected() {
  if (!state.selectedSample) {
    setStatus("Pick a sample image first.");
    return;
  }
  setBusy(true);
  setStatus("Running a forward pass through the custom network...");
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload()),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Prediction failed");
    applyPrediction(result);
    setStatus(`Forward pass complete. Predicted digit ${result.prediction}.`);
  } catch (error) {
    setStatus(error.message);
  } finally {
    setBusy(false);
  }
}

async function trainNetwork() {
  setBusy(true);
  setStatus("Training on NeuralNetworkMNIST samples. This may take a moment...");
  try {
    const response = await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload()),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Training failed");

    state.history = result.history;
    drawHistory(state.history);
    await playTrainingHistory(state.history, result.trainingSamples, result.testSamples);
  } catch (error) {
    setStatus(error.message);
  } finally {
    setBusy(false);
  }
}

async function playTrainingHistory(history, trainCount, testCount) {
  const delay = Math.max(180, Number.parseInt(els.speed.value, 10));
  for (const item of history) {
    els.lossValue.textContent = item.loss.toFixed(3);
    els.accuracyValue.textContent = `${(item.accuracy * 100).toFixed(0)}%`;
    els.epochValue.textContent = item.epoch;
    applyPrediction(item);
    setStatus(`Epoch ${item.epoch}: trained with ${trainCount} images, checked ${testCount} images.`);
    await new Promise((resolve) => setTimeout(resolve, delay));
  }
  const last = history[history.length - 1];
  setStatus(`Training complete. Final accuracy ${(last.accuracy * 100).toFixed(1)}%.`);
}

async function loadSamples() {
  const response = await fetch("/api/samples");
  const result = await response.json();
  state.samples = result.samples || [];
  renderSamples(state.samples);
  selectSample(state.samples[0]?.id);
  renderProbabilities();
  renderParameters();
  drawHistory();
  updateControlLabels();
  setStatus(state.samples.length ? "Samples loaded. Pick an image or start with classification." : "No samples found in NeuralNetworkMNIST/dataset.");
}

document.querySelectorAll("[data-preset]").forEach((button) => {
  button.addEventListener("click", () => {
    els.hiddenLayers.value = button.dataset.preset;
    state.trace = [];
    updateControlLabels();
  });
});

[els.hiddenLayers, els.activation, els.initializer, els.epochs, els.learningRate, els.speed].forEach((input) => {
  input.addEventListener("input", updateControlLabels);
});

els.resetNetwork.addEventListener("click", () => {
  els.hiddenLayers.value = "56, 36";
  els.activation.value = "relu";
  els.initializer.value = "he";
  state.trace = [];
  updateControlLabels();
  renderProbabilities();
  renderParameters();
  els.predictionValue.textContent = "-";
});

els.classifyBtn.addEventListener("click", classifySelected);
els.trainBtn.addEventListener("click", trainNetwork);
window.addEventListener("resize", () => renderNetwork(state.trace));

loadSamples().catch((error) => setStatus(error.message));
