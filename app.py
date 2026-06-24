import base64
import io
import random
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image




BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "static" / "NeuralNetworkMNIST" / "dataset"



IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_TRAIN_SAMPLES = 1200
MAX_EPOCHS = 30

app = Flask(__name__)
TRAINED_MODEL = {"signature": None, "network": None}


class TinyNetwork:
    def __init__(self, layers, activation="relu", initializer="he", seed=7):
        self.layers = layers
        self.activation_name = activation
        self.rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []

        for fan_in, fan_out in zip(layers[:-1], layers[1:]):
            scale = self._initialization_scale(fan_in, initializer)
            self.weights.append(self.rng.normal(0, scale, size=(fan_out, fan_in)).astype(np.float32))
            self.biases.append(np.zeros(fan_out, dtype=np.float32))

    @staticmethod
    def _initialization_scale(fan_in, initializer):
        if initializer == "xavier":
            return np.sqrt(1 / fan_in)
        if initializer == "small":
            return 0.05
        return np.sqrt(2 / fan_in)

    def _activate(self, x):
        if self.activation_name == "sigmoid":
            return 1 / (1 + np.exp(-np.clip(x, -40, 40)))
        if self.activation_name == "tanh":
            return np.tanh(x)
        if self.activation_name == "leaky_relu":
            return np.where(x > 0, x, 0.08 * x)
        return np.maximum(0, x)

    def _activation_derivative(self, x):
        if self.activation_name == "sigmoid":
            s = 1 / (1 + np.exp(-np.clip(x, -40, 40)))
            return s * (1 - s)
        if self.activation_name == "tanh":
            return 1 - np.tanh(x) ** 2
        if self.activation_name == "leaky_relu":
            return np.where(x > 0, 1, 0.08)
        return (x > 0).astype(np.float32)

    @staticmethod
    def _softmax(x):
        shifted = x - np.max(x, axis=-1, keepdims=True)
        exp = np.exp(np.clip(shifted, -80, 80))
        return exp / np.sum(exp, axis=-1, keepdims=True)

    def forward(self, x):
        activations = [x.astype(np.float32)]
        pre_activations = []

        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            z = activations[-1] @ weight.T + bias
            pre_activations.append(z)
            activations.append(self._activate(z))

        z = activations[-1] @ self.weights[-1].T + self.biases[-1]
        pre_activations.append(z)
        activations.append(self._softmax(z))
        return pre_activations, activations

    def train_epoch(self, x_train, y_train, lr=0.03, algorithm="mini_batch", batch_size=24):
        indices = np.arange(len(x_train))
        self.rng.shuffle(indices)

        if algorithm == "batch":
            batch_size = len(indices)
        elif algorithm == "sgd":
            batch_size = 1
        else:
            batch_size = max(4, min(int(batch_size), len(indices)))

        total_loss = 0.0
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            d_weights = [np.zeros_like(w) for w in self.weights]
            d_biases = [np.zeros_like(b) for b in self.biases]

            for idx in batch_indices:
                z_values, activations = self.forward(x_train[idx])
                probs = activations[-1]
                total_loss += -np.log(max(float(probs[y_train[idx]]), 1e-8))

                delta = probs.copy()
                delta[y_train[idx]] -= 1

                for layer in reversed(range(len(self.weights))):
                    d_weights[layer] += np.outer(delta, activations[layer])
                    d_biases[layer] += delta

                    if layer > 0:
                        delta = (self.weights[layer].T @ delta) * self._activation_derivative(z_values[layer - 1])

            scale = lr / len(batch_indices)
            for layer in range(len(self.weights)):
                self.weights[layer] -= scale * d_weights[layer]
                self.biases[layer] -= scale * d_biases[layer]

        return total_loss / len(x_train)

    def accuracy(self, x_values, y_values):
        if len(x_values) == 0:
            return 0
        predictions = [int(np.argmax(self.forward(x)[1][-1])) for x in x_values]
        return float(np.mean(np.array(predictions) == y_values))

    def weight_summary(self):
        summaries = []
        for weight, bias in zip(self.weights, self.biases):
            summaries.append(
                {
                    "mean": float(weight.mean()),
                    "std": float(weight.std()),
                    "biasMean": float(bias.mean()),
                    "min": float(weight.min()),
                    "max": float(weight.max()),
                }
            )
        return summaries

    def trace_for(self, x):
        _, activations = self.forward(x)
        compact = []
        for layer_index, values in enumerate(activations):
            if layer_index == 0:
                grid = values.reshape(28, 28)
                row_features = grid.reshape(14, 2, 14, 2).mean(axis=(1, 3)).flatten()
                display = row_features[:56]
            else:
                display = values
            if len(display) > 56:
                picks = np.linspace(0, len(display) - 1, 56).astype(int)
                display = display[picks]
            compact.append(normalize_vector(display))
        return compact


def normalize_vector(values):
    values = np.array(values, dtype=np.float32)
    if values.size == 0:
        return []
    low = float(values.min())
    high = float(values.max())
    if abs(high - low) < 1e-8:
        return [float(v) for v in np.zeros_like(values)]
    return [float(v) for v in (values - low) / (high - low)]


def dataset_ready():
    return DATASET_DIR.exists() and any(DATASET_DIR.glob("*/*.jpg"))


def image_files_by_digit(limit_per_digit=None):
    files = {}
    if not dataset_ready():
        return files

    for digit in range(10):
        digit_dir = DATASET_DIR / str(digit)
        choices = sorted(
            file for file in digit_dir.iterdir() if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
        )
        if limit_per_digit:
            choices = choices[:limit_per_digit]
        files[str(digit)] = choices
    return files


def image_to_array(path):
    image = Image.open(path).convert("L").resize((28, 28))
    array = np.asarray(image, dtype=np.float32)
    if array.mean() > 127:
        array = 255 - array
    return (array / 255.0).flatten()


def image_to_data_url(path):
    image = Image.open(path).convert("L").resize((96, 96), Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def load_dataset(max_samples=600):
    files = image_files_by_digit()
    x_values = []
    y_values = []
    per_digit = max(1, max_samples // 10)

    for digit, digit_files in files.items():
        selected = digit_files[:per_digit]
        for path in selected:
            x_values.append(image_to_array(path))
            y_values.append(int(digit))

    if not x_values:
        return np.empty((0, 784), dtype=np.float32), np.empty((0,), dtype=np.int64)

    x_values = np.array(x_values, dtype=np.float32)
    y_values = np.array(y_values, dtype=np.int64)
    order = np.random.default_rng(11).permutation(len(x_values))
    return x_values[order], y_values[order]


def parse_network_config(payload):
    hidden_layers = payload.get("hiddenLayers", [48, 32])
    if isinstance(hidden_layers, str):
        hidden_layers = [part.strip() for part in hidden_layers.split(",")]

    cleaned = []
    for value in hidden_layers:
        try:
            neuron_count = int(value)
        except (TypeError, ValueError):
            continue
        cleaned.append(max(4, min(neuron_count, 96)))

    if not cleaned:
        cleaned = [48, 32]

    return [784, *cleaned[:4], 10]


def make_network(payload, seed=7):
    return TinyNetwork(
        parse_network_config(payload),
        activation=payload.get("activation", "relu"),
        initializer=payload.get("initializer", "he"),
        seed=seed,
    )


def model_signature(payload):
    return {
        "layers": parse_network_config(payload),
        "activation": payload.get("activation", "relu"),
        "initializer": payload.get("initializer", "he"),
        "seed": int(payload.get("seed", 7)),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    return jsonify({"datasetReady": dataset_ready(), "datasetPath": str(DATASET_DIR)})


@app.route("/api/samples")
def samples():
    files = image_files_by_digit(limit_per_digit=12)
    response = []
    for digit, digit_files in files.items():
        for path in digit_files[:4]:
            response.append(
                {
                    "id": f"{digit}/{path.name}",
                    "label": int(digit),
                    "name": path.stem,
                    "url": f"/api/sample-image/{digit}/{path.name}",
                    "preview": image_to_data_url(path),
                }
            )
    return jsonify({"samples": response})


@app.route("/api/sample-image/<digit>/<filename>")
def sample_image(digit, filename):
    path = (DATASET_DIR / digit / filename).resolve()
    dataset_root = DATASET_DIR.resolve()
    if not str(path).startswith(str(dataset_root)) or not path.exists():
        return jsonify({"error": "Image not found"}), 404
    return send_file(path)


@app.post("/api/predict")
def predict():
    payload = request.get_json(force=True)
    sample_id = payload.get("sampleId")
    if not sample_id:
        return jsonify({"error": "sampleId is required"}), 400

    path = (DATASET_DIR / sample_id).resolve()
    if not path.exists():
        return jsonify({"error": "Sample image not found"}), 404

    signature = model_signature(payload)
    if TRAINED_MODEL["signature"] == signature and TRAINED_MODEL["network"] is not None:
        network = TRAINED_MODEL["network"]
    else:
        network = make_network(payload, seed=signature["seed"])
    x_value = image_to_array(path)
    _, activations = network.forward(x_value)
    probabilities = [float(v) for v in activations[-1]]

    return jsonify(
        {
            "probabilities": probabilities,
            "prediction": int(np.argmax(probabilities)),
            "trace": network.trace_for(x_value),
            "weightSummary": network.weight_summary(),
        }
    )


@app.post("/api/train")
def train():
    payload = request.get_json(force=True)
    epochs = max(1, min(int(payload.get("epochs", 8)), MAX_EPOCHS))
    learning_rate = max(0.0005, min(float(payload.get("learningRate", 0.035)), 0.3))
    sample_count = max(80, min(int(payload.get("sampleCount", 500)), MAX_TRAIN_SAMPLES))
    algorithm = payload.get("algorithm", "mini_batch")
    batch_size = max(4, min(int(payload.get("batchSize", 24)), 128))
    seed = int(payload.get("seed", 7))

    x_values, y_values = load_dataset(sample_count)
    if len(x_values) == 0:
        return jsonify({"error": f"No images found in {DATASET_DIR}"}), 404

    split_at = max(20, int(len(x_values) * 0.82))
    x_train, y_train = x_values[:split_at], y_values[:split_at]
    x_test, y_test = x_values[split_at:], y_values[split_at:]

    network = make_network(payload, seed=seed)
    sample_id = payload.get("sampleId")
    sample_path = (DATASET_DIR / sample_id).resolve() if sample_id else None
    sample_is_valid = sample_path and sample_path.exists() and sample_path.is_relative_to(DATASET_DIR.resolve())
    watched_sample = image_to_array(sample_path) if sample_is_valid else x_test[0] if len(x_test) else x_train[0]
    history = []

    for epoch in range(1, epochs + 1):
        loss = network.train_epoch(x_train, y_train, lr=learning_rate, algorithm=algorithm, batch_size=batch_size)
        accuracy = network.accuracy(x_test, y_test)
        _, activations = network.forward(watched_sample)
        history.append(
            {
                "epoch": epoch,
                "loss": float(loss),
                "accuracy": accuracy,
                "prediction": int(np.argmax(activations[-1])),
                "probabilities": [float(v) for v in activations[-1]],
                "trace": network.trace_for(watched_sample),
                "weightSummary": network.weight_summary(),
            }
        )

    TRAINED_MODEL["signature"] = model_signature(payload)
    TRAINED_MODEL["network"] = network

    return jsonify(
        {
            "history": history,
            "layers": network.layers,
            "trainingSamples": len(x_train),
            "testSamples": len(x_test),
        }
    )


if __name__ == "__main__":
    app.run(debug=True, port=3000)
