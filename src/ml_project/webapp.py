from __future__ import annotations

import html
from io import StringIO
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

try:
    from .pipeline import train_and_evaluate, train_and_evaluate_many
    from .visualize import plot_model_comparison
except ImportError:
    from src.ml_project.pipeline import train_and_evaluate, train_and_evaluate_many
    from src.ml_project.visualize import plot_model_comparison


MODELS = [
    "logistic_regression",
    "knn",
    "decision_tree",
    "random_forest",
    "naive_bayes",
]


app = Flask(__name__)


PAGE_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>ML Project Web App</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
        .container { max-width: 1080px; margin: 0 auto; padding: 24px; }
        .card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; margin-bottom: 16px; }
        .grid { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); }
        label { display: block; font-size: 13px; margin-bottom: 6px; color: #334155; }
        input, select { width: 100%; padding: 10px; border-radius: 8px; border: 1px solid #cbd5e1; }
        button { background: #0f766e; color: #fff; border: 0; border-radius: 8px; padding: 10px 14px; cursor: pointer; }
        .error { color: #b91c1c; }
        .ok { color: #166534; }
        table { border-collapse: collapse; width: 100%; font-size: 14px; }
        th, td { border: 1px solid #e2e8f0; padding: 8px; text-align: left; }
        th { background: #f1f5f9; }
        .metrics { display: grid; gap: 8px; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); }
        .metric { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; }
        .muted { color: #64748b; font-size: 13px; }
        .svg-wrap { overflow-x: auto; border: 1px solid #e2e8f0; border-radius: 10px; background: #fff; padding: 8px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>ML Project Web App</h1>
        <p class="muted">Upload a CSV (or use a local path), pick target/model, and train from your browser.</p>

        <div class="card">
            <form method="post" enctype="multipart/form-data">
                <input type="hidden" name="action" value="train" />
                <div class="grid">
                    <div>
                        <label>Upload CSV</label>
                        <input type="file" name="csv_file" accept=".csv" />
                    </div>
                    <div>
                        <label>Or local CSV path</label>
                        <input type="text" name="local_path" value="{{ form.local_path }}" placeholder="data/heart.csv" />
                    </div>
                    <div>
                        <label>Target column</label>
                        <input type="text" name="target_col" value="{{ form.target_col }}" required />
                    </div>
                    <div>
                        <label>Run mode</label>
                        <select name="run_mode">
                            <option value="all" {% if form.run_mode == 'all' %}selected{% endif %}>all</option>
                            <option value="single" {% if form.run_mode == 'single' %}selected{% endif %}>single</option>
                        </select>
                    </div>
                    <div>
                        <label>Model (single mode)</label>
                        <select name="model_name">
                            {% for m in models %}
                            <option value="{{ m }}" {% if form.model_name == m %}selected{% endif %}>{{ m }}</option>
                            {% endfor %}
                        </select>
                    </div>
                    <div>
                        <label>Test size</label>
                        <input type="number" name="test_size" value="{{ form.test_size }}" min="0.1" max="0.4" step="0.05" />
                    </div>
                    <div>
                        <label>Random state</label>
                        <input type="number" name="random_state" value="{{ form.random_state }}" min="0" step="1" />
                    </div>
                    <div>
                        <label>Output directory</label>
                        <input type="text" name="output_dir" value="{{ form.output_dir }}" />
                    </div>
                </div>
                <p style="margin-top:12px;"><button type="submit">Train</button></p>
            </form>
        </div>

        <div class="card">
            <h2>Predict From Saved Model</h2>
            <p class="muted">Use a saved .joblib model and provide one row (without target column) to get a prediction.</p>
            <form method="post" enctype="multipart/form-data">
                <input type="hidden" name="action" value="predict" />
                <div class="grid">
                    <div>
                        <label>Model path (.joblib)</label>
                        <input type="text" name="predict_model_path" value="{{ predict_form.predict_model_path }}" placeholder="artifacts/heart/random_forest.joblib" required />
                    </div>
                    <div>
                        <label>Or upload one-row CSV</label>
                        <input type="file" name="predict_csv_file" accept=".csv" />
                    </div>
                    <div>
                        <label>Or local one-row CSV path</label>
                        <input type="text" name="predict_local_path" value="{{ predict_form.predict_local_path }}" placeholder="data/predict_sample.csv" />
                    </div>
                </div>

                <label style="margin-top:12px;">One-row CSV text input (header + one row)</label>
                <textarea name="predict_csv_text" rows="5" style="width:100%; padding:10px; border-radius:8px; border:1px solid #cbd5e1; font-family: monospace;">{{ predict_form.predict_csv_text }}</textarea>

                <p style="margin-top:12px;"><button type="submit">Predict</button></p>
            </form>
        </div>

        {% if message %}
            <p class="ok">{{ message }}</p>
        {% endif %}
        {% if error %}
            <p class="error">{{ error }}</p>
        {% endif %}

        {% if predict_message %}
            <p class="ok">{{ predict_message }}</p>
        {% endif %}
        {% if predict_error %}
            <p class="error">{{ predict_error }}</p>
        {% endif %}

        {% if predict_expected_cols %}
        <div class="card">
            <h2>Expected Feature Columns</h2>
            <p>{{ predict_expected_cols }}</p>
        </div>
        {% endif %}

        {% if predict_input_preview %}
        <div class="card">
            <h2>Prediction Input Preview</h2>
            {{ predict_input_preview|safe }}
        </div>
        {% endif %}

        {% if predict_result %}
        <div class="card">
            <h2>Prediction Result</h2>
            <div class="metrics">
                <div class="metric"><strong>Predicted Class</strong><br/>{{ predict_result.predicted_class }}</div>
                <div class="metric"><strong>Probability (class 1)</strong><br/>{{ predict_result.probability }}</div>
            </div>
        </div>
        {% endif %}

        {% if preview_html %}
        <div class="card">
            <h2>Dataset Preview</h2>
            {{ preview_html|safe }}
        </div>
        {% endif %}

        {% if metrics %}
        <div class="card">
            <h2>Metrics</h2>
            <div class="metrics">
                {% for k, v in metrics.items() %}
                    <div class="metric"><strong>{{ k }}</strong><br/>{{ v }}</div>
                {% endfor %}
            </div>
            {% if model_path %}<p>Model artifact: {{ model_path }}</p>{% endif %}
            {% if metrics_path %}<p>Metrics file: {{ metrics_path }}</p>{% endif %}
        </div>
        {% endif %}

        {% if comparison_html %}
        <div class="card">
            <h2>Model Comparison</h2>
            {{ comparison_html|safe }}
            {% if summary_path %}<p>Comparison CSV: {{ summary_path }}</p>{% endif %}
            {% if plot_path %}<p>Comparison SVG: {{ plot_path }}</p>{% endif %}
        </div>
        {% endif %}

        {% if svg_markup %}
        <div class="card">
            <h2>Chart</h2>
            <div class="svg-wrap">{{ svg_markup|safe }}</div>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""


def _load_local_dataset(path: str) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(file_path)


def _default_predict_form() -> dict:
    return {
        "predict_model_path": "artifacts/heart/random_forest.joblib",
        "predict_local_path": "",
        "predict_csv_text": "age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal\n63,1,1,145,233,1,2,150,0,2.3,3,0,6",
    }


def _load_prediction_input() -> pd.DataFrame:
    predict_uploaded_file = request.files.get("predict_csv_file")
    predict_local_path = request.form.get("predict_local_path", "").strip()
    predict_csv_text = request.form.get("predict_csv_text", "").strip()

    if predict_uploaded_file and predict_uploaded_file.filename:
        return pd.read_csv(predict_uploaded_file)
    if predict_local_path:
        return _load_local_dataset(predict_local_path)
    if predict_csv_text:
        return pd.read_csv(StringIO(predict_csv_text))

    raise ValueError("Provide prediction input via upload, local path, or CSV text.")


def _get_expected_columns(model) -> str:
    if hasattr(model, "feature_names_in_"):
        cols = list(getattr(model, "feature_names_in_"))
        return ", ".join(str(c) for c in cols)
    return "Expected columns are inferred from model training features."


def _default_form() -> dict:
    return {
        "local_path": "data/heart.csv",
        "target_col": "target",
        "run_mode": "all",
        "model_name": "random_forest",
        "test_size": "0.2",
        "random_state": "42",
        "output_dir": "artifacts/webapp",
    }


@app.route("/", methods=["GET", "POST"])
def home():
    context = {
        "models": MODELS,
        "form": _default_form(),
        "predict_form": _default_predict_form(),
        "message": "",
        "error": "",
        "predict_message": "",
        "predict_error": "",
        "predict_expected_cols": "",
        "predict_input_preview": "",
        "predict_result": None,
        "preview_html": "",
        "metrics": None,
        "model_path": "",
        "metrics_path": "",
        "comparison_html": "",
        "summary_path": "",
        "plot_path": "",
        "svg_markup": "",
    }

    if request.method == "POST":
        form = _default_form()
        form.update({k: request.form.get(k, v) for k, v in form.items()})
        context["form"] = form

        predict_form = _default_predict_form()
        predict_form.update({k: request.form.get(k, v) for k, v in predict_form.items()})
        context["predict_form"] = predict_form

        action = request.form.get("action", "train").strip().lower()

        try:
            if action == "predict":
                try:
                    import joblib
                except ImportError as exc:
                    raise RuntimeError("joblib is required for loading model artifacts.") from exc

                model_path = predict_form["predict_model_path"].strip()
                if not model_path:
                    raise ValueError("Model path is required for prediction.")

                model_file = Path(model_path)
                if not model_file.exists():
                    raise FileNotFoundError(f"Model file not found: {model_path}")

                loaded_model = joblib.load(model_file)
                input_df = _load_prediction_input()
                if input_df.empty:
                    raise ValueError("Prediction input is empty.")

                row_df = input_df.head(1)
                prediction = loaded_model.predict(row_df)
                probability = "N/A"
                if hasattr(loaded_model, "predict_proba"):
                    proba = loaded_model.predict_proba(row_df)
                    if proba.shape[1] > 1:
                        probability = f"{float(proba[0][1]):.4f}"
                    else:
                        probability = f"{float(proba[0][0]):.4f}"

                context["predict_expected_cols"] = _get_expected_columns(loaded_model)
                context["predict_input_preview"] = row_df.to_html(index=False)
                context["predict_result"] = {
                    "predicted_class": str(prediction[0]),
                    "probability": probability,
                }
                context["predict_message"] = "Prediction complete."
            else:
                uploaded_file = request.files.get("csv_file")
                local_path = form["local_path"].strip()

                if uploaded_file and uploaded_file.filename:
                    df = pd.read_csv(uploaded_file)
                elif local_path:
                    df = _load_local_dataset(local_path)
                else:
                    raise ValueError("Provide a CSV upload or a local CSV path.")

                context["preview_html"] = df.head(20).to_html(index=False)

                target_col = form["target_col"].strip()
                run_mode = form["run_mode"].strip()
                model_name = form["model_name"].strip()
                test_size = float(form["test_size"])
                random_state = int(form["random_state"])
                output_dir = form["output_dir"].strip() or "artifacts/webapp"

                if run_mode == "all":
                    results_df, _, summary_path = train_and_evaluate_many(
                        df=df,
                        target_col=target_col,
                        model_names=MODELS,
                        test_size=test_size,
                        random_state=random_state,
                        output_dir=output_dir,
                    )
                    plot_path = plot_model_comparison(summary_path, output_dir=output_dir)

                    context["comparison_html"] = results_df.to_html(index=False)
                    context["summary_path"] = summary_path
                    context["plot_path"] = plot_path
                    context["message"] = (
                        "Training complete. "
                        f"Best model by F1: {results_df.iloc[0]['model']}"
                    )

                    context["svg_markup"] = Path(plot_path).read_text(encoding="utf-8")
                else:
                    metrics, model_path, metrics_path = train_and_evaluate(
                        df=df,
                        target_col=target_col,
                        model_name=model_name,
                        test_size=test_size,
                        random_state=random_state,
                        output_dir=output_dir,
                    )

                    context["metrics"] = {
                        k: f"{v:.4f}" if isinstance(v, float) else str(v) for k, v in metrics.items()
                    }
                    context["model_path"] = model_path
                    context["metrics_path"] = metrics_path
                    context["message"] = "Training complete."
        except Exception as exc:
            if action == "predict":
                context["predict_error"] = html.escape(str(exc))
            else:
                context["error"] = html.escape(str(exc))

    return render_template_string(PAGE_TEMPLATE, **context)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)