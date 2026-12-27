"""Put the eval runs in MLflow, to compare their scores, settings and prompt versions side by side.

run_evals.py uses this after every run. To open the comparison page: python evals/run_evals.py --mlflow

MLflow gets everything from results/history.csv, so runs from before it was added are there too. Its own
files are in results/mlflow/. The first time, it also copies the experiments from mlflow_runs/, the folder
that this project used before. That folder itself isn't changed, but keep it: the files that were attached
to those experiments are still opened from there.
"""

import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # MLflow sends usage data to its makers otherwise

OLD_RUNS = Path(__file__).resolve().parents[1] / "mlflow_runs"
EXPERIMENT = "Evals"
PORT = 5001  # a Mac uses MLflow's usual 5000 for AirPlay
ABOUT_THE_RUN = ("run", "what", "commit", "not committed")  # columns that are neither a score nor a setting


def database(results):
    return f"sqlite:///{results / 'mlflow' / 'mlflow.db'}"


def copy_old_runs(results):
    """Start with the experiments from mlflow_runs/. Today's MLflow only opens them from a database."""
    copy = results / "mlflow" / "copy.db"
    copy.unlink(missing_ok=True)
    command = ["migrate-filestore", "--source", str(OLD_RUNS), "--target", f"sqlite:///{copy}", "--no-progress"]
    done = subprocess.run([sys.executable, "-m", "mlflow", *command], capture_output=True, encoding="utf-8")
    if done.returncode == 0:
        copy.rename(results / "mlflow" / "mlflow.db")
        print("MLflow: copied the old experiments from mlflow_runs/")
    else:
        reason = (done.stderr.strip().splitlines() or ["no reason given"])[-1]
        print(f"MLflow: couldn't copy the old experiments from mlflow_runs/ ({reason})")


def open_experiment(results):
    """MLflow's client and the ID of the experiment that has the eval runs."""
    from mlflow import MlflowClient  # takes seconds to load, and the evals also work without it

    folder = results / "mlflow"
    if not (folder / "mlflow.db").exists():
        folder.mkdir(parents=True, exist_ok=True)
        if OLD_RUNS.exists():
            copy_old_runs(results)
    client = MlflowClient(database(results))
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment:
        return client, experiment.experiment_id
    # The tag makes the page open on the table of runs, not on MLflow's tools for chat logs
    tags = {"mlflow.experimentKind": "custom_model_development"}
    return client, client.create_experiment(EXPERIMENT, (folder / "files").as_uri(), tags)


def read_score(name, text, labels):
    """The numbers in a score from the history, like {"right/Router": 0.9875} for "79 of 80 right".

    labels has MLflow's name for each document score: {"answer sticks to the documents": "faithfulness"}
    """
    found = re.match(r"(\d+) of (\d+) (right|answered)(?:, (\d+) failed)?", text)
    if not found:  # that part didn't finish
        return {}
    good, total, failed = int(found[1]), int(found[2]), int(found[4] or 0)
    name = name.split(", ")[-1]  # "Documents, one passage" has a group of its own
    numbers = {}
    if found[3] == "answered":
        failed = total - good
        for label, metric in labels.items():
            score = re.search(rf"{re.escape(label)} (\d\.\d+)", text)
            if score:
                numbers[f"{name}/{metric}"] = float(score[1])
    elif total:
        numbers[f"right/{name}"] = good / total
    if failed:
        numbers[f"failed/{name}"] = failed
    return numbers


def files_of(run, results):
    """The report and the results of a run, unless a later run has replaced them."""
    files = []
    for path in results.glob("eval*_report.md"):
        if f"\n{run['run'][:16]} (commit " in path.read_text(encoding="utf-8")[:200]:
            files.append(path)
    for path in results.glob("eval*_results.csv"):
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        # A part that crashed keeps its older rows, so the newest row says which run wrote the file
        if "run" in table and table["run"].max() == run["run"]:
            files.append(path)
    return files


def log_run(client, experiment, run, results, titles, labels):
    from mlflow.entities import Metric, Param, RunTag

    known = {name: text for name, text in run.items() if text}  # an older run can lack a column
    scores = {name: text for name, text in known.items() if name.split(", ")[0] in titles}
    settings = {name: text for name, text in known.items() if name not in scores and name not in ABOUT_THE_RUN}
    about = {name: known[name] for name in ABOUT_THE_RUN[1:] if name in known}
    about["mlflow.note.content"] = "\n".join(f"- **{name}:** {text}" for name, text in scores.items())
    numbers = {}
    for name, text in scores.items():
        numbers.update(read_score(name, text, labels))

    time = int(datetime.strptime(run["run"], "%Y-%m-%d %H:%M:%S").timestamp() * 1000)
    logged = client.create_run(experiment, time, run_name=f"{run['what']}, {run['run'][:16]}").info.run_id
    try:
        client.log_batch(
            logged,
            metrics=[Metric(name, number, time, 0) for name, number in numbers.items()],
            params=[Param(name, text) for name, text in settings.items()],
            tags=[RunTag(name, text) for name, text in about.items()],
        )
        for path in files_of(run, results):
            client.log_artifact(logged, str(path))
        finished = not any(text.startswith("didn't finish") for text in scores.values())
        client.set_terminated(logged, "FINISHED" if finished else "FAILED", time)
        client.set_tag(logged, "run", run["run"])  # last, because it means that everything is there
    except Exception:
        client.delete_run(logged)
        raise


def log_runs(history, results, titles, labels):
    """Log every run in the history that MLflow doesn't have yet, and return how many that were."""
    from mlflow.entities import ViewType

    client, experiment = open_experiment(results)
    logged, page = set(), None
    while True:
        # Also the deleted ones, so that a run you delete in MLflow doesn't come back
        runs = client.search_runs([experiment], run_view_type=ViewType.ALL, page_token=page)
        logged |= {run.data.tags.get("run") for run in runs}
        page = runs.token
        if not page:
            break
    new = [run for time, run in history.items() if time not in logged]
    for run in new:
        log_run(client, experiment, run, results, titles, labels)
    return len(new)


def open_page(results):
    """Show the runs in the browser until Ctrl+C."""
    _, experiment = open_experiment(results)
    print(f"Open http://localhost:{PORT}/#/experiments/{experiment}/runs and press Ctrl+C here to stop.")
    command = ["ui", "--backend-store-uri", database(results), "--port", str(PORT), "--workers", "1"]
    try:
        subprocess.run([sys.executable, "-m", "mlflow", *command])
    except KeyboardInterrupt:
        pass
