from toolbox.logger import get_logger
import pandas as pd
import joblib
import os
from datetime import date

logger = get_logger(__name__)

class Experiment:
    """
    Tracks all runs with their parameters, metrics and artifacts.
    Automatically saves models to disk on each run.
    
    example:
        exp = Experiment("my_classification_experiment")
        train(df, target="status", model=RandomForestClassifier(), experiment=exp)
        exp.summary()
        exp.best_run(metric="f1")
    """

    def __init__(self, name, models_dir="models"): 
        self.name = name
        self.runs = []
        self.models_dir = os.path.join(models_dir, name)
        os.makedirs(self.models_dir, exist_ok=True)  # creates folder if it doesn't exist
        logger.info(f"Experiment '{name} initialized - saving models to {self.models_dir}")
        
    def log_run(self, model, params, metrics, feature_names=None):
        month = date.today().month
        day = date.today().day

        run_number = len(self.runs) + 1
        model_name = model.__class__.__name__

        #building a unique file name
        model_filename = f"{month}{day}_run_{run_number}_{model_name}.pkl"
        model_path = os.path.join(self.models_dir, model_filename)

        # save the model to disk
        joblib.dump(model, model_path)
        logger.debug(f"Model saved to {model_path}")

        # record the run
        run = {
            "run_number": run_number,
            "timestamp": pd.Timestamp.now(),
            "model_name": model_name,
            "model_path": model_path,
            "params": params,
            "metrics": metrics,
            "feature_names": feature_names
        }
        self.runs.append(run)
        logger.info(f"Run {run_number} logged — {model_name}")
        
    def get_runs(self):
        #flatten metrics into the run dict so each metric gets its own column
        flat_runs = []
        skip_keys = {"confusion_matrix", "feature_importance"}

        for run in self.runs:
            flat_run = {
                "run_number": run["run_number"],
                "timestamp": run["timestamp"],
                "model_name": run["model_name"],
                "model_path": run["model_path"]
            }
            for key, value in run["metrics"].items():
                if key not in skip_keys:
                    flat_run[key] = value
                
            flat_runs.append(flat_run)
        return pd.DataFrame(flat_runs)

    def best_run(self, metric, ascending=False):
        """
        Finds the best model from the selection of previously run models

        Input
        metric - name of the metrics we are gauging by
        ascending - how you want the highest or lowest of that rating
        """
        if not self.runs:
            raise ValueError("No runs logged yet")

        # check the metric exists in at least one run
        available_metrics = set()
        for run in self.runs:
            available_metrics.update(run["metrics"].keys())
        
        if metric not in available_metrics:
            raise ValueError(f"Metric '{metric}' not found. Available: {available_metrics}")

        # filter runs that actually have this metric
        valid_runs = [r for r in self.runs if metric in r["metrics"]]

        # sort by the metric value
        sorted_runs = sorted(
            valid_runs,
            key=lambda run: run["metrics"][metric],
            reverse=not ascending  # ascending=False means higher is better
        )

        best = sorted_runs[0]
        logger.info(f"Best run: #{best['run_number']} {best['model_name']} "
                    f"— {metric}={best['metrics'][metric]}")
        return best

    def summary(self):
        if not self.runs or len(self.runs) == 0:
            logger.info("There are no models tracked yet")
            print("No runs logged yet")
            return

        print("----------- Summary -------------------")
        for i, record in enumerate(self.runs, 1):
            print(f"{i}. [{record['model_name']}] Run #{record['run_number']}")
            print(f"   Features: {record['feature_names']}")
            print(f"   Params: {record['params']}")
            print(f"   Metrics: {record['metrics']}")
            print(f"   Model path: {record['model_path']}")  # inside loop
        print(f"Total runs: {len(self.runs)}")

    def export(self, output="excel", path=None):
        if path is None:
            path = f"audit_trail.{output}"
            logger.warning(f"No path provided, saving to {path}")

        df = self.get_runs()

        if output == "excel":
            df.to_excel(path, index=False)
            logger.info(f"Audit trail exported to {path}")
        elif output == "html":
            df.to_html(path, index=False)
            logger.info(f"Audit trail exported to {path}")
        else:
            logger.error(f"Unsupported output format: {output}")
            raise ValueError(f"Unsupported output format: {output}")

    def load_model(self, run_number):
        matching_runs = [r for r in self.runs if r["run_number"] == run_number]

        if not matching_runs:
            raise ValueError(f"Run {run_number} not found. "
                           f"Available: {[r['run_number'] for r in self.runs]}")

        model_path = matching_runs[0]["model_path"]
        logger.info(f"Loading model from {model_path}")
        return joblib.load(model_path)

    def __len__(self):
        return len(self.runs)