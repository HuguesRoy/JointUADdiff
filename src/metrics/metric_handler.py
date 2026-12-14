import pandas as pd
import logging
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

from .metrics import MetricResult

log = logging.getLogger(__name__)


class MetricHandler:
    """
    Modular handler for computing, aggregating, and exporting evaluation metrics.

    This class manages multiple metric objects and provides a unified interface
    to compute per-sample metrics during testing or validation. It supports both
    batch-wise updates and dataset-level aggregation.

    Parameters
    ----------
    metrics : list
        List of metric objects. Each metric must define:
          - `name` (str): unique metric name.
          - `prediction` (str): key in the model's output_dict corresponding to predictions.
          - `target` (str): key in the model's output_dict corresponding to ground truth.
          - `__call__(pred, target)`: callable that computes the metric value.

    Attributes
    ----------
    metric_objects : list
        The list of metric objects provided at initialization.
    metrics : dict
        Dictionary mapping each metric name -> list of computed values.
    per_sample_results : list of dict
        Stores per-sample metrics (and optional dataset indices) for CSV export.

    Methods
    -------
    reset()
        Clears all stored results between evaluation runs.
    update(output_dict, sample_indices=None)
        Computes metrics for each sample in the batch and stores results.
    compute()
        Returns mean metric values aggregated across all samples.
    save_csv(path)
        Saves all per-sample metrics to a CSV file for later analysis.

    Example
    -------
    >>> handler = MetricHandler([DiceMetric(), MAEMetric()])
    >>> handler.update(output_dict, sample_indices=[0, 1, 2])
    >>> results = handler.compute()
    >>> handler.save_csv("results/per_sample_metrics.csv")

    Handler for scalar metrics and metrics with additional tabular outputs.

    A metric may return either:

    1. A scalar:
        return 0.75

    2. A MetricResult:
        return MetricResult(
            value=0.75,
            scalars={"best_threshold": 0.31},
            tables={"threshold_curve": dataframe},
        )
    """

    def __init__(self, metrics):
        self.metric_objects = metrics

        self.metrics = {
            metric.name: []
            for metric in metrics
        }

        self.per_sample_results = []

        # Key:
        #   (metric_name, table_name)
        #
        # Value:
        #   list of DataFrames, one for each evaluated sample.
        self.metric_tables = defaultdict(list)

    def reset(self):
        self.metrics = {
            metric.name: []
            for metric in self.metric_objects
        }

        self.per_sample_results = []
        self.metric_tables = defaultdict(list)

    @staticmethod
    def _to_scalar(value) -> float:
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(
                    "A scalar tensor was expected, but received shape "
                    f"{tuple(value.shape)}."
                )

            value = value.detach().cpu().item()

        if isinstance(value, np.generic):
            value = value.item()

        if not np.isscalar(value):
            raise TypeError(
                "Metric values must be scalar. "
                f"Received type {type(value).__name__}."
            )

        return float(value)

    @staticmethod
    def _to_dataframe(table, table_name: str) -> pd.DataFrame:
        """
        Converts a supported metric table into a DataFrame.
        """
        if isinstance(table, pd.DataFrame):
            return table.copy()

        if isinstance(table, pd.Series):
            return table.to_frame().reset_index(drop=True)

        if isinstance(table, torch.Tensor):
            table = table.detach().cpu().numpy()

        if isinstance(table, np.ndarray):
            if table.ndim == 0:
                return pd.DataFrame(
                    {table_name: [table.item()]}
                )

            if table.ndim == 1:
                return pd.DataFrame(
                    {table_name: table}
                )

            if table.ndim == 2:
                return pd.DataFrame(table)

            raise ValueError(
                f"Table '{table_name}' has shape {table.shape}. "
                "Only zero-, one-, and two-dimensional arrays are supported."
            )

        if isinstance(table, dict):
            return pd.DataFrame(table)

        if isinstance(table, list):
            return pd.DataFrame(table)

        raise TypeError(
            f"Unsupported table type for '{table_name}': "
            f"{type(table).__name__}."
        )

    @staticmethod
    def _available_keys(output_dict) -> str:
        return ", ".join(
            sorted(
                key
                for key, value in output_dict.items()
                if value is not None
            )
        )

    def _validate_metric_inputs(self, metric, output_dict):
        available = self._available_keys(output_dict)

        if (
            metric.prediction not in output_dict
            or output_dict[metric.prediction] is None
        ):
            raise KeyError(
                f"Metric '{metric.name}' expects prediction key "
                f"'{metric.prediction}', but it is missing. "
                f"Available keys: {available}"
            )

        if (
            metric.target not in output_dict
            or output_dict[metric.target] is None
        ):
            raise KeyError(
                f"Metric '{metric.name}' expects target key "
                f"'{metric.target}', but it is missing. "
                f"Available keys: {available}"
            )

    def _process_metric_result(
        self,
        metric,
        metric_output,
        sample_index,
        sample_result,
    ) -> float:
        """
        Normalizes either a scalar output or a MetricResult.
        """
        if not isinstance(metric_output, MetricResult):
            return self._to_scalar(metric_output)

        value = self._to_scalar(metric_output.value)

        # Additional scalar outputs go into the main per-sample CSV.
        for scalar_name, scalar_value in metric_output.scalars.items():
            column_name = f"{metric.name}_{scalar_name}"
            sample_result[column_name] = self._to_scalar(scalar_value)

        # Each named table is accumulated independently.
        for table_name, table in metric_output.tables.items():
            dataframe = self._to_dataframe(
                table=table,
                table_name=table_name,
            )

            reserved_columns = {"sample_index", "metric_row"}
            overlap = reserved_columns.intersection(dataframe.columns)

            if overlap:
                raise ValueError(
                    f"Metric '{metric.name}' table '{table_name}' uses reserved "
                    f"columns: {sorted(overlap)}."
                )

            dataframe.insert(
                0,
                "metric_row",
                np.arange(len(dataframe), dtype=np.int64),
            )

            dataframe.insert(
                0,
                "sample_index",
                sample_index,
            )

            key = (metric.name, table_name)
            self.metric_tables[key].append(dataframe)

        return value

    def update(self, output_dict, sample_indices=None):
        if not self.metric_objects:
            return

        first_prediction = self.metric_objects[0].prediction

        if (
            first_prediction not in output_dict
            or output_dict[first_prediction] is None
        ):
            available = self._available_keys(output_dict)

            raise KeyError(
                f"Metric '{self.metric_objects[0].name}' expects "
                f"prediction key '{first_prediction}', but it is missing. "
                f"Available keys: {available}"
            )

        batch_size = output_dict[first_prediction].shape[0]

        if (
            sample_indices is not None
            and len(sample_indices) != batch_size
        ):
            raise ValueError(
                "The number of sample indices does not match the batch size: "
                f"{len(sample_indices)} != {batch_size}."
            )

        for batch_index in range(batch_size):
            if sample_indices is None:
                sample_index = len(self.per_sample_results)
            else:
                sample_index = sample_indices[batch_index]

                if isinstance(sample_index, torch.Tensor):
                    sample_index = sample_index.detach().cpu().item()

                if isinstance(sample_index, np.generic):
                    sample_index = sample_index.item()

            sample_result = {
                "index": sample_index,
            }

            for metric in self.metric_objects:
                self._validate_metric_inputs(
                    metric,
                    output_dict,
                )

                pred = output_dict[metric.prediction][batch_index]
                target = output_dict[metric.target][batch_index]

                try:
                    metric_output = metric(pred, target)

                except SystemExit as error:
                    log.error(
                        "SystemExit raised inside metric %s: code=%s",
                        metric.name,
                        error.code,
                    )
                    raise

                except Exception:
                    log.exception(
                        "Metric %s failed on sample %s",
                        metric.name,
                        sample_index,
                    )
                    raise

                value = self._process_metric_result(
                    metric=metric,
                    metric_output=metric_output,
                    sample_index=sample_index,
                    sample_result=sample_result,
                )

                self.metrics[metric.name].append(value)
                sample_result[metric.name] = value

            self.per_sample_results.append(sample_result)

    def compute(self):
        results = {}

        for name, values in self.metrics.items():
            values = np.asarray(values, dtype=np.float64)
            valid_values = values[np.isfinite(values)]

            if valid_values.size == 0:
                results[name] = {
                    "mean": None,
                    "std": None,
                    "n_valid": 0,
                    "n_total": int(values.size),
                }
                continue

            results[name] = {
                "mean": float(np.mean(valid_values)),
                "std": float(np.std(valid_values)),
                "n_valid": int(valid_values.size),
                "n_total": int(values.size),
            }

        return results

    def save_csv(self, path):
        """
        Saves the main per-sample scalar metrics.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        dataframe = pd.DataFrame(self.per_sample_results)
        dataframe.to_csv(path, index=False)

    def save_metric_csvs(self, output_dir):
        """
        Saves every secondary metric table in its own CSV.

        Generated filenames follow:

            <metric_name>__<table_name>.csv
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved_paths = {}

        for (metric_name, table_name), tables in self.metric_tables.items():
            if not tables:
                continue

            dataframe = pd.concat(
                tables,
                axis=0,
                ignore_index=True,
            )

            filename = f"{metric_name}__{table_name}.csv"
            path = output_dir / filename

            dataframe.to_csv(path, index=False)

            saved_paths[(metric_name, table_name)] = path

        return saved_paths

    def save_all(self, output_dir, main_filename="metrics.csv"):
        """
        Saves the scalar metrics and all secondary metric tables.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.save_csv(output_dir / main_filename)
        self.save_metric_csvs(output_dir)