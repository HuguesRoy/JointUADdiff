import torch
from metrics.metric_handler import MetricHandler
import csv
import os
import platform
from time import perf_counter
from tqdm import tqdm
import logging
from interfaces.outputs import normalize_prediction_output

log = logging.getLogger(__name__)

class Tester:
    """
    Modular testing pipeline for evaluating a trained model.

    The `Tester` orchestrates model inference, metric evaluation, and output saving
    during testing or validation. It integrates seamlessly with modular components
    such as `MetricHandler` (for quantitative evaluation) and `SaverHandler`
    (for qualitative or tensor output storage).

    Parameters
    ----------
    predictor : torch.nn.Module
        The trained model or predictor to evaluate. Must implement a `predict(x, mask)`
        method that returns a tuple of tensors.
    test_config : object
        Configuration object containing testing parameters. Must include the `device` attribute.
    data_wrapper : callable
        Wrapper class or function that prepares a batch dictionary for the predictor.
        Typically returns a dict with keys such as `"x"`, `"mask"`, `"seg"`, etc.
    output_dir : str
        Directory where metrics and results will be saved.
    metrics : list, optional
        List of metric objects passed to the `MetricHandler`. If `None`, no metrics are computed.
    saver : SaverHandler, optional
        Handler responsible for saving tensors or images. If `None`, no outputs are saved.

    Attributes
    ----------
    predictor : torch.nn.Module
        Model used for inference.
    metric_handler : MetricHandler or None
        Handles computation and aggregation of evaluation metrics.
    saver : SaverHandler or None
        Handles saving of model outputs during testing.
    output_results : str
        Directory where outputs (e.g. metrics, tensors) are stored.
    data_wrapper : callable
        Function or class that formats input batches for the predictor.
    device : str
        Device on which inference is performed (e.g., `'cuda'` or `'cpu'`).

    Methods
    -------
    test(test_loader)
        Runs prediction, metrics and saving. Always exports inference_timing.csv
        and inference_timing_per_batch.csv and returns the timing summary.
        Only predict is timed; wrapping, output normalization, metrics and I/O
        are excluded. The first timing_warmup_batches (default: 1) are excluded
        only from steady-state statistics, while global statistics include all
        batches. Keep hardware, input shape/dtype, batch size and warmup settings
        identical when comparing methods.

    Example
    -------
    >>> tester = Tester(
    ...     predictor=model,
    ...     test_config=cfg.test,
    ...     data_wrapper=ClinicaDLWrapper,
    ...     output_dir="results",
    ...     metrics=[DiceMetric(), MAEMetric()],
    ...     saver=SaverHandler(output_dir="results/tensors", save_indices=[0, 2, 18])
    ... )
    >>> tester.test(test_loader)
    """
    def __init__(
        self,
        predictor,
        test_config,
        data_wrapper,
        output_dir,
        metrics = None,
        saver = None,
    ):
        self._init_config(test_config)
        self.predictor = predictor
        self.predictor.to(self.device)
        self.metric_handler = MetricHandler(metrics) if metrics else None
        self.saver = saver
        self.output_results = output_dir
        self.data_wrapper = data_wrapper

    def _init_config(self, config):
        self.device = config.device
        # Initial batches are still evaluated and timed, but are excluded from
        # the steady-state throughput. No extra stochastic predictions are run.
        self.timing_warmup_batches = getattr(config, "timing_warmup_batches", 1)
        if (
            isinstance(self.timing_warmup_batches, bool)
            or not isinstance(self.timing_warmup_batches, int)
            or self.timing_warmup_batches < 0
        ):
            raise ValueError("timing_warmup_batches must be a non-negative integer.")

    def _synchronize(self):
        device = torch.device(self.device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def _save_inference_timing(self, batch_timings, test_loader):
        """Export predict-only wall time, including CPU work inside predict.

        Global throughput is samples / sum(batch times), never an average of
        batch throughputs. Empty runs have zero duration and undefined rates.
        """
        device = torch.device(self.device)
        measured = [row for row in batch_timings if not row["is_warmup"]]
        num_samples = sum(row["batch_size"] for row in batch_timings)
        total_seconds = sum(row["inference_time_s"] for row in batch_timings)
        measured_samples = sum(row["batch_size"] for row in measured)
        measured_seconds = sum(row["inference_time_s"] for row in measured)
        summary = {
            "predictor": f"{type(self.predictor).__module__}.{type(self.predictor).__qualname__}",
            "timed_method": "predict",
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda" else platform.processor() or platform.machine()
            ),
            "hostname": platform.node(),
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "torch_num_threads": torch.get_num_threads(),
            "cuda_synchronized": device.type == "cuda",
            "configured_batch_size": getattr(test_loader, "batch_size", None),
            "num_batches": len(batch_timings),
            "num_samples": num_samples,
            "total_inference_time_s": total_seconds,
            "samples_per_second": num_samples / total_seconds if total_seconds else None,
            "mean_batch_time_s": total_seconds / len(batch_timings) if batch_timings else None,
            "mean_sample_time_s": total_seconds / num_samples if num_samples else None,
            "configured_warmup_batches": self.timing_warmup_batches,
            "num_warmup_batches": len(batch_timings) - len(measured),
            "num_measured_batches": len(measured),
            "num_measured_samples": measured_samples,
            "steady_state_inference_time_s": measured_seconds,
            "steady_state_samples_per_second": (
                measured_samples / measured_seconds if measured_seconds else None
            ),
        }
        os.makedirs(self.output_results, exist_ok=True)
        batch_fields = [
            "batch_index", "batch_size", "input_shape", "input_dtype",
            "input_device", "is_warmup", "inference_time_s", "samples_per_second",
        ]
        for filename, fields, rows in (
            ("inference_timing.csv", list(summary), [summary]),
            ("inference_timing_per_batch.csv", batch_fields, batch_timings),
        ):
            with open(os.path.join(self.output_results, filename), "w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        return summary

    @torch.no_grad()
    def test(self, test_loader):
        log.info(f"Test loader length: {len(test_loader)}")

        if self.metric_handler:
            self.metric_handler.reset()

        sample_offset = 0
        batch_timings = []

        for batch_idx, batch in enumerate(tqdm(test_loader)):
            dict_ord = self.data_wrapper(batch)

            # Capture the real input size before predict can modify the batch.
            input_tensor = dict_ord.get("image")
            if not isinstance(input_tensor, torch.Tensor):
                input_tensor = next(
                    value for value in dict_ord.values()
                    if isinstance(value, torch.Tensor) and value.ndim > 0
                )
            actual_batch_size = input_tensor.shape[0]
            timing = {
                "batch_index": batch_idx,
                "batch_size": actual_batch_size,
                "input_shape": str(tuple(input_tensor.shape)),
                "input_dtype": str(input_tensor.dtype),
                "input_device": str(input_tensor.device),
                "is_warmup": batch_idx < self.timing_warmup_batches,
            }
            self._synchronize()
            start = perf_counter()
            output_dict = self.predictor.predict(dict_ord)
            self._synchronize()
            elapsed = perf_counter() - start
            timing.update(
                inference_time_s=elapsed,
                samples_per_second=actual_batch_size / elapsed if elapsed else None,
            )
            batch_timings.append(timing)

            output_dict = normalize_prediction_output(
                output_dict,
                batch=dict_ord,
                context=f"{self.predictor.__class__.__name__}",
            )

            log.debug("[DEBUG] Exiting predictor")

            if "index" in dict_ord and dict_ord["index"] is not None:
                sample_indices = dict_ord["index"]

                if isinstance(sample_indices, torch.Tensor):
                    sample_indices = sample_indices.detach().cpu().tolist()
                else:
                    sample_indices = list(sample_indices)
            else:
                sample_indices = list(
                    range(
                        sample_offset,
                        sample_offset + actual_batch_size,
                    )
                )

            if len(sample_indices) != actual_batch_size:
                raise ValueError(
                    "The number of sample indices does not match the actual "
                    f"batch size: {len(sample_indices)} != {actual_batch_size}."
                )

            if self.saver:
                self.saver.save_batch(
                    batch_idx,
                    actual_batch_size,
                    output_dict,
                    sample_indices,
                )

            if self.metric_handler:
                self.metric_handler.update(
                    output_dict,
                    sample_indices=sample_indices,
                )

            sample_offset += actual_batch_size

        timing_summary = self._save_inference_timing(batch_timings, test_loader)

        if self.metric_handler:
            results = self.metric_handler.compute()
            print("Test metrics:", results)

            self.metric_handler.save_all(
                output_dir=self.output_results,
                main_filename="per_sample_metrics.csv",
            )

        return timing_summary

    # @torch.no_grad()
    # def test(self, test_loader):
    #     log.info(f"Test loader length: {len(test_loader)}")

    #     if self.metric_handler:
    #         self.metric_handler.reset()

    #     for batch_idx, batch in enumerate(tqdm(test_loader)):
    #         dict_ord = self.data_wrapper(batch)
    #         if hasattr(self.predictor, "benchmark_step"):
    #             output_dict = self.predictor.benchmark_step(dict_ord)
    #         else:
    #             output_dict = self.predictor.predict(dict_ord)
    #             output_dict = normalize_prediction_output(
    #                 output_dict,
    #                 batch=dict_ord,
    #                 context=f"{self.predictor.__class__.__name__}.predict",
    #             )

    #         log.debug("[DEBUG] Exiting predictor")

    #         sample_indices = dict_ord.get(
    #             "index",
    #             list(
    #                 range(
    #                     batch_idx * test_loader.batch_size,
    #                     (batch_idx + 1) * test_loader.batch_size,
    #                 )
    #             ),
    #         )

    #         if self.saver:
    #             self.saver.save_batch(
    #                 batch_idx, test_loader.batch_size, output_dict, sample_indices
    #             )

    #         if self.metric_handler:
    #             self.metric_handler.update(output_dict, sample_indices=sample_indices)

    #     if self.metric_handler:
    #         results = self.metric_handler.compute()
    #         print("Test metrics:", results)
    #         self.metric_handler.save_csv(
    #             os.path.join(self.output_results, "per_sample_metrics.csv")
    #         )
