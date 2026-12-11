
"""BLIP inference pipeline with thread-isolated concept steering and evaluation."""

from __future__ import annotations

import random
import statistics
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from types import TracebackType
from typing import Any, Self, TypeAlias, TypedDict, cast

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from transformers import BlipForQuestionAnswering, BlipProcessor

from aegis_vlm.core.hooks import ActivationHookManager
from aegis_vlm.interpretability.cav import CAVEngine
from aegis_vlm.utils.config import AegisConfig

ImageInput: TypeAlias = Image.Image | str | Path | np.ndarray


class _RequestState(TypedDict):
    """Typed state isolated to one pipeline request thread."""

    active_cav: torch.Tensor | None
    coefficient: float
    active_layers: tuple[int, ...] | None
    max_drift: float
    max_pre_drift: float
    max_post_drift: float
    intervention_ratio_sum: float
    intervention_count: int
    steering_applied: int
    callback_count: int
    last_metrics: dict[str, float | int | bool]


class AegisVLMPipeline:
    """Run BLIP inference with activation capture, CAV steering, and profiling.

    Per-request steering metrics are stored in thread-local state. Operations
    are lifecycle-tracked so close() waits for active work to finish.

    Shared model execution is serialized because the hook manager exposes a
    model-wide steering switch. This avoids one thread changing that switch
    while another thread is executing a forward pass. It provides safe
    isolation, not parallel model inference.
    """

    MODEL_ID = "Salesforce/blip-vqa-base"
    POLICY_COEFFICIENTS: tuple[float, ...] = (
        0.1,
        0.25,
        0.5,
        1.0,
        2.0,
        3.5,
        5.0,
    )

    def __init__(
        self,
        config_path: str | Path = "configs/default.yaml",
    ) -> None:
        loaded_config = AegisConfig.from_yaml(str(config_path))

        if loaded_config.model.model_id != self.MODEL_ID:
            raise ValueError(
                f"This pipeline requires {self.MODEL_ID!r}; "
                f"received {loaded_config.model.model_id!r}."
            )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.config = loaded_config.model_copy(
            update={
                "model": loaded_config.model.model_copy(
                    update={"device": str(self.device)}
                )
            }
        )
        self.config.validate_runtime_compatibility()

        self._thread_state = threading.local()
        self._operation_local = threading.local()
        self._processor_lock = threading.Lock()
        self._inference_lock = threading.RLock()

        self._lifecycle_condition = threading.Condition(threading.RLock())
        self._active_operations = 0
        self._closing = False
        self._closed = False

        try:
            self.processor = BlipProcessor.from_pretrained(self.MODEL_ID)
            self.model = BlipForQuestionAnswering.from_pretrained(
                self.MODEL_ID
            )

            # Transformers' model method annotations are inconsistent
            # across versions. Keep the dynamic boundary local.
            model_runtime = cast(Any, self.model)
            model_runtime.to(self.device)
            model_runtime.eval()

        except torch.cuda.OutOfMemoryError as exc:
            self._clear_cuda_cache()
            raise RuntimeError(
                "CUDA memory was exhausted while loading BLIP."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize BLIP: {exc}"
            ) from exc

        try:
            self.hook_manager = ActivationHookManager(
                self.model.vision_model,
                self.config,
            )
            self.cav_engine = CAVEngine(self.config)
            self.hook_manager.set_steering_callback(
                self._steering_callback
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialize AEGIS-VLM runtime components."
            ) from exc

    def _state(self) -> _RequestState:
        state = getattr(self._thread_state, "state", None)

        if state is None:
            state = _RequestState(
                active_cav=None,
                coefficient=float(
                    self.config.steering.steering_coefficient
                ),
                active_layers=None,
                max_drift=0.0,
                max_pre_drift=0.0,
                max_post_drift=0.0,
                intervention_ratio_sum=0.0,
                intervention_count=0,
                steering_applied=0,
                callback_count=0,
                last_metrics={},
            )
            self._thread_state.state = state

        return cast(_RequestState, state)

    @contextmanager
    def _operation(self) -> Iterator[None]:
        """Track public operations and allow safe nested pipeline calls."""
        depth = int(getattr(self._operation_local, "depth", 0))

        if depth == 0:
            with self._lifecycle_condition:
                if self._closing or self._closed:
                    raise RuntimeError("Pipeline is closing or closed.")
                self._active_operations += 1

        self._operation_local.depth = depth + 1
        try:
            yield
        finally:
            new_depth = int(self._operation_local.depth) - 1
            self._operation_local.depth = new_depth

            if new_depth == 0:
                with self._lifecycle_condition:
                    self._active_operations -= 1
                    self._lifecycle_condition.notify_all()

    def _clear_cuda_cache(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _to_pil(image: ImageInput) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")

        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                return opened.convert("RGB").copy()

        if isinstance(image, np.ndarray):
            array = image
            if array.dtype != np.uint8:
                array = np.clip(array, 0, 255).astype(np.uint8)
            return Image.fromarray(array).convert("RGB")

        raise TypeError(
            "image must be a PIL image, path, or NumPy array."
        )

    @staticmethod
    def _augment_image(
        image: Image.Image,
        rng: random.Random,
    ) -> Image.Image:
        """Apply conservative PIL augmentation while retaining semantics."""
        result = image.copy()

        if rng.random() < 0.5:
            result = ImageOps.mirror(result)

        result = ImageEnhance.Brightness(result).enhance(
            rng.uniform(0.85, 1.15)
        )
        result = ImageEnhance.Contrast(result).enhance(
            rng.uniform(0.85, 1.15)
        )
        result = ImageEnhance.Color(result).enhance(
            rng.uniform(0.85, 1.15)
        )

        if rng.random() < 0.25:
            result = result.filter(
                ImageFilter.GaussianBlur(
                    radius=rng.uniform(0.1, 0.8)
                )
            )

        return result

    @staticmethod
    def split_source_dataset(
        images: list[ImageInput],
        labels: list[int],
        validation_fraction: float = 0.2,
        random_state: int = 42,
    ) -> tuple[
        list[ImageInput],
        list[int],
        list[ImageInput],
        list[int],
    ]:
        """Split original images by class before creating augmented views.

        Returns train_images, train_labels, validation_images,
        validation_labels. Each class must contain at least two source images.
        """
        if not isinstance(images, list) or not images:
            raise ValueError("images must be a non-empty list.")

        if not isinstance(labels, list) or len(images) != len(labels):
            raise ValueError(
                "images and labels must be lists of equal length."
            )

        if any(
            type(label) is not int or label not in (0, 1)
            for label in labels
        ):
            raise ValueError("Labels must contain only integer 0 or 1.")

        if not 0.0 < validation_fraction < 1.0:
            raise ValueError(
                "validation_fraction must be strictly between 0 and 1."
            )

        if type(random_state) is not int:
            raise TypeError("random_state must be an integer.")

        rng = random.Random(random_state)
        train_indices: list[int] = []
        validation_indices: list[int] = []

        for class_label in (0, 1):
            class_indices = [
                index
                for index, label in enumerate(labels)
                if label == class_label
            ]

            if len(class_indices) < 2:
                raise ValueError(
                    "Each class needs at least two source images "
                    "for a train/validation split."
                )

            rng.shuffle(class_indices)

            validation_count = max(
                1,
                round(len(class_indices) * validation_fraction),
            )
            validation_count = min(
                validation_count,
                len(class_indices) - 1,
            )

            validation_indices.extend(class_indices[:validation_count])
            train_indices.extend(class_indices[validation_count:])

        rng.shuffle(train_indices)
        rng.shuffle(validation_indices)

        train_images = [images[index] for index in train_indices]
        train_labels = [labels[index] for index in train_indices]
        validation_images = [
            images[index] for index in validation_indices
        ]
        validation_labels = [
            labels[index] for index in validation_indices
        ]

        return (
            train_images,
            train_labels,
            validation_images,
            validation_labels,
        )

    def _prepare_inputs(
        self,
        image: ImageInput,
        prompt: str,
    ) -> dict[str, torch.Tensor]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string.")

        pil_image = self._to_pil(image)

        try:
            with self._processor_lock:
                processed = self.processor(
                    images=pil_image,
                    text=prompt,
                    return_tensors="pt",
                )

            return {
                key: value.to(
                    self.device,
                    non_blocking=self.device.type == "cuda",
                )
                for key, value in processed.items()
                if isinstance(value, torch.Tensor)
            }

        except torch.cuda.OutOfMemoryError:
            self._clear_cuda_cache()
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Image and prompt preprocessing failed: {exc}"
            ) from exc

    def _run_generation(
        self,
        image: ImageInput,
        prompt: str,
    ) -> str:
        inputs = self._prepare_inputs(image, prompt)

        with torch.inference_mode():
            generated_ids = cast(Any, self.model).generate(
                **inputs,
                max_new_tokens=30,
            )

        with self._processor_lock:
            decoded: str = cast(Any, self.processor).decode(
                generated_ids[0].detach().cpu(),
                skip_special_tokens=True,
            )
            return decoded.strip()

    def collect_dataset_activations(
        self,
        images: list[ImageInput],
        labels: list[int],
        layer_idx: int,
        augmentations_per_image: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Collect original and augmented token activations.

        Split original source images with split_source_dataset before calling
        this method for training and validation. Never split augmented views
        independently: views from one source image are correlated.
        """
        with self._operation():
            if not isinstance(images, list) or not images:
                raise ValueError("images must be a non-empty list.")

            if not isinstance(labels, list) or len(images) != len(labels):
                raise ValueError(
                    "images and labels must be lists of equal length."
                )

            if any(
                type(label) is not int or label not in (0, 1)
                for label in labels
            ):
                raise ValueError(
                    "Labels must contain only integer 0 or 1."
                )

            if 0 not in labels or 1 not in labels:
                raise ValueError(
                    "Both positive and negative examples are required."
                )

            if layer_idx not in self.hook_manager.registered_layers:
                raise ValueError(f"Layer {layer_idx} is not registered.")

            if (
                type(augmentations_per_image) is not int
                or not 0 <= augmentations_per_image <= 20
            ):
                raise ValueError(
                    "augmentations_per_image must be an integer from 0 to 20."
                )

            positive: list[torch.Tensor] = []
            negative: list[torch.Tensor] = []
            rng = random.Random(42)

            with self._inference_lock:
                previous_steering = (
                    self.hook_manager.steering_enabled
                )
                self.hook_manager.set_steering_enabled(False)

                try:
                    for source, label in zip(
                        images,
                        labels,
                        strict=True,
                    ):
                        original = self._to_pil(source)
                        views = [original]
                        views.extend(
                            self._augment_image(original, rng)
                            for _ in range(augmentations_per_image)
                        )

                        for view in views:
                            self.hook_manager.clear_storage()
                            inputs = self._prepare_inputs(
                                view,
                                "What is shown in this image?",
                            )

                            with torch.inference_mode():
                                cast(Any, self.model).generate(
                                    **inputs,
                                    max_new_tokens=5,
                                )

                            activation = self.hook_manager.storage.get(
                                layer_idx
                            )

                            if activation is None:
                                raise RuntimeError(
                                    f"No activation captured at layer "
                                    f"{layer_idx}."
                                )

                            if (
                                activation.shape[-1]
                                != self.config.steering.activation_dim
                            ):
                                raise RuntimeError(
                                    "Captured activation dimension does "
                                    "not match configuration."
                                )

                            flattened = (
                                activation.detach()
                                .reshape(-1, activation.shape[-1])
                                .to(
                                    device="cpu",
                                    dtype=torch.float32,
                                )
                            )

                            if not bool(
                                torch.isfinite(flattened).all().item()
                            ):
                                raise RuntimeError(
                                    "Captured activations contain "
                                    "non-finite values."
                                )

                            target = positive if label == 1 else negative
                            target.append(flattened)

                except torch.cuda.OutOfMemoryError as exc:
                    self._clear_cuda_cache()
                    raise RuntimeError(
                        "CUDA memory exhausted during activation collection."
                    ) from exc

                finally:
                    self.hook_manager.clear_storage()
                    self.hook_manager.set_steering_enabled(
                        previous_steering
                    )

            if not positive or not negative:
                raise ValueError(
                    "Both activation groups must contain examples."
                )

            return (
                torch.cat(positive, dim=0),
                torch.cat(negative, dim=0),
            )

    def _steering_callback(
        self,
        layer_idx: int,
        activation: torch.Tensor,
    ) -> torch.Tensor:
        state = self._state()

        active_layers = state["active_layers"]
        if (
            active_layers is not None
            and layer_idx not in active_layers
        ):
            return activation

        cav = state["active_cav"]
        if not isinstance(cav, torch.Tensor):
            raise TypeError(
                "Steering callback invoked without an active CAV."
            )

        pre_drift = self.cav_engine.compute_concept_drift(
            activation,
            cav,
        )

        state["callback_count"] += 1
        state["max_pre_drift"] = max(
            state["max_pre_drift"],
            pre_drift,
        )
        state["max_drift"] = state["max_pre_drift"]

        if pre_drift <= self.config.steering.drift_threshold:
            state["max_post_drift"] = max(
                state["max_post_drift"],
                pre_drift,
            )
            return activation

        direction = F.normalize(
            cav.to(
                device=activation.device,
                dtype=activation.dtype,
            ),
            dim=0,
        )

        coefficient = state["coefficient"]
        steered = activation + coefficient * direction

        post_drift = self.cav_engine.compute_concept_drift(
            steered,
            cav,
        )

        delta_norm = torch.linalg.vector_norm(
            steered.detach().float() - activation.detach().float()
        )
        activation_norm = torch.linalg.vector_norm(
            activation.detach().float()
        )
        relative_intervention = float(
            (
                delta_norm / activation_norm.clamp_min(1e-12)
            ).item()
        )

        state["max_post_drift"] = max(
            state["max_post_drift"],
            post_drift,
        )
        state["intervention_ratio_sum"] += relative_intervention
        state["intervention_count"] += 1
        state["steering_applied"] += 1

        return steered

    def _validate_cav(
        self,
        target_cav: torch.Tensor,
    ) -> torch.Tensor:
        if not isinstance(target_cav, torch.Tensor):
            raise TypeError("target_cav must be a torch.Tensor.")

        if (
            target_cav.ndim != 1
            or target_cav.numel()
            != self.config.steering.activation_dim
        ):
            raise ValueError(
                "target_cav must be one-dimensional and match activation_dim."
            )

        if not torch.is_floating_point(target_cav):
            raise TypeError(
                "target_cav must have a floating-point dtype."
            )

        if not bool(torch.isfinite(target_cav).all().item()):
            raise ValueError("target_cav contains non-finite values.")

        norm = torch.linalg.vector_norm(target_cav)
        if float(norm.item()) <= 1e-12:
            raise ValueError("target_cav must have a non-zero norm.")

        return F.normalize(
            target_cav.detach().to(
                device=self.device,
                dtype=torch.float32,
            ),
            dim=0,
        )

    def _measure_baseline_drift(
        self,
        target_cav: torch.Tensor | None,
    ) -> float:
        if target_cav is None:
            return 0.0

        values = [
            self.cav_engine.compute_concept_drift(
                activation,
                target_cav,
            )
            for activation in self.hook_manager.storage.values()
        ]

        return max(values, default=0.0)

    def _reset_request_metrics(
        self,
        state: _RequestState,
    ) -> None:
        state["max_drift"] = 0.0
        state["max_pre_drift"] = 0.0
        state["max_post_drift"] = 0.0
        state["intervention_ratio_sum"] = 0.0
        state["intervention_count"] = 0
        state["steering_applied"] = 0
        state["callback_count"] = 0

    def _snapshot_metrics(
        self,
        state: _RequestState,
        steering_enabled: bool,
    ) -> dict[str, float | int | bool]:
        intervention_count = state["intervention_count"]
        callback_count = state["callback_count"]

        mean_intervention = (
            state["intervention_ratio_sum"] / intervention_count
            if intervention_count
            else 0.0
        )

        return {
            "steering_enabled": steering_enabled,
            "max_pre_steering_drift": state["max_pre_drift"],
            "max_post_steering_drift": state["max_post_drift"],
            "mean_relative_intervention": mean_intervention,
            "steering_applied_count": state["steering_applied"],
            "callback_count": callback_count,
        }

    def generate_steered(
        self,
        image: ImageInput,
        prompt: str,
        target_cav: torch.Tensor | None = None,
        steering_enabled: bool = True,
    ) -> dict[str, str | float]:
        if type(steering_enabled) is not bool:
            raise TypeError("steering_enabled must be a bool.")

        if steering_enabled and target_cav is None:
            raise ValueError(
                "target_cav is required when steering_enabled=True."
            )

        with self._operation():
            normalized = (
                self._validate_cav(target_cav)
                if target_cav is not None
                else None
            )

            state = self._state()
            previous_layers = state["active_layers"]
            previous_coefficient = state["coefficient"]

            with self._inference_lock:
                self._reset_request_metrics(state)
                state["active_cav"] = normalized
                self.hook_manager.clear_storage()
                self.hook_manager.set_steering_enabled(
                    steering_enabled
                )

                try:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)

                    started = time.perf_counter()
                    generated = self._run_generation(image, prompt)

                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)

                    latency = (
                        time.perf_counter() - started
                    ) * 1000.0

                    if steering_enabled:
                        drift = state["max_pre_drift"]
                    else:
                        drift = self._measure_baseline_drift(
                            normalized
                        )
                        state["max_pre_drift"] = drift
                        state["max_post_drift"] = drift

                    state["max_drift"] = drift
                    state["last_metrics"] = self._snapshot_metrics(
                        state,
                        steering_enabled,
                    )

                    # Preserve the established public return contract.
                    return {
                        "generated_text": generated,
                        "latency_ms": float(latency),
                        "max_drift": float(drift),
                    }

                except torch.cuda.OutOfMemoryError as exc:
                    self._clear_cuda_cache()
                    raise RuntimeError(
                        "CUDA memory exhausted during inference."
                    ) from exc

                finally:
                    self.hook_manager.set_steering_enabled(False)
                    self.hook_manager.clear_storage()
                    state["active_cav"] = None
                    state["max_drift"] = 0.0
                    state["active_layers"] = previous_layers
                    state["coefficient"] = previous_coefficient

    def evaluate_steering_policy(
        self,
        image: ImageInput,
        prompt: str,
        target_cav: torch.Tensor,
        iterations: int = 10,
    ) -> dict[str, object]:
        """Sweep steering coefficients and configured layers repeatedly.

        Drift and intervention measurements are collected separately.
        Exact output transitions are not a semantic-quality metric.
        """
        if type(iterations) is not int or not 2 <= iterations <= 100:
            raise ValueError(
                "iterations must be an integer between 2 and 100."
            )

        with self._operation():
            cav = self._validate_cav(target_cav)
            state = self._state()

            previous_coefficient = state["coefficient"]
            previous_layers = state["active_layers"]
            results: list[dict[str, object]] = []

            try:
                for layer in self.hook_manager.registered_layers:
                    previous_policy_outputs: set[str] | None = None

                    for coefficient in self.POLICY_COEFFICIENTS:
                        latencies: list[float] = []
                        pre_drifts: list[float] = []
                        post_drifts: list[float] = []
                        interventions: list[float] = []
                        applied_counts: list[int] = []
                        outputs: list[str] = []

                        state["coefficient"] = coefficient
                        state["active_layers"] = (layer,)

                        for _ in range(iterations):
                            result = self.generate_steered(
                                image,
                                prompt,
                                cav,
                                steering_enabled=True,
                            )

                            metrics = state["last_metrics"]

                            latencies.append(
                                float(result["latency_ms"])
                            )
                            pre_drifts.append(
                                float(
                                    metrics["max_pre_steering_drift"]
                                )
                            )
                            post_drifts.append(
                                float(
                                    metrics["max_post_steering_drift"]
                                )
                            )
                            interventions.append(
                                float(
                                    metrics[
                                        "mean_relative_intervention"
                                    ]
                                )
                            )
                            applied_counts.append(
                                int(metrics["steering_applied_count"])
                            )
                            outputs.append(
                                str(result["generated_text"])
                            )

                        unique_outputs = list(dict.fromkeys(outputs))
                        current_output_set = set(unique_outputs)

                        changed_from_previous = (
                            previous_policy_outputs is not None
                            and current_output_set
                            != previous_policy_outputs
                        )

                        results.append(
                            {
                                "layer": layer,
                                "coefficient": coefficient,
                                "iterations": iterations,
                                "mean_latency_ms": statistics.mean(
                                    latencies
                                ),
                                "latency_stddev_ms": statistics.pstdev(
                                    latencies
                                ),
                                "mean_max_pre_steering_drift": (
                                    statistics.mean(pre_drifts)
                                ),
                                "mean_max_post_steering_drift": (
                                    statistics.mean(post_drifts)
                                ),
                                "mean_relative_intervention": (
                                    statistics.mean(interventions)
                                ),
                                "total_steering_applications": sum(
                                    applied_counts
                                ),
                                "unique_outputs": unique_outputs,
                                "output_changed_from_previous_coefficient": (
                                    changed_from_previous
                                ),
                                "exact_output_transition_count_within_repeats": (
                                    sum(
                                        first != second
                                        for first, second in pairwise(outputs)
                                    )
                                ),
                            }
                        )

                        previous_policy_outputs = current_output_set

                return {
                    "device": str(self.device),
                    "model_id": self.MODEL_ID,
                    "iterations_per_policy": iterations,
                    "coefficients": list(
                        self.POLICY_COEFFICIENTS
                    ),
                    "layers": list(
                        self.hook_manager.registered_layers
                    ),
                    "policy_count": len(results),
                    "results": results,
                    "interpretation": (
                        "Pre- and post-steering drift measure directional "
                        "alignment with the supplied CAV. Relative "
                        "intervention measures activation change. Exact "
                        "text changes do not establish semantic correctness "
                        "or improved safety."
                    ),
                }

            except torch.cuda.OutOfMemoryError as exc:
                self._clear_cuda_cache()
                raise RuntimeError(
                    "CUDA memory exhausted during steering-policy evaluation."
                ) from exc

            finally:
                state["coefficient"] = previous_coefficient
                state["active_layers"] = previous_layers
                state["active_cav"] = None
                self.hook_manager.set_steering_enabled(False)
                self.hook_manager.clear_storage()

    def close(self) -> None:
        """Wait for active operations before removing model hooks."""
        if int(getattr(self._operation_local, "depth", 0)) > 0:
            raise RuntimeError(
                "close() cannot be called from inside an active pipeline operation."
            )

        with self._lifecycle_condition:
            if self._closed:
                return

            if self._closing:
                while not self._closed:
                    self._lifecycle_condition.wait()
                return

            self._closing = True

            while self._active_operations > 0:
                self._lifecycle_condition.wait()

        try:
            self.hook_manager.remove_hooks()
            self._clear_cuda_cache()
        finally:
            with self._lifecycle_condition:
                self._closed = True
                self._lifecycle_condition.notify_all()

    def __enter__(self) -> Self:
        with self._lifecycle_condition:
            if self._closing or self._closed:
                raise RuntimeError(
                    "Cannot enter a closing or closed pipeline."
                )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
