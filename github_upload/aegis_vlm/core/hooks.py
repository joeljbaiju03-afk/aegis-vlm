
"""Thread-isolated PyTorch activation capture and steering hooks."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from types import TracebackType
from typing import Any, Self, cast

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from aegis_vlm.utils.config import AegisConfig

SteeringCallback = Callable[[int, torch.Tensor], torch.Tensor]


class ActivationHookManager:
    """Manage transformer hooks with thread-local activation state."""

    _LAYER_PATHS: tuple[str, ...] = (
        "model.layers",
        "language_model.model.layers",
        "transformer.h",
        "model.decoder.layers",
        "decoder.layers",
        "encoder.layer",
        "encoder.layers",
        "model.encoder.layer",
        "model.encoder.layers",
        "text_encoder.encoder.layer",
        "text_model.encoder.layers",
        "vision_model.encoder.layers",
        "vision_model.encoder.layer",
        "vit.encoder.layer",
        "model.vision_model.encoder.layers",
        "model.text_model.encoder.layers",
        "layers",
    )

    def __init__(
        self,
        model: nn.Module,
        config: AegisConfig,
        steering_callback: SteeringCallback | None = None,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module.")
        if not isinstance(config, AegisConfig):
            raise TypeError("config must be an AegisConfig instance.")
        if steering_callback is not None and not callable(
            steering_callback
        ):
            raise TypeError(
                "steering_callback must be callable or None."
            )

        self.model = model
        self.config = config
        self.steering_callback = steering_callback

        self._lock = threading.RLock()
        self._thread_state = threading.local()

        self._handles: list[
            tuple[RemovableHandle, nn.Module]
        ] = []

        self._owned_handle_ids: set[int] = set()
        self._closed = False

        (
            self._layer_collection_path,
            self._layers,
        ) = self._resolve_layer_collection()

        self._register_hooks()

    def _state(self) -> dict[str, Any]:
        """Return state belonging exclusively to the current thread."""
        state = getattr(self._thread_state, "state", None)

        if state is None:
            state = {
                "storage": {},
                "steering_enabled": False,
            }
            self._thread_state.state = state

        return state

    @property
    def steering_enabled(self) -> bool:
        return bool(self._state()["steering_enabled"])

    @steering_enabled.setter
    def steering_enabled(self, enabled: bool) -> None:
        self.set_steering_enabled(enabled)

    def set_steering_enabled(self, enabled: bool) -> None:
        if type(enabled) is not bool:
            raise TypeError("enabled must be a bool.")

        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "Cannot change steering after hooks are removed."
                )

            self._state()["steering_enabled"] = enabled

    @property
    def storage(self) -> dict[int, torch.Tensor]:
        """Return a snapshot of the current thread's activation cache."""
        return dict(self._state()["storage"])

    def clear_storage(self) -> None:
        """Clear the current thread's activation cache."""
        self._state()["storage"].clear()

    @property
    def registered_layers(self) -> tuple[int, ...]:
        return tuple(self.config.steering.target_layers)

    @property
    def layer_collection_path(self) -> str:
        return self._layer_collection_path

    @staticmethod
    def _resolve_attribute_path(
        root: nn.Module,
        path: str,
    ) -> Any | None:
        current: Any = root

        for part in path.split("."):
            if not hasattr(current, part):
                return None

            current = getattr(current, part)

        return current

    @staticmethod
    def _is_layer_collection(value: Any) -> bool:
        if isinstance(value, (nn.ModuleList, nn.Sequential)):
            return len(value) > 0

        return (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            and len(value) > 0
            and all(
                isinstance(layer, nn.Module)
                for layer in value
            )
        )

    def _resolve_layer_collection(
        self,
    ) -> tuple[str, Sequence[nn.Module]]:
        candidates: list[tuple[str, Sequence[nn.Module]]] = []

        for path in self._LAYER_PATHS:
            collection = self._resolve_attribute_path(
                self.model,
                path,
            )

            if self._is_layer_collection(collection):
                validated_collection = cast(
                    Sequence[nn.Module],
                    collection,
                )
                candidates.append((path, validated_collection))

        unique: dict[
            tuple[int, ...],
            tuple[str, Sequence[nn.Module]],
        ] = {}

        for path, collection in candidates:
            key = tuple(id(layer) for layer in collection)
            unique.setdefault(key, (path, collection))

        if not unique:
            raise ValueError(
                "Could not locate a supported transformer layer "
                f"collection inside {type(self.model).__name__}."
            )

        if len(unique) != 1:
            paths = [
                path
                for path, _ in unique.values()
            ]
            raise ValueError(
                f"Ambiguous transformer architecture: {paths}"
            )

        return next(iter(unique.values()))

    def _register_hooks(self) -> None:
        targets = self.config.steering.target_layers

        if not targets:
            raise ValueError(
                "At least one target layer is required."
            )

        if len(set(targets)) != len(targets):
            raise ValueError(
                "target_layers must not contain duplicates."
            )

        invalid = [
            index
            for index in targets
            if index < 0 or index >= len(self._layers)
        ]

        if invalid:
            raise ValueError(
                f"Invalid target layer indices: {invalid}; "
                f"valid range is 0 to {len(self._layers) - 1}."
            )

        try:
            for index in targets:
                layer = self._layers[index]

                handle = layer.register_forward_hook(
                    self._create_hook(index)
                )

                self._handles.append((handle, layer))
                self._owned_handle_ids.add(handle.id)

        except Exception as exc:
            self.remove_hooks()
            raise RuntimeError(
                "Failed to register activation hooks."
            ) from exc

    def _create_hook(
        self,
        layer_index: int,
    ) -> Callable[
        [nn.Module, tuple[Any, ...], Any],
        Any,
    ]:
        def hook(
            module: nn.Module,
            inputs: tuple[Any, ...],
            output: Any,
        ) -> Any:
            del module, inputs

            activation = self._extract_activation(output)
            state = self._state()

            with self._lock:
                if self._closed:
                    return output

                callback = self.steering_callback

            state["storage"][layer_index] = (
                activation.detach().clone()
            )

            if not state["steering_enabled"]:
                return output

            if callback is None:
                raise RuntimeError(
                    "Steering is enabled but no callback is configured."
                )

            replacement = callback(
                layer_index,
                activation,
            )

            self._validate_steered_activation(
                activation,
                replacement,
            )

            return self._replace_activation(
                output,
                replacement,
            )

        return hook

    @staticmethod
    def _extract_activation(output: Any) -> torch.Tensor:
        if isinstance(output, torch.Tensor):
            activation = output
        elif isinstance(output, (tuple, list)) and output:
            activation = output[0]
        else:
            activation = None

        if not isinstance(activation, torch.Tensor):
            raise TypeError(
                "Layer output must be a tensor or a non-empty "
                "tuple/list beginning with a tensor."
            )

        if (
            activation.ndim < 2
            or not torch.is_floating_point(activation)
        ):
            raise ValueError(
                "Captured activation must be a floating-point "
                "tensor with at least two dimensions."
            )

        return activation

    @staticmethod
    def _validate_steered_activation(
        original: torch.Tensor,
        replacement: torch.Tensor,
    ) -> None:
        if not isinstance(replacement, torch.Tensor):
            raise TypeError(
                "Steering callback must return a torch.Tensor."
            )

        if replacement.shape != original.shape:
            raise ValueError(
                "Steered activation shape must match the original shape."
            )

        if (
            replacement.device != original.device
            or replacement.dtype != original.dtype
        ):
            raise ValueError(
                "Steered activation device and dtype must match "
                "the original."
            )

        if not bool(
            torch.isfinite(replacement).all().item()
        ):
            raise ValueError(
                "Steered activation contains non-finite values."
            )

    @staticmethod
    def _replace_activation(
        output: Any,
        replacement: torch.Tensor,
    ) -> Any:
        if isinstance(output, torch.Tensor):
            return replacement

        if isinstance(output, tuple):
            return (replacement, *output[1:])

        if isinstance(output, list):
            return [replacement, *output[1:]]

        raise TypeError(
            "Unsupported layer output structure."
        )

    def set_steering_callback(
        self,
        callback: SteeringCallback | None,
    ) -> None:
        if callback is not None and not callable(callback):
            raise TypeError(
                "callback must be callable or None."
            )

        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "Cannot update callback after hooks are removed."
                )

            self.steering_callback = callback

    def count_active_handles(self) -> int:
        """Count manager-owned hooks still registered on model modules."""
        with self._lock:
            active_ids: set[int] = set()

            for module in self.model.modules():
                active_ids.update(
                    self._owned_handle_ids.intersection(
                        module._forward_hooks
                    )
                )

            return len(active_ids)

    def remove_hooks(self) -> None:
        """Remove hooks and clear the current thread's activation state."""
        with self._lock:
            if not self._closed:
                for handle, _ in self._handles:
                    handle.remove()

                self._handles.clear()
                self.steering_callback = None
                self._closed = True

            self.clear_storage()
            self._state()["steering_enabled"] = False

    def __enter__(self) -> Self:
        with self._lock:
            if self._closed:
                raise RuntimeError(
                    "Cannot enter a closed ActivationHookManager."
                )

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.remove_hooks()
