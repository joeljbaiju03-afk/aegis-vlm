
"""Configuration infrastructure for the AEGIS-VLM library.

Defines validated configuration models and runtime compatibility checks
for hardware availability and Hugging Face model architecture metadata.
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict


class SteeringConfig(BaseModel):
    """Configuration parameters for activation monitoring and steering."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        validate_assignment=True,
    )

    steering_coefficient: float
    target_layers: list[int]
    activation_dim: int
    drift_threshold: float


class ModelConfig(BaseModel):
    """Configuration parameters for the vision-language model."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        validate_assignment=True,
    )

    model_id: str
    device: str = "cuda"
    quantization: str | None = None


class AegisConfig(BaseModel):
    """Unified configuration and runtime compatibility validation."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        validate_assignment=True,
    )

    steering: SteeringConfig
    model: ModelConfig

    @classmethod
    def from_yaml(cls, path: str) -> "AegisConfig":
        """Load and validate configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            A validated AegisConfig instance.

        Raises:
            FileNotFoundError: If the file does not exist.
            IsADirectoryError: If the path identifies a directory.
            OSError: If the file cannot be read.
            yaml.YAMLError: If YAML parsing fails.
            ValueError: If the YAML document is empty.
            TypeError: If the YAML root is not a mapping.
            pydantic.ValidationError: If configuration validation fails.
        """
        config_path = Path(path)

        if not config_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {config_path}"
            )

        if config_path.is_dir():
            raise IsADirectoryError(
                f"Expected a YAML file, received directory: {config_path}"
            )

        try:
            with config_path.open("r", encoding="utf-8-sig") as file:
                data: Any = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            raise yaml.YAMLError(
                f"Failed to parse YAML configuration "
                f"'{config_path}': {exc}"
            ) from exc
        except OSError as exc:
            raise OSError(
                f"Failed to read configuration "
                f"'{config_path}': {exc}"
            ) from exc

        if data is None:
            raise ValueError(
                f"Configuration file is empty: {config_path}"
            )

        if not isinstance(data, dict):
            raise TypeError(
                "Configuration YAML root must be a mapping."
            )

        return cls.model_validate(data)

    @staticmethod
    def _read_architecture_value(
        config: Any,
        attribute_names: tuple[str, ...],
    ) -> int | None:
        """Read the first valid positive integer architecture attribute.

        Args:
            config: Hugging Face model configuration object.
            attribute_names: Candidate attributes to inspect.

        Returns:
            The first positive integer value, or None if unavailable.
        """
        for attribute_name in attribute_names:
            value = getattr(config, attribute_name, None)

            if (
                isinstance(value, int)
                and not isinstance(value, bool)
                and value > 0
            ):
                return value

        return None

    def validate_runtime_compatibility(self) -> None:
        """Validate hardware availability and model graph compatibility.

        Checks CUDA availability when CUDA is selected, then retrieves
        model metadata without loading model weights. It checks the
        configured activation dimension and target layer indices against
        the matching model encoder architecture.

        Raises:
            RuntimeError: If required runtime dependencies are unavailable
                or Hugging Face metadata cannot be retrieved.
            ValueError: If hardware is unavailable, the model architecture
                cannot be resolved, the activation dimension does not
                match, or a target layer is out of range.
        """
        if self.model.device == "cuda":
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError(
                    "PyTorch is required for CUDA validation but is not "
                    "installed. Install a compatible PyTorch build."
                ) from exc

            if not torch.cuda.is_available():
                raise ValueError(
                    "CUDA is selected, but no compatible CUDA device "
                    "was detected. Check GPU availability and your "
                    "PyTorch CUDA installation, or select device='cpu'."
                )

        try:
            from transformers import AutoConfig
        except ImportError as exc:
            raise RuntimeError(
                "The transformers package is required for model "
                "architecture validation. Install it with "
                "'pip install transformers'."
            ) from exc

        try:
            model_config = AutoConfig.from_pretrained(
                self.model.model_id
            )
        except Exception as exc:
            raise RuntimeError(
                f"Unable to retrieve architecture metadata for "
                f"'{self.model.model_id}'. Check the model identifier, "
                "network connection, Hugging Face access permissions, "
                "and authentication token if the model is gated. "
                f"Original error: {type(exc).__name__}: {exc}"
            ) from exc

        architecture_configs: list[tuple[str, Any]] = [
            ("model", model_config),
        ]

        for attribute_name in ("vision_config", "text_config"):
            nested_config = getattr(
                model_config,
                attribute_name,
                None,
            )

            if nested_config is not None:
                architecture_configs.append(
                    (attribute_name, nested_config)
                )

        hidden_size_names = (
            "hidden_size",
            "d_model",
            "embed_dim",
        )
        layer_count_names = (
            "num_hidden_layers",
            "n_layer",
            "num_layers",
            "encoder_layers",
        )

        candidates: list[tuple[str, int, int]] = []

        for architecture_name, architecture_config in architecture_configs:
            hidden_size = self._read_architecture_value(
                architecture_config,
                hidden_size_names,
            )
            layer_count = self._read_architecture_value(
                architecture_config,
                layer_count_names,
            )

            if hidden_size is not None and layer_count is not None:
                candidates.append(
                    (architecture_name, hidden_size, layer_count)
                )

        if not candidates:
            raise ValueError(
                f"Could not determine both hidden size and layer count "
                f"from the architecture metadata for "
                f"'{self.model.model_id}'. The model may use an "
                "unsupported architecture configuration."
            )

        matching_candidates = [
            candidate
            for candidate in candidates
            if candidate[1] == self.steering.activation_dim
        ]

        if not matching_candidates:
            available_sizes = ", ".join(
                f"{name}={hidden_size}"
                for name, hidden_size, _ in candidates
            )

            raise ValueError(
                f"Activation dimension mismatch: configured "
                f"activation_dim={self.steering.activation_dim}, but "
                f"the model reports hidden sizes "
                f"[{available_sizes}]. Set activation_dim to match "
                "the encoder being steered."
            )

        matching_layer_counts = {
            candidate[2] for candidate in matching_candidates
        }

        if len(matching_layer_counts) > 1:
            architecture_details = ", ".join(
                f"{name}: hidden_size={hidden_size}, "
                f"num_layers={layer_count}"
                for name, hidden_size, layer_count in matching_candidates
            )

            raise ValueError(
                "Ambiguous model architecture: multiple encoders match "
                "the configured activation dimension but have different "
                f"layer counts. Matching encoders: {architecture_details}. "
                "The steering configuration must identify the intended "
                "encoder before layer validation can be completed."
            )

        selected_encoder, actual_hidden_size, num_hidden_layers = (
            matching_candidates[0]
        )

        if self.steering.activation_dim != actual_hidden_size:
            raise ValueError(
                f"Activation dimension mismatch for {selected_encoder}: "
                f"configured activation_dim="
                f"{self.steering.activation_dim}, model hidden_size="
                f"{actual_hidden_size}."
            )

        invalid_layers = [
            layer_index
            for layer_index in self.steering.target_layers
            if layer_index < 0 or layer_index >= num_hidden_layers
        ]

        if invalid_layers:
            raise ValueError(
                f"Invalid target layer indices for {selected_encoder}: "
                f"{invalid_layers}. Valid layer indices are 0 through "
                f"{num_hidden_layers - 1} "
                f"(total layers: {num_hidden_layers})."
            )
