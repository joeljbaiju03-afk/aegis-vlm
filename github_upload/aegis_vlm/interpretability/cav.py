
"""Concept Activation Vector extraction and manipulation engine.

This module provides functionality for learning linear concept directions
from neural network activations, measuring concept alignment drift, and
serializing learned Concept Activation Vectors (CAVs).
"""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.svm import LinearSVC

from aegis_vlm.utils.config import AegisConfig

PathLike: TypeAlias = str | Path


class CAVEngine:
    """Extracts, evaluates, and manages Concept Activation Vectors.

    The engine learns a linear separating hyperplane between positive
    concept activations and negative control activations using a
    Support Vector Machine.

    The normalized SVM coefficient vector represents the learned
    concept direction.

    Attributes:
        device: PyTorch execution device.
        c: Regularization parameter used by LinearSVC.
        max_iter: Maximum number of SVM optimization iterations.
        random_state: Random seed used by the classifier.
    """

    def __init__(
        self,
        config: AegisConfig,
        c: float = 1.0,
        max_iter: int = 10000,
        random_state: int = 42,
    ) -> None:
        """Initialize the CAV engine.

        Args:
            config: Validated AEGIS-VLM configuration.
            c: Positive SVM regularization parameter.
            max_iter: Maximum number of optimization iterations.
            random_state: Random seed for reproducibility.

        Raises:
            TypeError: If the configuration has an invalid type.
            ValueError: If SVM parameters are invalid.
        """
        if not isinstance(config, AegisConfig):
            raise TypeError(
                "config must be an instance of AegisConfig."
            )

        if not np.isfinite(c) or c <= 0:
            raise ValueError("c must be a positive finite number.")

        if max_iter <= 0:
            raise ValueError("max_iter must be greater than zero.")

        self.device = torch.device(config.model.device)
        self.c = float(c)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)

    @staticmethod
    def _validate_activation_tensor(
        activations: torch.Tensor,
        name: str,
    ) -> None:
        """Validate an activation tensor.

        Args:
            activations: Tensor to validate.
            name: Name used in validation error messages.

        Raises:
            TypeError: If the input is not a PyTorch tensor.
            ValueError: If the tensor has invalid dimensions or values.
        """
        if not isinstance(activations, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")

        if activations.ndim < 2:
            raise ValueError(
                f"{name} must have at least two dimensions. "
                f"Received shape {tuple(activations.shape)}."
            )

        if any(dimension == 0 for dimension in activations.shape):
            raise ValueError(
                f"{name} cannot contain empty dimensions."
            )

        if not torch.is_floating_point(activations):
            raise ValueError(
                f"{name} must contain floating-point values."
            )

        if not torch.isfinite(activations).all().item():
            raise ValueError(
                f"{name} contains NaN or infinite values."
            )

    @staticmethod
    def _flatten_activations(
        activations: torch.Tensor,
    ) -> torch.Tensor:
        """Flatten activation tensors while preserving hidden dimensions.

        Converts tensors such as [batch, sequence, hidden_dim] into
        [batch * sequence, hidden_dim].

        Args:
            activations: Multi-dimensional activation tensor.

        Returns:
            Two-dimensional activation tensor.
        """
        return activations.reshape(-1, activations.shape[-1])

    def compute_cav(
        self,
        positive_activations: torch.Tensor,
        negative_activations: torch.Tensor,
    ) -> torch.Tensor:
        """Learn a normalized Concept Activation Vector.

        A linear Support Vector Machine separates positive concept
        activations from negative control activations.

        The classifier coefficient vector defines the separating
        hyperplane normal. This vector is normalized to unit length
        and transferred to the configured execution device.

        The final activation dimension must match between both
        activation datasets. Their batch and sequence dimensions
        may differ.

        Args:
            positive_activations: Activations representing the target
                concept. Expected shape is [batch, ..., hidden_dim].
            negative_activations: Activations representing control
                states. Expected shape is [batch, ..., hidden_dim].

        Returns:
            A normalized one-dimensional CAV tensor with shape
            [hidden_dim] on the configured execution device.

        Raises:
            TypeError: If either input is not a PyTorch tensor.
            ValueError: If activation dimensions are incompatible,
                contain invalid values, or the learned direction
                cannot be normalized.
            RuntimeError: If the SVM optimization fails to converge.
        """
        self._validate_activation_tensor(
            positive_activations,
            "positive_activations",
        )

        self._validate_activation_tensor(
            negative_activations,
            "negative_activations",
        )

        if (
            positive_activations.shape[-1]
            != negative_activations.shape[-1]
        ):
            raise ValueError(
                "Positive and negative activations must have "
                "the same hidden dimension. "
                f"Received {positive_activations.shape[-1]} and "
                f"{negative_activations.shape[-1]}."
            )

        positive = self._flatten_activations(
            positive_activations.detach()
        )

        negative = self._flatten_activations(
            negative_activations.detach()
        )

        if positive.shape[0] < 2 or negative.shape[0] < 2:
            raise ValueError(
                "Each activation class must contain at least "
                "two samples."
            )

        positive_features = (
            positive.to(device="cpu", dtype=torch.float32)
            .contiguous()
            .numpy()
        )

        negative_features = (
            negative.to(device="cpu", dtype=torch.float32)
            .contiguous()
            .numpy()
        )

        features = np.concatenate(
            [positive_features, negative_features],
            axis=0,
        )

        labels = np.concatenate(
            [
                np.ones(positive_features.shape[0], dtype=np.int64),
                np.zeros(negative_features.shape[0], dtype=np.int64),
            ]
        )

        classifier = LinearSVC(
            C=self.c,
            max_iter=self.max_iter,
            random_state=self.random_state,
            dual=True,
        )

        try:
            classifier.fit(features, labels)
        except Exception as exc:
            raise RuntimeError(
                "Linear SVM training failed while computing the CAV."
            ) from exc

        if classifier.n_iter_ >= self.max_iter:
            raise RuntimeError(
                "Linear SVM reached its maximum iteration limit. "
                "Increase max_iter or review the activation data."
            )

        weight_vector = classifier.coef_[0]

        if not np.isfinite(weight_vector).all():
            raise ValueError(
                "The learned SVM weight vector contains invalid values."
            )

        cav = torch.as_tensor(
            weight_vector.copy(),
            dtype=torch.float32,
            device=self.device,
        )

        cav_norm = torch.linalg.vector_norm(cav)

        if (
            not torch.isfinite(cav_norm).item()
            or cav_norm.item() <= 1e-12
        ):
            raise ValueError(
                "The learned concept direction has zero or invalid norm."
            )

        normalized_cav: torch.Tensor = torch.div(cav, cav_norm)
        return normalized_cav

    def compute_concept_drift(
        self,
        current_activation: torch.Tensor,
        cav: torch.Tensor,
    ) -> float:
        """Measure directional alignment drift against a learned CAV.

        The current activation tensor is flattened into activation
        vectors. Cosine similarity is calculated between each vector
        and the normalized CAV.

        Drift is defined as:

            drift = 1 - mean(cosine_similarity)

        A value near zero indicates strong alignment with the positive
        concept direction. A value near one indicates weak alignment.
        A value approaching two indicates alignment in the opposite
        direction.

        Args:
            current_activation: Current inference activation tensor
                with shape [batch, ..., hidden_dim].
            cav: Learned concept vector with shape [hidden_dim].

        Returns:
            Mean directional alignment drift as a Python float.

        Raises:
            TypeError: If either argument is not a PyTorch tensor.
            ValueError: If dimensions are incompatible or the CAV
                cannot be normalized.
        """
        self._validate_activation_tensor(
            current_activation,
            "current_activation",
        )

        if not isinstance(cav, torch.Tensor):
            raise TypeError("cav must be a torch.Tensor.")

        if cav.ndim != 1:
            raise ValueError(
                "cav must be a one-dimensional tensor. "
                f"Received shape {tuple(cav.shape)}."
            )

        if not torch.is_floating_point(cav):
            raise ValueError("cav must contain floating-point values.")

        if not torch.isfinite(cav).all().item():
            raise ValueError("cav contains NaN or infinite values.")

        if current_activation.shape[-1] != cav.shape[0]:
            raise ValueError(
                "Activation hidden dimension must match CAV dimension. "
                f"Received {current_activation.shape[-1]} and "
                f"{cav.shape[0]}."
            )

        activation_vectors = self._flatten_activations(
            current_activation.detach()
        ).to(
            device=self.device,
            dtype=torch.float32,
        )

        concept_vector = cav.detach().to(
            device=self.device,
            dtype=torch.float32,
        )

        concept_norm = torch.linalg.vector_norm(concept_vector)

        if concept_norm.item() <= 1e-12:
            raise ValueError(
                "Cannot calculate concept drift using a zero CAV."
            )

        normalized_cav = F.normalize(
            concept_vector,
            p=2,
            dim=0,
        )

        normalized_activations = F.normalize(
            activation_vectors,
            p=2,
            dim=-1,
        )

        similarities = torch.matmul(
            normalized_activations,
            normalized_cav,
        )

        mean_similarity = similarities.mean()
        drift = 1.0 - mean_similarity

        return float(drift.item())

    def save_cav(
        self,
        cav: torch.Tensor,
        path: PathLike,
    ) -> None:
        """Serialize a CAV to the filesystem.

        The saved tensor is detached from its computation graph and
        stored on the CPU for portable serialization.

        Parent directories are created when necessary.

        Args:
            cav: One-dimensional concept activation vector.
            path: Destination filesystem path.

        Raises:
            TypeError: If cav is not a PyTorch tensor.
            ValueError: If the CAV is invalid.
            OSError: If the destination cannot be written.
        """
        if not isinstance(cav, torch.Tensor):
            raise TypeError("cav must be a torch.Tensor.")

        if cav.ndim != 1 or cav.numel() == 0:
            raise ValueError(
                "cav must be a non-empty one-dimensional tensor."
            )

        if not torch.is_floating_point(cav):
            raise ValueError("cav must contain floating-point values.")

        if not torch.isfinite(cav).all().item():
            raise ValueError("cav contains NaN or infinite values.")

        norm = torch.linalg.vector_norm(cav)

        if norm.item() <= 1e-12:
            raise ValueError("Cannot save a zero-norm CAV.")

        destination = Path(path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        normalized_cav = F.normalize(
            cav.detach().to(device="cpu", dtype=torch.float32),
            p=2,
            dim=0,
        )

        torch.save(normalized_cav, destination)

    def load_cav(
        self,
        path: PathLike,
    ) -> torch.Tensor:
        """Load a serialized CAV and map it to the execution device.

        Uses weights_only=True to restrict deserialization to
        supported tensor and primitive data types.

        Args:
            path: Filesystem path containing a serialized CAV.

        Returns:
            Loaded, normalized CAV on the configured execution device.

        Raises:
            FileNotFoundError: If the requested file does not exist.
            TypeError: If the loaded object is not a PyTorch tensor.
            ValueError: If the loaded tensor is not a valid CAV.
            RuntimeError: If deserialization fails.
        """
        source = Path(path)

        if not source.exists():
            raise FileNotFoundError(
                f"CAV file does not exist: {source}"
            )

        if not source.is_file():
            raise ValueError(
                f"CAV path does not reference a file: {source}"
            )

        try:
            loaded_cav = torch.load(
                source,
                map_location=self.device,
                weights_only=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load CAV from {source}."
            ) from exc

        if not isinstance(loaded_cav, torch.Tensor):
            raise TypeError(
                "Serialized CAV must contain a PyTorch tensor."
            )

        if loaded_cav.ndim != 1 or loaded_cav.numel() == 0:
            raise ValueError(
                "Loaded CAV must be a non-empty one-dimensional tensor."
            )

        if not torch.is_floating_point(loaded_cav):
            raise ValueError(
                "Loaded CAV must contain floating-point values."
            )

        if not torch.isfinite(loaded_cav).all().item():
            raise ValueError(
                "Loaded CAV contains NaN or infinite values."
            )

        loaded_cav = loaded_cav.to(
            device=self.device,
            dtype=torch.float32,
        )

        norm = torch.linalg.vector_norm(loaded_cav)

        if norm.item() <= 1e-12:
            raise ValueError(
                "Loaded CAV has zero norm and cannot be normalized."
            )

        normalized_cav: torch.Tensor = torch.div(loaded_cav, norm)
        return normalized_cav
