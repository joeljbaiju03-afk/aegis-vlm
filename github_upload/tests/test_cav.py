
"""Unit tests for the AEGIS-VLM Concept Activation Vector engine."""

import tempfile
import unittest
from pathlib import Path

import torch

from aegis_vlm.interpretability.cav import CAVEngine
from aegis_vlm.utils.config import (
    AegisConfig,
    ModelConfig,
    SteeringConfig,
)


def create_config() -> AegisConfig:
    """Create a CPU configuration for CAV testing."""
    return AegisConfig(
        model=ModelConfig(
            model_id="synthetic-test-model",
            device="cpu",
        ),
        steering=SteeringConfig(
            steering_coefficient=0.15,
            target_layers=[0],
            activation_dim=8,
            drift_threshold=0.25,
        ),
    )


class TestCAVEngine(unittest.TestCase):
    """Test CAV extraction, drift measurement, and serialization."""

    def setUp(self) -> None:
        self.engine = CAVEngine(create_config())

        torch.manual_seed(42)

        self.positive = (
            torch.randn(32, 4, 8) + 2.0
        )

        self.negative = (
            torch.randn(32, 4, 8) - 2.0
        )

    def test_compute_cav(self) -> None:
        """Verify that a valid CAV is generated."""
        cav = self.engine.compute_cav(
            self.positive,
            self.negative,
        )

        self.assertIsInstance(cav, torch.Tensor)
        self.assertEqual(cav.shape, (8,))
        self.assertTrue(torch.isfinite(cav).all())

    def test_cav_is_normalized(self) -> None:
        """Verify that the generated CAV has unit norm."""
        cav = self.engine.compute_cav(
            self.positive,
            self.negative,
        )

        self.assertAlmostEqual(
            torch.linalg.vector_norm(cav).item(),
            1.0,
            places=5,
        )

    def test_multidimensional_activation_support(self) -> None:
        """Verify batch and sequence dimensions are handled."""
        positive = torch.randn(16, 5, 8) + 1.5
        negative = torch.randn(12, 7, 8) - 1.5

        cav = self.engine.compute_cav(
            positive,
            negative,
        )

        self.assertEqual(cav.shape, (8,))

    def test_compute_concept_drift(self) -> None:
        """Verify concept drift returns a finite float."""
        cav = self.engine.compute_cav(
            self.positive,
            self.negative,
        )

        drift = self.engine.compute_concept_drift(
            self.positive,
            cav,
        )

        self.assertIsInstance(drift, float)
        self.assertTrue(torch.isfinite(torch.tensor(drift)).item())
        self.assertGreaterEqual(drift, 0.0)
        self.assertLessEqual(drift, 2.0)

    def test_positive_alignment_has_lower_drift(self) -> None:
        """Verify positive concept examples align with the CAV."""
        cav = self.engine.compute_cav(
            self.positive,
            self.negative,
        )

        positive_drift = self.engine.compute_concept_drift(
            self.positive,
            cav,
        )

        negative_drift = self.engine.compute_concept_drift(
            self.negative,
            cav,
        )

        self.assertLess(
            positive_drift,
            negative_drift,
        )

    def test_dimension_mismatch_rejected(self) -> None:
        """Verify incompatible hidden dimensions are rejected."""
        invalid_negative = torch.randn(16, 4, 12)

        with self.assertRaises(ValueError):
            self.engine.compute_cav(
                self.positive,
                invalid_negative,
            )

    def test_invalid_activation_type_rejected(self) -> None:
        """Verify non-tensor activation inputs are rejected."""
        with self.assertRaises(TypeError):
            self.engine.compute_cav(
                [1, 2, 3],
                self.negative,
            )

    def test_invalid_cav_dimension_rejected(self) -> None:
        """Verify multidimensional CAV inputs are rejected."""
        invalid_cav = torch.randn(2, 8)

        with self.assertRaises(ValueError):
            self.engine.compute_concept_drift(
                self.positive,
                invalid_cav,
            )

    def test_zero_cav_rejected(self) -> None:
        """Verify zero vectors cannot be used for drift."""
        zero_cav = torch.zeros(8)

        with self.assertRaises(ValueError):
            self.engine.compute_concept_drift(
                self.positive,
                zero_cav,
            )

    def test_save_and_load_cav(self) -> None:
        """Verify CAV serialization preserves vector values."""
        cav = self.engine.compute_cav(
            self.positive,
            self.negative,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test_cav.pt"

            self.engine.save_cav(cav, path)
            loaded_cav = self.engine.load_cav(path)

            self.assertTrue(torch.allclose(cav, loaded_cav))
            self.assertEqual(loaded_cav.device.type, "cpu")

    def test_missing_cav_file_rejected(self) -> None:
        """Verify missing CAV files raise FileNotFoundError."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing_cav.pt"

            with self.assertRaises(FileNotFoundError):
                self.engine.load_cav(path)

    def test_empty_activation_rejected(self) -> None:
        """Verify empty activation tensors are rejected."""
        empty = torch.empty(0, 4, 8)

        with self.assertRaises(ValueError):
            self.engine.compute_cav(
                empty,
                self.negative,
            )

    def test_non_finite_activation_rejected(self) -> None:
        """Verify NaN and infinite activations are rejected."""
        invalid = self.positive.clone()
        invalid[0, 0, 0] = float("nan")

        with self.assertRaises(ValueError):
            self.engine.compute_cav(
                invalid,
                self.negative,
            )


if __name__ == "__main__":
    unittest.main()
