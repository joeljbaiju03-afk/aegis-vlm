
"""Unit tests for ActivationHookManager."""

from __future__ import annotations

import threading
import unittest

import torch
from torch import nn

from aegis_vlm.core.hooks import ActivationHookManager
from aegis_vlm.utils.config import AegisConfig


class DummyTransformer(nn.Module):
    """Small transformer-like model for hook testing."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Linear(8, 8),
                nn.Linear(8, 8),
                nn.Linear(8, 8),
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = inputs

        for layer in self.layers:
            output = layer(output)

        return output


class TestActivationHookManager(unittest.TestCase):
    """Test hook registration, activation capture, and cleanup."""

    def setUp(self) -> None:
        self.model = DummyTransformer()

        self.config = AegisConfig.model_validate(
            {
                "model": {
                    "model_id": "Salesforce/blip-vqa-base",
                    "device": "cpu",
                    "quantization": None,
                },
                "steering": {
                    "steering_coefficient": 0.15,
                    "target_layers": [0, 1],
                    "activation_dim": 8,
                    "drift_threshold": 0.25,
                },
            }
        )

    def tearDown(self) -> None:
        for module in self.model.modules():
            module._forward_hooks.clear()

    def test_hook_registration(self) -> None:
        """Verify hooks register on configured layers."""
        manager = ActivationHookManager(
            self.model,
            self.config,
        )

        self.assertEqual(len(manager._handles), 2)
        self.assertEqual(manager.count_active_handles(), 2)

        manager.remove_hooks()

    def test_activation_capture(self) -> None:
        """Verify configured layer outputs are captured."""
        manager = ActivationHookManager(
            self.model,
            self.config,
        )

        inputs = torch.randn(2, 4, 8)

        with torch.no_grad():
            self.model(inputs)

        storage = manager.storage

        self.assertIn(0, storage)
        self.assertIn(1, storage)
        self.assertEqual(tuple(storage[0].shape), (2, 4, 8))
        self.assertEqual(tuple(storage[1].shape), (2, 4, 8))

        manager.remove_hooks()

    def test_remove_hooks(self) -> None:
        """Verify cleanup removes hooks and captured activations."""
        manager = ActivationHookManager(
            self.model,
            self.config,
        )

        with torch.no_grad():
            self.model(torch.randn(2, 4, 8))

        self.assertTrue(manager.storage)
        self.assertEqual(manager.count_active_handles(), 2)

        manager.remove_hooks()

        self.assertEqual(manager._handles, [])
        self.assertEqual(manager.storage, {})
        self.assertEqual(manager.count_active_handles(), 0)

    def test_remove_hooks_is_idempotent(self) -> None:
        """Verify repeated cleanup calls are safe."""
        manager = ActivationHookManager(
            self.model,
            self.config,
        )

        manager.remove_hooks()
        manager.remove_hooks()

        self.assertEqual(manager._handles, [])
        self.assertEqual(manager.count_active_handles(), 0)

    def test_context_manager_cleanup(self) -> None:
        """Verify context exit automatically removes hooks."""
        with ActivationHookManager(
            self.model,
            self.config,
        ) as manager:
            self.assertEqual(manager.count_active_handles(), 2)

        self.assertEqual(manager._handles, [])
        self.assertEqual(manager.count_active_handles(), 0)

    def test_duplicate_target_layers(self) -> None:
        """Verify duplicate target indices are rejected."""
        invalid_config = AegisConfig.model_validate(
            {
                "model": {
                    "model_id": "Salesforce/blip-vqa-base",
                    "device": "cpu",
                    "quantization": None,
                },
                "steering": {
                    "steering_coefficient": 0.15,
                    "target_layers": [0, 0],
                    "activation_dim": 8,
                    "drift_threshold": 0.25,
                },
            }
        )

        with self.assertRaises(ValueError):
            ActivationHookManager(
                self.model,
                invalid_config,
            )

    def test_invalid_target_layer(self) -> None:
        """Verify nonexistent layer indices are rejected."""
        invalid_config = AegisConfig.model_validate(
            {
                "model": {
                    "model_id": "Salesforce/blip-vqa-base",
                    "device": "cpu",
                    "quantization": None,
                },
                "steering": {
                    "steering_coefficient": 0.15,
                    "target_layers": [10],
                    "activation_dim": 8,
                    "drift_threshold": 0.25,
                },
            }
        )

        with self.assertRaises(ValueError):
            ActivationHookManager(
                self.model,
                invalid_config,
            )

    def test_missing_callback_rejected(self) -> None:
        """Verify steering requires a callback."""
        manager = ActivationHookManager(
            self.model,
            self.config,
        )

        manager.steering_enabled = True

        with self.assertRaises(RuntimeError), torch.no_grad():
            self.model(torch.randn(2, 4, 8))

        manager.remove_hooks()

    def test_steering_callback(self) -> None:
        """Verify callback transformations execute successfully."""

        def callback(
            layer_index: int,
            activation: torch.Tensor,
        ) -> torch.Tensor:
            del layer_index
            return activation + 0.1

        manager = ActivationHookManager(
            self.model,
            self.config,
            callback,
        )

        manager.steering_enabled = True

        with torch.no_grad():
            output = self.model(torch.randn(2, 4, 8))

        self.assertEqual(tuple(output.shape), (2, 4, 8))

        manager.remove_hooks()

    def test_invalid_callback_shape(self) -> None:
        """Verify callbacks cannot change activation dimensions."""

        def callback(
            layer_index: int,
            activation: torch.Tensor,
        ) -> torch.Tensor:
            del layer_index
            return activation[:, :, :-1]

        manager = ActivationHookManager(
            self.model,
            self.config,
            callback,
        )

        manager.steering_enabled = True

        with self.assertRaises(ValueError), torch.no_grad():
            self.model(torch.randn(2, 4, 8))

        manager.remove_hooks()

    def test_invalid_callback_dtype(self) -> None:
        """Verify callbacks cannot change activation dtype."""

        def callback(
            layer_index: int,
            activation: torch.Tensor,
        ) -> torch.Tensor:
            del layer_index
            return activation.double()

        manager = ActivationHookManager(
            self.model,
            self.config,
            callback,
        )

        manager.steering_enabled = True

        with self.assertRaises(ValueError), torch.no_grad():
            self.model(torch.randn(2, 4, 8))

        manager.remove_hooks()

    def test_steering_changes_downstream_output(self) -> None:
        """Verify steering numerically changes downstream computation."""
        baseline_model = DummyTransformer()
        steered_model = DummyTransformer()

        steered_model.load_state_dict(
            baseline_model.state_dict()
        )

        baseline_manager = ActivationHookManager(
            baseline_model,
            self.config,
        )

        def callback(
            layer_index: int,
            activation: torch.Tensor,
        ) -> torch.Tensor:
            del layer_index
            return activation + 1.0

        steered_manager = ActivationHookManager(
            steered_model,
            self.config,
            callback,
        )

        steered_manager.steering_enabled = True

        inputs = torch.randn(2, 4, 8)

        with torch.no_grad():
            baseline_output = baseline_model(inputs)
            steered_output = steered_model(inputs)

        self.assertFalse(
            torch.allclose(
                baseline_output,
                steered_output,
            )
        )

        baseline_manager.remove_hooks()
        steered_manager.remove_hooks()

    def test_storage_snapshot_is_independent(self) -> None:
        """Verify returned dictionaries cannot alter internal storage."""
        manager = ActivationHookManager(
            self.model,
            self.config,
        )

        with torch.no_grad():
            self.model(torch.randn(2, 4, 8))

        snapshot = manager.storage
        snapshot.clear()

        self.assertTrue(manager.storage)

        manager.remove_hooks()

    def test_thread_safe_storage_access(self) -> None:
        """Verify concurrent storage reads do not raise exceptions."""
        manager = ActivationHookManager(
            self.model,
            self.config,
        )

        errors: list[Exception] = []
        lock = threading.Lock()

        def read_storage() -> None:
            try:
                for _ in range(100):
                    _ = manager.storage
            except Exception as exc:  # noqa: BLE001 - capture worker-thread failures
                with lock:
                    errors.append(exc)

        threads = [
            threading.Thread(target=read_storage)
            for _ in range(8)
        ]

        for thread in threads:
            thread.start()

        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])

        manager.remove_hooks()

    def test_concurrent_forward_passes(self) -> None:
        """Verify concurrent forwards maintain isolated thread caches."""
        manager = ActivationHookManager(
            self.model,
            self.config,
        )

        errors: list[Exception] = []
        captured: list[dict[int, torch.Tensor]] = []
        lock = threading.Lock()

        def execute_forward() -> None:
            try:
                inputs = torch.randn(2, 4, 8)

                with torch.no_grad():
                    output = self.model(inputs)

                if output.shape != (2, 4, 8):
                    raise AssertionError(
                        f"Unexpected output shape: {output.shape}"
                    )

                thread_storage = manager.storage

                if not thread_storage:
                    raise AssertionError(
                        "Worker thread did not capture activations."
                    )

                with lock:
                    captured.append(thread_storage)

            except Exception as exc:  # noqa: BLE001 - capture worker-thread failures
                with lock:
                    errors.append(exc)

        threads = [
            threading.Thread(target=execute_forward)
            for _ in range(8)
        ]

        for thread in threads:
            thread.start()

        for thread in threads:
            thread.join()

        self.assertEqual(
            errors,
            [],
            f"Concurrent forward passes produced errors: {errors}",
        )

        self.assertEqual(len(captured), 8)

        for thread_storage in captured:
            self.assertTrue(thread_storage)
            self.assertIn(0, thread_storage)
            self.assertIn(1, thread_storage)

        self.assertFalse(manager.storage)

        manager.remove_hooks()

        self.assertEqual(manager.count_active_handles(), 0)


if __name__ == "__main__":
    unittest.main()
