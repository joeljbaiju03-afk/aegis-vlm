"""Automated tests for the AEGIS-VLM configuration module."""

import tempfile
import unittest
from pathlib import Path

import yaml
from pydantic import ValidationError

from aegis_vlm.utils.config import (
    AegisConfig,
    ModelConfig,
    SteeringConfig,
)

VALID_YAML = """
model:
  model_id: "Salesforce/blip-vqa-base"
  device: "cuda"
  quantization: null

steering:
  steering_coefficient: 0.15
  target_layers: [8, 10, 11]
  activation_dim: 768
  drift_threshold: 0.25
"""


class TestAegisConfig(unittest.TestCase):
    """Test configuration loading, validation, and error handling."""

    def load_yaml(self, content: str) -> AegisConfig:
        """Write temporary YAML and load it through AegisConfig."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(content, encoding="utf-8")
            return AegisConfig.from_yaml(str(path))

    def test_valid_configuration(self):
        """Verify that valid YAML initializes all configuration models."""
        config = self.load_yaml(VALID_YAML)

        self.assertIsInstance(config, AegisConfig)
        self.assertIsInstance(config.steering, SteeringConfig)
        self.assertIsInstance(config.model, ModelConfig)
        self.assertEqual(config.model.model_id, "Salesforce/blip-vqa-base")
        self.assertEqual(config.steering.target_layers, [8, 10, 11])

    def test_model_defaults(self):
        """Verify default device and quantization values."""
        config = self.load_yaml("""
model:
  model_id: "test-model"

steering:
  steering_coefficient: 0.15
  target_layers: [8]
  activation_dim: 768
  drift_threshold: 0.25
""")

        self.assertEqual(config.model.device, "cuda")
        self.assertIsNone(config.model.quantization)

    def test_missing_file(self):
        """Verify that nonexistent configuration files are rejected."""
        with self.assertRaises(FileNotFoundError):
            AegisConfig.from_yaml("nonexistent_config.yaml")

    def test_malformed_yaml(self):
        """Verify that malformed YAML produces a parsing error."""
        with self.assertRaises(yaml.YAMLError):
            self.load_yaml("""
model:
  model_id: [invalid
""")

    def test_empty_yaml(self):
        """Verify that empty YAML documents are rejected."""
        with self.assertRaises(ValueError):
            self.load_yaml("")

    def test_missing_required_field(self):
        """Verify that missing required configuration fields are rejected."""
        with self.assertRaises(ValidationError):
            self.load_yaml("""
model:
  model_id: "test-model"

steering:
  steering_coefficient: 0.15
  target_layers: [8]
  drift_threshold: 0.25
""")

    def test_strict_type_validation(self):
        """Verify that incorrect field types are rejected."""
        invalid_yaml = VALID_YAML.replace(
            "steering_coefficient: 0.15",
            'steering_coefficient: "0.15"',
        )

        with self.assertRaises(ValidationError):
            self.load_yaml(invalid_yaml)

    def test_extra_field_rejection(self):
        """Verify that unexpected configuration fields are rejected."""
        invalid_yaml = VALID_YAML.replace(
            'model_id: "Salesforce/blip-vqa-base"',
            'model_id: "Salesforce/blip-vqa-base"\n  unexpected: true',
        )

        with self.assertRaises(ValidationError):
            self.load_yaml(invalid_yaml)

    def test_serialization(self):
        """Verify that validated configurations serialize to JSON."""
        config = self.load_yaml(VALID_YAML)
        serialized = config.model_dump_json()

        self.assertIsInstance(serialized, str)
        self.assertIn("steering", serialized)
        self.assertIn("model", serialized)


if __name__ == "__main__":
    unittest.main(verbosity=2)
