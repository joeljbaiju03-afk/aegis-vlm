
"""Unit tests for source dataset splitting."""

import unittest

from aegis_vlm.core.pipeline import AegisVLMPipeline


class TestSourceDatasetSplit(unittest.TestCase):
    """Test stratified source dataset splitting."""

    def setUp(self) -> None:
        self.images = [
            "positive_1.jpg",
            "positive_2.jpg",
            "negative_1.jpg",
            "negative_2.jpg",
        ]
        self.labels = [1, 1, 0, 0]

    def test_stratified_split(self) -> None:
        train_images, train_labels, val_images, val_labels = (
            AegisVLMPipeline.split_source_dataset(
                self.images,
                self.labels,
                validation_fraction=0.5,
                random_state=42,
            )
        )

        self.assertEqual(set(train_labels), {0, 1})
        self.assertEqual(set(val_labels), {0, 1})
        self.assertEqual(len(train_images), 2)
        self.assertEqual(len(val_images), 2)

    def test_no_data_leakage(self) -> None:
        train_images, _, val_images, _ = (
            AegisVLMPipeline.split_source_dataset(
                self.images,
                self.labels,
                validation_fraction=0.5,
                random_state=42,
            )
        )

        self.assertTrue(set(train_images).isdisjoint(val_images))

    def test_deterministic_split(self) -> None:
        first = AegisVLMPipeline.split_source_dataset(
            self.images, self.labels, 0.5, 42
        )
        second = AegisVLMPipeline.split_source_dataset(
            self.images, self.labels, 0.5, 42
        )

        self.assertEqual(first, second)

    def test_invalid_validation_fraction(self) -> None:
        for fraction in (0, 1, -0.1, 1.1):
            with (
                self.subTest(fraction=fraction),
                self.assertRaises(ValueError),
            ):
                AegisVLMPipeline.split_source_dataset(
                    self.images,
                    self.labels,
                    validation_fraction=fraction,
                )

    def test_mismatched_lengths(self) -> None:
        with self.assertRaises(ValueError):
            AegisVLMPipeline.split_source_dataset(
                self.images,
                self.labels[:-1],
            )

    def test_invalid_labels(self) -> None:
        invalid_labels = [1, 1, 0, 2]

        with self.assertRaises(ValueError):
            AegisVLMPipeline.split_source_dataset(
                self.images,
                invalid_labels,
            )

    def test_boolean_labels_rejected(self) -> None:
        invalid_labels = [True, 1, 0, 0]

        with self.assertRaises(ValueError):
            AegisVLMPipeline.split_source_dataset(
                self.images,
                invalid_labels,
            )

    def test_insufficient_class_samples(self) -> None:
        with self.assertRaises(ValueError):
            AegisVLMPipeline.split_source_dataset(
                ["positive.jpg", "negative.jpg"],
                [1, 0],
            )

    def test_invalid_random_state(self) -> None:
        with self.assertRaises(TypeError):
            AegisVLMPipeline.split_source_dataset(
                self.images,
                self.labels,
                random_state="42",
            )


if __name__ == "__main__":
    unittest.main()
