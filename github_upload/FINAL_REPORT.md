# AEGIS-VLM: Final Engineering Report

## 1. Project Overview

AEGIS-VLM is an experimental vision-language model interpretability
and runtime concept-steering research framework built with PyTorch.

The current implementation uses Salesforce/blip-vqa-base.

## 2. Implemented Components

- Configuration infrastructure using Pydantic and YAML.
- Thread-isolated activation hook management.
- Concept Activation Vector (CAV) computation and serialization.
- BLIP vision-language inference pipeline.
- Runtime activation steering.
- Concept-drift measurements.
- Dataset splitting and image augmentation.
- Steering-policy evaluation and intervention metrics.
- Lifecycle management and hook cleanup.
- CUDA-aware execution and out-of-memory handling.

## 3. Engineering Verification

Latest recorded verification results:

- Ruff: all checks passed.
- Mypy strict: no issues in 8 source files.
- Unit tests: 46 passed.

Test breakdown:
- Configuration: 9 tests.
- Activation hooks: 15 tests.
- CAV engine: 13 tests.
- Pipeline: 9 tests.

## 4. Hardware and Runtime

Development environment:
- Python 3.12.10
- PyTorch 2.14.1+cu126
- Transformers 5.27.1
- CUDA 12.6
- NVIDIA GeForce RTX 4050 Laptop GPU
- 6 GB VRAM

The project was successfully initialized and executed on CUDA.

## 5. Preliminary Experimental Observation

A preliminary inference experiment demonstrated that runtime steering
was mechanically executed.

Three steering interventions were recorded in the observed run.
The generated text remained unchanged.

This experiment does not establish semantic improvement, reliable
concept removal, or generalization.

The latency measurements came from a single baseline/steered pair
and should not be interpreted as a performance benchmark.

## 6. Dataset Limitations

The current pilot dataset contains:
- 2 positive images.
- 2 negative images.

This is insufficient for robust training, validation, or claims
of generalization.

Image augmentation increases the number of training views but does
not create independent source samples.

## 7. Research Limitations

- Concept drift is a directional cosine-alignment measurement,
  not a direct measure of semantic correctness.
- Output changes do not independently demonstrate improved answers.
- Held-out evaluation on a sufficiently large dataset remains necessary.
- Model inference is serialized through an inference lock.
- Thread-local isolation applies to operating-system threads,
  not concurrent asynchronous tasks on the same thread.
- Broader validation across models, datasets, and concepts remains future work.

## 8. Research Integrity

AEGIS-VLM is an experimental research prototype.

The current results demonstrate implementation and preliminary
runtime behavior. They do not establish production readiness,
semantic reliability, or state-of-the-art performance.

Further controlled experiments and independent validation are required.

## 9. Verification Status

The recorded engineering checks passed:
- Unit tests.
- Ruff.
- Strict Mypy.

These are engineering verification results, not proof of
scientific validity.
