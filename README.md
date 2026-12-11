# AEGIS-VLM
### An Experimental Framework for Interpretable and Runtime-Steerable Vision-Language Models

AEGIS-VLM is an experimental research framework designed to investigate interpretability, concept representation, activation monitoring, and runtime intervention in Vision-Language Models (VLMs).

The project explores how internal neural representations can be examined and modified using Concept Activation Vectors (CAVs), PyTorch activation hooks, and runtime steering mechanisms.

The current implementation uses **Salesforce BLIP VQA Base** as its underlying vision-language model.

> **Research status:** Engineering prototype. Runtime steering and activation interventions have been implemented and tested. Their ability to improve semantic accuracy, reliability, or safety has not yet been established.

---

## 1. Project Objectives

AEGIS-VLM investigates five central capabilities:

- **Interpretability:** Examine internal model activations and concept representations.
- **Concept representation:** Learn Concept Activation Vectors from positive and negative activation samples.
- **Runtime intervention:** Modify selected activations during model inference.
- **Drift measurement:** Measure directional alignment between activations and a learned concept vector.
- **Evaluation:** Profile inference latency, steering interventions, and generated-output transitions across different configurations.

The broader research objective is to develop methods for making vision-language model behavior more observable and experimentally controllable.

---

## 2. Architecture

```text
AEGIS-VLM/
│
├── aegis_vlm/
│   ├── __init__.py
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   └── config.py
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── hooks.py
│   │   └── pipeline.py
│   │
│   └── interpretability/
│       └── cav.py
│
├── configs/
│   ├── default.yaml
│   └── user_presence_cav.pt
│
├── dataset/
│   ├── positive/
│   └── negative/
│
├── tests/
│   ├── test_config.py
│   ├── test_hooks.py
│   ├── test_cav.py
│   └── test_pipeline.py
│
└── README.md
```

### Core Components

| Component | Responsibility |
|---|---|
| `config.py` | Configuration management and runtime compatibility validation |
| `hooks.py` | Activation capture, thread-local storage, runtime steering and hook lifecycle management |
| `cav.py` | CAV training, normalization, serialization and directional drift measurement |
| `pipeline.py` | BLIP inference, dataset augmentation, activation collection, steering and evaluation |

---

## 3. Implemented Features

### A. Concept Activation Vectors

The CAV engine trains a linear classifier using positive and negative activation samples.

Implementation includes:

- Linear Support Vector Classification.
- Activation tensor validation.
- Finite-value checks.
- Activation dimensionality validation.
- CAV normalization.
- Saving and loading trained vectors.
- Directional cosine-based drift measurement.

The resulting vector represents a learned direction associated with the supplied training examples.

### B. Activation Hook Infrastructure

The activation hook manager provides:

- Dynamic transformer-layer hook registration.
- Activation capture using PyTorch forward hooks.
- Detached activation storage.
- Runtime steering callbacks.
- Steering enable/disable controls.
- Thread-local activation caches.
- Explicit hook removal.
- Active-hook telemetry.

The `count_active_handles()` method inspects the underlying model modules to determine how many manager-owned hooks remain registered.

### C. Automated Visual Augmentation

The dataset collection pipeline supports PIL-based visual augmentation, including:

- Random horizontal flipping.
- Brightness variation.
- Contrast variation.
- Colour variation.
- Gaussian blur.

Original images and augmented views are processed to collect activation samples.

Augmentation increases visual variation in the training samples but does not create independent source observations.

### D. Runtime Concept Steering

The inference pipeline supports activation modification using a supplied CAV.

The steering mechanism:

1. Captures model activations.
2. Measures their directional alignment with the CAV.
3. Checks the configured drift threshold.
4. Applies an activation intervention when the threshold condition is met.
5. Measures post-intervention drift.
6. Records intervention statistics.

The intervention coefficient controls the magnitude of the applied concept direction.

### E. Steering Policy Evaluation

The `evaluate_steering_policy()` method evaluates multiple steering configurations.

Current coefficient sweep:

`0.1, 0.25, 0.5, 1.0, 2.0, 3.5, 5.0`

The evaluation records:

- Mean inference latency.
- Latency standard deviation.
- Mean pre-intervention drift.
- Mean post-intervention drift.
- Mean relative intervention magnitude.
- Total steering applications.
- Unique generated outputs.
- Exact output transition counts.

The evaluation identifies changes in generated outputs. It does not independently establish whether those changes improve semantic correctness.

### F. Hardware Routing and Memory Management

The pipeline dynamically selects its execution device:

- CUDA when available.
- CPU otherwise.

It includes:

- Runtime CUDA availability checks.
- Model device placement.
- Input tensor device placement.
- CUDA synchronization for inference profiling.
- Out-of-memory exception handling.
- CUDA cache cleanup.

### G. Thread and Lifecycle Management

The implementation includes:

- Thread-local request state.
- Thread-local activation storage.
- Lifecycle operation tracking.
- Safe shutdown coordination.
- Shared model inference synchronization.
- Explicit hook cleanup.

Model execution is serialized through an inference lock because the hook manager uses a shared model-level steering switch. Thread-local state therefore does not imply parallel GPU inference.

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Runtime environment |
| PyTorch | Deep learning and activation manipulation |
| Transformers | BLIP model integration |
| NumPy | Numerical operations |
| Pillow (PIL) | Image processing and augmentation |
| scikit-learn | Linear SVM classifier |
| Pydantic | Configuration validation |
| PyYAML | YAML configuration |
| Ruff | Linting |
| Mypy | Static type checking |
| unittest | Automated testing |

### Tested Hardware

The development environment has been verified with:

- NVIDIA GeForce RTX 4050 Laptop GPU
- 6 GB VRAM
- CUDA 12.6
- PyTorch CUDA-enabled build

Python 3.12 is the validated project environment.

---

## 5. Configuration

The default configuration is located at:

`configs/default.yaml`

Current configuration:

```yaml
model:
  model_id: "Salesforce/blip-vqa-base"
  device: "cpu"
  quantization: null

steering:
  steering_coefficient: 0.15
  target_layers:
    - 8
    - 10
    - 11
  activation_dim: 768
  drift_threshold: 0.25
```

The pipeline dynamically selects the available hardware at runtime.

Configuration validation checks model compatibility, activation dimensions, target layers and runtime device requirements.

---

## 6. Development Environment

The project has been developed and tested on Windows using Python 3.12.

Activate the project environment:

```powershell
.\.venv312\Scripts\Activate.ps1
```

Verify the Python version:

```powershell
python --version
```

Expected version:

```text
Python 3.12.x
```

Install the project's dependencies using the dependency versions established for your environment.

---

## 7. Testing and Code Quality

AEGIS-VLM uses automated unit tests to verify configuration, activation hooks, CAV operations and dataset splitting.

Run the complete test suite:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Run Ruff:

```powershell
python -m ruff check .
```

Run strict Mypy:

```powershell
python -m mypy --strict aegis_vlm
```

### Latest Verification Results

| Verification | Result |
|---|---:|
| Configuration tests | 9 passed |
| Hook tests | 15 passed |
| CAV tests | 13 passed |
| Pipeline tests | 9 passed |
| **Total unit tests** | **46 passed** |
| Ruff | All checks passed |
| Strict Mypy | 8 source files, no issues |

These results describe the current tested implementation and should be reproduced when validating future changes.

---

## 8. Experimental Results

An initial GPU execution test successfully demonstrated:

- BLIP model initialization.
- CUDA inference.
- Activation hook registration.
- Baseline inference.
- Steered inference.
- Runtime activation interventions.
- Hook cleanup after pipeline shutdown.

During one pilot execution:

- Three steering interventions were recorded.
- The measured relative intervention magnitude was approximately 0.136%.
- The generated output remained unchanged.

This demonstrates that the intervention pathway executed. It does not demonstrate semantic improvement.

Latency comparisons from a single baseline/steered pair are not statistically meaningful.

---

## 9. Current Research Limitations

Several limitations remain important.

**Dataset size**

The current pilot dataset contains only four source images, with two positive and two negative examples. This is insufficient for meaningful generalization claims.

**Augmentation**

Augmented views are correlated with their original images. They must not be treated as independent observations during train/validation splitting.

**Concept drift**

The current drift metric measures directional cosine alignment with a CAV. It does not directly measure semantic correctness.

**Steering effectiveness**

A change in generated text does not necessarily indicate an improvement in model behavior.

**Concurrency**

Thread-local storage isolates request state across OS threads, but shared model inference is serialized.

**Generalization**

A held-out experiment using a freshly trained CAV is still required before making claims about concept generalization.

---

## 10. Next Research Milestones

The next experimental phase focuses on:

1. Creating a larger, more diverse source dataset.
2. Performing source-image-level stratified train/validation splitting.
3. Training CAVs exclusively on training data.
4. Evaluating concept separation on held-out images.
5. Measuring steering effectiveness against an appropriate baseline.
6. Investigating sensitivity to layer selection and steering coefficients.
7. Reporting repeated-trial statistics and uncertainty.
8. Evaluating whether interventions improve semantic reliability rather than merely changing outputs.

---

## 11. Research Integrity

AEGIS-VLM is intended as an experimental framework.

Its results should be interpreted according to the evidence actually collected.

Successful activation manipulation does not automatically imply interpretability, semantic correctness, or improved safety.

The project distinguishes between:

- Engineering functionality.
- Measured activation behavior.
- Empirical model performance.
- Scientifically supported conclusions.

These are separate evaluation levels.

---

## 12. License
MIT License

**AEGIS-VLM**

*Investigating the internal representations and controllability of vision-language models.*
