
# Reliable Time-Series Distillation

Research on understanding and improving the reliability of knowledge distillation for time-series forecasting.

## Research Objective

Investigate whether teacher reliability predicts student transfer benefits, and develop reliable distillation methods that improve student forecasting accuracy, uncertainty estimation, and robustness under distribution shifts.

## Research Questions

- Does teacher reliability predict student transfer performance?
- How can uncertainty-aware knowledge distillation improve forecasting?
- How robust is distillation under noise, missing observations, and distribution shifts?
- Does the proposed methodology generalize beyond a single architecture?

## Experimental Setup

| Component | Initial Setup |
|---|---|
| Datasets | ETTh1, ETTh2, ETTm1, ETTm2 |
| Teacher | PatchTST-Large |
| Student | PatchTST (smaller configuration) |
| Distillation | Response, Quantile, Uncertainty-aware KD |
| Evaluation | MSE, MAE, CRPS, Pinball Loss |
| Reliability | Calibration, PICP, MPIW |
| Robustness | Noise, Missing Data, Distribution Shift |

## Research Roadmap

1. Establish teacher and student forecasting baselines.
2. Investigate teacher reliability indicators.
3. Develop reliability-aware distillation methods.
4. Evaluate uncertainty calibration and robustness.
5. Test methodological generality across architectures.
6. Analyze when and why reliable teachers benefit students.

## Repository Structure

```text
reliable-ts-distillation/
├── configs/          # Experiment configurations
├── data/             # Dataset preparation
├── models/           # Teacher and student models
├── distillation/     # Knowledge distillation methods
├── reliability/      # Teacher reliability analysis
├── evaluation/       # Metrics and evaluation
├── experiments/      # Experiment scripts
├── notebooks/        # Research notebooks
├── results/          # Experiment outputs
├── tests/            # Unit and integration tests
└── README.md
```

## Technology Stack

- Python, PyTorch
- NumPy, Pandas, Scikit-learn
- Hugging Face (where applicable)
- MLflow
- Google Colab

## Research Philosophy

Prioritize reproducibility, rigorous experimentation, methodological generality, and theoretically grounded conclusions.

**Status:** Active Research Project
