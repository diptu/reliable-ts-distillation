# DEC-002: Select PatchTST as Teacher Model

- **Date:** 2026-12-05
- **Status:** Approved

## Context

The research requires a strong forecasting model to act as the teacher in knowledge distillation. The teacher should provide useful forecasting knowledge that can be transferred to a smaller, computationally efficient student.

## Decision

Use **PatchTST** as the initial teacher architecture.

- **Teacher:** PatchTST-Large
- **Student:** Smaller PatchTST variant
- **Dataset:** ETTh1
- **Prediction horizons:** 96, 192, 336, and 720
- **Baseline:** Train the student independently without distillation.

## Rationale

- Achieves strong performance on long-term time-series forecasting benchmarks.
- Uses patch-based input representation to capture temporal patterns.
- Supports multivariate forecasting.
- Provides a consistent architecture for investigating knowledge transfer between models of different capacities.
- Enables comparison between a trained teacher, a student trained from scratch, and a distilled student.

## Consequences

- Establishes a consistent teacher-student architecture for initial experiments.
- Allows investigation of response-based and uncertainty-aware knowledge distillation.
- Requires careful selection of teacher and student capacities.
- Teacher performance must be validated before using its predictions for distillation.
- Results may be architecture-specific and should eventually be tested with alternative architectures.

## References

- [PatchTST: A Time Series Is Worth 64 Words](https://arxiv.org/abs/2211.14730)
- [Official PatchTST Implementation](https://github.com/yuqinie98/PatchTST)
