# DEC-001: Use ETTh1 Dataset

- **Date:** 2026-12-03
- **Status:** Approved

## Context

The research requires a publicly available benchmark dataset for evaluating knowledge distillation in multivariate time-series forecasting.

## Decision

Use **ETTh1** from the ETT-small dataset as the initial research dataset.

- **Frequency:** Hourly
- **Variables:** 7
- **Target:** `OT` (Oil Temperature)
- **Prediction horizons:** 96, 192, 336, and 720 time steps
- **Data splitting:** Chronological train, validation, and test splits following the established ETT benchmark protocol.

## Rationale

- Widely used in long-term time-series forecasting research.
- Enables comparison with established models such as PatchTST and DLinear.
- Provides multiple variables for multivariate forecasting.
- Supports evaluation across short- to long-term prediction horizons.
- Manageable for initial experiments with limited computational resources.

## Consequences

- Establishes a reproducible starting point for the research.
- Allows teacher and student models to be evaluated under identical data conditions.
- Results may not generalize to other datasets or domains.
- Additional ETT datasets should be evaluated after establishing the initial baseline.

## References

- [ETT Dataset Repository](https://github.com/zhouhaoyi/ETDataset)
- [PatchTST Paper](https://arxiv.org/abs/2211.14730)
