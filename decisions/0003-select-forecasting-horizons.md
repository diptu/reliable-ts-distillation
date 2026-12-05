# DEC-003: Select Forecasting Horizons

- **Date:** 2026-12-05
- **Status:** Approved

## Context

The research needs to evaluate knowledge transfer across different forecasting durations while maintaining comparability with established long-term time-series forecasting benchmarks.

## Decision

Use four prediction horizons on the ETTh1 dataset:

| Horizon | Forecast Duration |
|---:|---:|
| 96 | 4 days |
| 192 | 8 days |
| 336 | 14 days |
| 720 | 30 days |

ETTh1 contains hourly observations; therefore, each horizon represents the corresponding number of hours into the future.

## Rationale

- These horizons follow the commonly used ETT benchmark evaluation protocol.
- Enable comparison with established forecasting models, including PatchTST.
- Cover short-, medium-, and long-term forecasting.
- Allow investigation of how teacher reliability changes with prediction duration.
- Help evaluate the effect of forecasting horizon on student performance, knowledge transfer, and uncertainty calibration.

## Consequences

- Enables horizon-wise comparison of teacher and student performance.
- Supports analysis of whether reliability-aware distillation provides different benefits across horizons.
- Increases training and evaluation time because each horizon requires separate experiments.
- Requires consistent data splits, input lengths, and evaluation procedures across comparable experiments.

## References

- [PatchTST: A Time Series Is Worth 64 Words](https://arxiv.org/abs/2211.14730)
- [ETT Dataset Repository](https://github.com/zhouhaoyi/ETDataset)
