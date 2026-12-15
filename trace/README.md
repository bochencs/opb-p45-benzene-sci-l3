# Trajectory Log

`trace/solver_trace.jsonl` contains the timestamped, redacted session trajectory (183 events) across the three development stages:
1. `d3h_healing_oo`: D3h orbital symmetry diagnosis and repair (108/108 matches) plus coupled determinant transfer and CI-coupled orbital optimization.
2. `deep_quadruple_screening`: Sharded GPU external-space screening (threshold 2.5e-6), multi-parent quadruple and spin-partner recovery, and 1.65M coupled-transfer Davidson selection surpassing prior records.
3. `packaging_verification`: Exact byte-identical replay through unmodified `check.py` and standalone package verification.

Private paths, hostnames, and internal CLI metadata have been redacted.
