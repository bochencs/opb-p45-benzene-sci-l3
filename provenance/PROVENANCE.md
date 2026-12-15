# Problem 45: provenance and checkpoint history

**This is a community improvement building on #164** (2026-12-03), published after the 2026-11-10 benchmark source cutoff. Its public result (−756.723442 mEh, score 56.8559) was the Stage 1 target. Its public issue title motivated both Stage 2 prompts: CI-coupled orbital optimization, SO-PNO shells and 108/108 D₃h symmetry healing. All documented checkpoints follow that target. The benchmark also restricts using Physics Commons results and consulting earlier attempts. The search used two GPUs rather than the original eight-core CPU protocol.

## Inputs and code lineage

We computed every wavefunction from the shipped Problem 45 RHF integrals in `files/` and restarted only from our own checkpoints. We imported no external FCIDUMPs, orbitals or determinant lists, and no code from #164 or #166.

The campaign staged the official task files from a local mirror because the test tree lacked the arrays. `preflight.py` checked six payload digests against `files/info.json` and recorded them in the first six lines of `preflight.log`. To verify all nine files below, run `sha256sum -c /path/to/provenance/task_inputs.sha256` from the official task root.

| File | Bytes | SHA-256 |
|---|---:|---|
| `files/eri_s8.npy` | 138603656 | `37aac973fc90c81625dc1efc5134ce001650170f673fa5ebe8cccb0c444eb97a` |
| `files/geometry.xyz` | 462 | `9798b19c5744fc530c869fc6dca8431a04a4140da82d5dbaab5c82463e9d3ce2` |
| `files/h1.npy` | 93440 | `3e84e198a0f16f700696f0b5db225f00a3ad686e560008a5741785d5d5a3face` |
| `files/info.json` | 1658 | `b427a8a3a018d43aec8c4f89cefe5409af69266a4f060662bbe8266eb17ddb78` |
| `files/mo_coeff.npy` | 104096 | `f25d642cb4d671c54fa7aecb613d2b2923e1f5218ae5501eda579d76c39a1ba3` |
| `files/mo_energy.npy` | 1040 | `0f53b2d529bf2229169a6dbe7d1be10be1840f102c8fd9e7dccba99657f8a8b8` |
| `files/ovlp.npy` | 104096 | `3065ad6b9034faf154270e7c0077287d92e4f7e1e19cd8edd4a5a2d6e239a9ef` |
| `files/sci_energy.cpp` | 10301 | `d6cec3dbd08980a2e45bc24b832e26cd276e5593faa583c6442159a74a433e3a` |
| `check.py` | — | `282c1ffc73f76dc1c5b5eeab19c20298118a3da607d7ea3ad54de076986361d9` |

The campaign adapted an earlier local benzene solver, removed its warm-start paths and reused its CUDA kernel (`engine.cu`) byte for byte.

`calibration.py` loads the task one- and two-electron integrals, RHF energies, coefficients and overlap. It constructs localized rotations and starts from `[32767, 0, 32767, 0]`, the doubly occupied 15-orbital reference. `heal.py` also reads the task geometry. Screened excitations grow the selected space. In continuation mode, `solve.py` reads the worker’s saved NPZ. `frontier.py` and its descendants restore a locally verified state through `out/NEW_BEST.json` and recompute its energy.

## Checkpoints and time base

[Worker and verifier excerpts](worker_and_verifier_logs.txt) preserve original lines with source locations. Queue IDs encode `time.time_ns()` followed by worker ID. All times below are UTC on **2026-12-15**. The second time is the filesystem modification time of the saved `verdict.json`, not a timestamp printed by the checker. Hashes were measured on the retained remote NPZs. The priority verifier checked the lowest estimate first, so file order is not submission order. The excerpts pair records by ID; intervening iterations are omitted.

| Queue ID | Queued / verdict mtime | Checker E (Eh) | Ec (mEh) | A / L3 score | NPZ SHA-256 |
|---|---|---:|---:|---:|---|
| `1797324565092923378-4` | 08:49:25.092923378 / 08:51:10.842800660 | −231.47627717172207 | −754.4580407220849 | 41.1693 | `f0f296926ee3d3d1b3092d5dd838a4097390a8a9467334e9488e5c6f43e04920` |
| `1797356564058335058-5` | 17:42:44.058335058 / 17:44:23.300564095 | −231.47852125769373 | −756.7021266937388 | 56.7083 | `d6b3578067ea6b9c097da5039bbd77733abbd206355edbbc21b01f8890fff0b9` |
| `1797362032788769139-4` | 19:13:52.788769139 / 19:14:29.199966283 | −231.47854520205027 | −756.7260710502808 | 56.8741 | `2da0d27a3a2d8d05ba8325da103a3c0f73dcdb97849874373d6ee1d368241660` |

All three have 1,000,000 determinants and records version `82bc51408edb`. `check.py` requires Ec strictly below −752.845 mEh for L3 until L4 and floors the score to four decimals. The first row is the first L3 in `verify.log` (line 9). The second is the incumbent in trace events 22 and 37. `verify.long.log:1139` reports 300,451,334 connected pairs, work 544,942,446. The last row is `verify.long.log:1311`, also captured in trace event 159. The separate CPU replay of the same bytes in `results/` gave −231.4785452020555 Eh, −756.7260710555104 mEh. Last-digit differences do not change the score.

### How the workers reached those states

1. Preflight reproduced HF at −230.72181914255873 Eh and two-state CI at −230.73017958861183 Eh. Both workers grew through 12k, 50k, 180k and 480k targets to a million. `4.log` and `5.log` show distinct localized starts. The first worker-5 million scored 47.5825.
2. At the switch from calibration, the launch script copied each last queued state into its own `scratch/laneN/continuation/`. Worker 4 reloaded `1797324831231827627-4` (−755.8668808542905 mEh recomputed; no matching verifier line retained). Worker 5 reloaded `1797324829975297799-5` (999,999 determinants, checked −756.2966881214663 mEh). `verify.log` ends with a broken pipe; `verify.long.log` starts with that worker-5 check. The detached worker-5 continuation queued the plateau state at elapsed 31,717.70 s.
3. `4.coupled.log` starts at −756.702126684797 mEh and reaches the state reloaded at −756.703779133269 in `5.frontier.log`. Thus the repaired branch used a descendant of the diagnosis state. After projection and regrowth the checker reported −756.7182660357048. `4.frontier.log` resumes there and approaches −756.722976. `5.deep.log` records a failed source-inspection call; the corrected restart is `5.screen.log`.
4. Screening at `7e-6` yielded −756.7239611122716 and, after orbital optimization, −756.7240637819168. Worker 5 also screened at `2.5e-6` with 64 shards. Worker 4 tested partner generation and split natural orbitals in `4.shell.log`. `4.orbit.log` starts at −756.724259068492, matching shell job `1797358888871210100-4`, **not** the later −756.724275 shell result. The two workers overlapped; not every trial was an ancestor. The submitted worker-4 cycle used `6e-6`, a 1.65M proposal graph and two accepted orbital steps. Only its retained million was scored.
5. Packaging took a snapshot while the workers continued. The later live pointer inspected for this review named job `1797366809190663241-4` (−756.7261285387872 mEh, score 56.8745), **not** the submission. The fixed hash in the table identifies the deliverable.

## Prompt and method disclosure

These summaries use the retained prompts behind the three placeholders in [the trace](../trace/README.md). Before them, the **initial campaign** prompt already supplied #164’s −756.723442 mEh, score 56.8559, and requested improvement below −756.73, eventually targeting L4. It also pointed to local diagnostics and proposed orbital L-BFGS and swaps.

1. **Orbital repair:** investigate the −756.702127 plateau, check whether `U` can rotate, and try symmetry repair, coupled selection and orbital optimization to surpass #164. The prompt explicitly named #164’s CI-coupled optimization, SO-PNO shells and 108/108 D₃h healing. Local evidence supplied the diagnosis and implementation: 101/108 matches above 0.99 under a 120° rotation, 108/108 in the molecular plane, and a six-virtual group-action defect. `heal.py` fits two triplets on indices 37, 38, 43, 47, 56, 65 and projects by averaging and polar decomposition. Trace event 74 records 108 matches for each tested operation after relaxation. This is a numerical orbital test, not an exact many-electron symmetry constraint.
2. **Deeper search:** the prompt again cited #164’s methods and gap, asking for density, shell, partner and residual diagnostics, larger trial pools and continued improvement. The earlier solver already optimized `oo`, `vv`, `ov`; the later prompt encouraged revisiting those blocks. The reviewed title did not supply the `2.5e-6` threshold or the detailed coupled-transfer implementation. `deep.py` specifies the schedule; the first logged top 10,000 included 7,688 quadruples. The schedule and coupled trials predate that count. Partner generation followed; final pruning did not enforce spin purity.
3. **Packaging:** take the latest verified snapshot without stopping the workers, replay and hash it, compare with #164, #170 and #166, and document the workflow. The trace shows a local lookup of public titles during packaging. The benchmark influenced continuation and the decision to report a crossing, not an automatic stop at −756.723442. The workers used a deadline; the verifier wrote flags below −756.73 and at or below −761.51.

## Reading and building the source

Use a separate writable directory containing the contents of `src/` beside official `check.py` and `files/`. The archive excludes task data, binaries and working states. The search used Linux, two CUDA GPUs, CUDA 12.5 targeting `sm_80`, GCC 11.4/OpenMP, Python, NumPy, SciPy and CUDA-enabled PyTorch. Run `bash build.sh` then `python3 -B preflight.py` there. Keep assertions enabled in search scripts. The build script now builds all four libraries, including `transfer.so` from `couples.cu`; set `CUDA_ARCH` to override the architecture. Queue verifiers now record relative paths. The trace records intermediate source edits.

Workers `4` and `5` select visible CUDA indices 0 and 1. `GO` contains the Unix deadline in seconds. Initial programs were `calibration.py` and `calibration_verify.py`; the continuation used `python3 -u solve.py 5 continue` (likewise 4) with the NPZ and `estimate.json` copied as described above. `src/verify.py` consumes `queue/` via official `check.py` and publishes verified improvements under `out/`; it is not the repository integrity checker. Later entry points were `frontier.py`, `deep.py`, `shell.py` and `orbit.py` with the worker number. They share source fragments and require the working directory and a local verified incumbent. Worker timing, manual handoffs and parallel reductions can change the optimization trajectory.
