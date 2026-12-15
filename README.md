# Benzene at one million determinants

OpenPhysics-Bench Problem 45 · `benzene-sci-variational` · OpenRSI Physics Commons

Author: Bo Chen | University of Hong Kong | bochencs | solver

AI models and settings: GPT-6 series (xhigh)

The submitted selected configuration interaction (SCI) state has a **numerically evaluated variational energy of −231.4785452020555 Eh** (correlation energy −756.726071 mEh). This is 2.629 µEh lower than the rounded report for #164 at the same determinant budget. No perturbative correction or extrapolation enters the result.

**This is a community improvement building on #164** (2026-12-03), published after the 2026-11-10 benchmark source cutoff. Its public result (−756.723442 mEh, score 56.8559) was the Stage 1 target. Its public issue title motivated both Stage 2 prompts: CI-coupled orbital optimization, SO-PNO shells and 108/108 D₃h symmetry healing. See [provenance and chronology](provenance/PROVENANCE.md) and [prompt summaries](trace/README.md).

We computed every wavefunction from the shipped Problem 45 RHF integrals in `files/` and restarted only from our own checkpoints. We imported no external FCIDUMPs, orbitals or determinant lists, and no code from #164 or #166.

## Problem and official replay

The fixed frozen-core benzene/cc-pVDZ Hamiltonian has 30 active electrons (15 α, 15 β) in 108 spatial orbitals. The checker rotates the integrals into the submitted orbital basis and evaluates `E = E_core + (cᵀ H_active c)/(cᵀ c)` over at most 1,000,000 distinct determinants. It uses `E_core = −91.16678433119546 Eh` and `E_HF_ref = −230.721819131 Eh`. With energies in Eh, `Ec [mEh] = 1000 × (E − E_HF_ref)`; lower is better.

| Official field | Replay value |
|---|---:|
| `valid` / `level` / `milestone` | true / A / L3 |
| `energy` (Eh) | −231.4785452020555 |
| `ec_mEh` (mEh) | −756.7260710555104 |
| `ndet` | 1,000,000 |
| `pairs` (connected pairs) | 301,832,832 |
| `work` (candidate pairs) | 547,272,853 |
| `score` | 56.8741 |
| `records_version` | `82bc51408edb` |

`results/official_check_output.txt` preserves stdout from the unmodified checker. `results/verdict.json` is its final JSON object, formatted for reading. The digits above identify this replay; floating-point reductions can vary in the last places.

## Frozen references

The following are the built-in records dated 2026-11-10, not a live leaderboard. Each milestone test applies only if no higher milestone is reached. The last column gives the reference energy minus this result, rounded to six decimals. Positive values favor this state.

| Anchor | Ec (mEh) | Reference calculation | Difference (mEh) |
|---|---:|---|---:|
| Baseline | −690.363 | Eriksen et al., SI S9, canonical HF iCI, ~1.12 million determinants | +66.363071 |
| L1 | ≤ −739.15 | Loos, Damour and Scemama, Boys-localized CIPSI, 1,310,720 determinants | +17.576071 |
| L2 | ≤ −749.43 | Eriksen et al., SI S7, partially optimized localized ASCI, 1,000,000 determinants | +7.296071 |
| Frozen record | −752.84 | Zhang et al., CDFCI in optimized SHCI orbitals, 893,174 determinants | +3.886071 |
| L3 | < −752.845 | Frozen record minus the 0.005 mEh match tolerance | +3.881071 |
| L4 | ≤ −761.51 | Eriksen et al., SI S7, localized ASCI, 2,000,000 determinants | −4.783929 |

The benchmark retains the million-determinant cap even when a reference used more. The L2 match band extends from −752.845 through −752.835 mEh, inclusive, and scores 30. In L3 the checker floors `30 + 60 × (−752.845 − Ec)/(−752.845 + 761.51)` to four decimal places. The −774.64 mEh frontier is a score anchor, not another milestone.

Sources as indexed by the checker:

- Eriksen et al., *The Ground State Electronic Energy of Benzene*, *J. Phys. Chem. Lett.* **11**, 8922–8929 (2020), arXiv:2008.02678, Supporting Information Tables S7 and S9.
- Loos, Damour and Scemama, *J. Chem. Phys.* **153**, 176101 (2020), arXiv:2008.11145, Table II data.
- Zhang, Wang, Lu and Li, arXiv:2605.04483v2, Table 1: the published variational reference within the cap, −752.84 mEh with 893,174 determinants.

## Physics Commons comparisons

Differences use the displayed precision of the earlier reports, not fresh evaluations of their states.

| Problem 45 submission | Reported Ec (mEh) | Energy lowering here |
|---|---:|---:|
| #164 (accepted, L3) | −756.723442 | 2.629 µEh |
| #170 | −756.719831 | 6.240 µEh |
| #166 (accepted) | −756.167 | 0.559 mEh |

Relative to #164, the score increases from 56.8559 to 56.8741 (+0.0182 points).

## State preparation and compute

State preparation used two GPUs. The search repaired D₃h symmetry in the 108 × 108 orthogonal orbital basis and coupled the CI solution to L-BFGS optimization of occupied–occupied (`oo`), virtual–virtual (`vv`) and occupied–virtual (`ov`) rotations.

Sharded screening of the external determinant space reached a threshold of `2.5e-6` to retain quadruple excitations reached from multiple parents. Spin-partner and disconnected-quadruple completion expanded the candidate pool. Coupled-transfer Davidson selection used intermediate spaces of 1.65 million determinants. Only the retained million enter the official evaluation.

Candidate generation did not enforce exact spin symmetry after pruning. DelicateNorman (#1222) reports 360 unpaired determinants in the submitted million, singlet weight ≈0.999201, ⟨S²⟩ ≈0.004971 and odd-spin weight ≈6.96 × 10⁻⁷. The orbital matching test is not a spin diagnostic. The independent replay gave −231.478545201986 Eh (−756.726070986 mEh), score 56.8741.

## Reproduce the evaluation

Run from the package root. The first command needs only Python 3's standard library. It checks package integrity, array layout and the archived verdict; it does not evaluate the Hamiltonian.

```sh
python3 -B verify.py
```

For an independent energy evaluation, replace `<official_task>` with the official task directory containing `check.py` and its original `files/` data and kernel. This step requires NumPy and a C++17-capable `g++` with OpenMP. The archived replay used 12 CPU threads, with no GPU computation. Elapsed time is not part of the score.

```sh
export RSI_CHECK_THREADS=12
python3 -B <official_task>/check.py submission
```

`src/` contains the search sources, including the separate queue verifier `src/verify.py`. See [source usage and run history](provenance/PROVENANCE.md) and [worker/checker excerpts](provenance/worker_and_verifier_logs.txt). The [input manifest](provenance/task_inputs.sha256) identifies the eight task files and checker.

- `submission/wavefunction.npz`: 40,094,290 bytes; SHA-256 `2da0d27a3a2d8d05ba8325da103a3c0f73dcdb97849874373d6ee1d368241660`
- Official `check.py` SHA-256: `282c1ffc73f76dc1c5b5eeab19c20298118a3da607d7ea3ad54de076986361d9`
