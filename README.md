# Run-Length-Limited Sensitivity Certification and Coupled Accounting for Continual User-Time Differential Privacy

Self-contained PVLDB Vol. 20 Artifact repository (`https://github.com/thy919100815-art/rll-dp`) and full technical report ([`rll_dp_full_version.pdf`](rll_dp_full_version.pdf)).

## Repository Contents

- `rll_dp_core.py`: Core exact-DP / Howard max-mean cycle planner, $10^{14}$-scaled pure-integer verifier (`verify_cert_exact_integer`), Top-$k$ full-period verifier, cross-family Distinct + Additive joint solver, and strict RLL($W$) Markov LTI spectral lower-bound solver.
- `rll_streaming_engine.cpp`: Multi-threaded C++17 streaming engine (`Distinct` 1-byte counters, `CompactTopkEngine`, `DenseRingTopkEngine`, Canonne Discrete Gaussian sampling, 91-day silent warmup gate, parameterized PAVA post-processing, Top-$k$ `prev_V`/`hat_V` checkpointing, and atomic temp+fsync+rename CRC64-ECMA snapshots with idempotent replay).
- `coupled_sparse_solver.cpp`: Multi-threaded C++17 6,036,849-state sparse $(0,1,7)$ product-automaton DP, Howard policy iteration, and $10^{14}$-integer Bellman verifier.
- `run_e0_to_e6.py` & `run_r2_math_checks.py`: End-to-end E0–E6 experimental benchmark and mathematical verification drivers.
- `run_cross_family_pava_eval.py`: End-to-end 4-dataset 200-CRN cross-family + PAVA evaluation driver (`final_rev_extensions.cross_family_empirical_4ds`).
- `run_r4_bestd_extensions.py`: High-order `Best-d` cutting-plane optimization, $10^{14}$-integer certification, and 4-dataset CRN evaluation driver (`final_rev_extensions.bestd_r4_extensions`).
- `verify_indep_bestd_int.py`: Integer certification verifier for independent `Best-d` configurations.
- `rll_dp_full_version.pdf`: Synchronized full technical report (complete proofs, extended parameters, and tables).
- `plot_budget_utilization.py`: Generates `paper_assets/fig_budget_utilization.pdf` comparing budget utilization against $\bar{\rho}(h)$ under `Uniform` and `Curve-Aware 50/50`.
- `quick_verify.py`: Offline verification script (**< 1 minute**, no external raw datasets required).
- `deps/`: Self-contained helper modules (`discrete_gaussian.py`, `core_v2.py`, `wildchat_real_benchmark.py`, `prepare_wildchat_public_manifest.py`).
- `results/cert_bundle.json`: Precomputed exact integer certificates, unrounded noise scales (Distinct, Additive, and Top-$k$ 630-day slopes), and cross-family / sparse-filter parameters.
- `results/full_results.json`: Aggregated benchmark results used by the paper tables and figures. Headline verified entries include:
  - Amazon-2023 511-day 3-family streaming (16 threads, true 5-department additive mapping, `D/Z/V/Additive` 0-diff): `7,884,961` raw events (`5,623,839` additive records) in `8.06 s` (`0.98M ev/s`, peak RSS `645.82 MiB`).
  - MovieLens-32M crash recovery: `3,990,434`-byte snapshot (`3.81 MiB`), write `15.01 ms`, restore `9.58 ms`, `bit_exact=True` including decoded Top-$k$ `hat_V` (`max_diff_hatV=0`).
  - Distinct-only dense-ID kernel ($N=10^8$, 16 threads): `36.35M ev/s`, peak RSS `502.04 MiB`.
- `paper_assets/`: LaTeX table/figure generator (`build_paper_assets.py`), style/bibliography files (`pvldb.sty`, `acmart.cls`, `ACM-Reference-Format.bst`, `references.bib`), generated main/appendix tables, and vector figures.

---

## Build & Prerequisites

Requires:
- **Python >= 3.10** with dependencies from `requirements.txt` (`numpy>=2.0`, `scipy>=1.10`, `matplotlib>=3.7`, `pandas>=2.0`, `pyarrow>=12.0`).
- **C++17 compiler** (`g++ >= 8.1` or `clang++`).

```bash
pip install -r requirements.txt
make
```

`Makefile` automatically selects `.exe` and `-lpsapi` on Windows, and standard POSIX binaries on Linux/macOS.

### Standalone `g++` Compile Commands (without `make`)

**Linux / macOS:**

```bash
g++ -O3 -std=c++17 -Wall -Wextra -pthread -o rll_streaming_engine rll_streaming_engine.cpp
g++ -O3 -std=c++17 -Wall -Wextra -pthread -o coupled_sparse_solver coupled_sparse_solver.cpp
```

**Windows (MinGW-w64):**

```powershell
g++ -O3 -std=c++17 -Wall -Wextra -pthread -o rll_streaming_engine.exe rll_streaming_engine.cpp -lpsapi
g++ -O3 -std=c++17 -Wall -Wextra -pthread -o coupled_sparse_solver.exe coupled_sparse_solver.cpp -lpsapi
```

---

## Option 1: Quick Verification (< 1 Minute, Offline)

Run the built-in offline verification suite (no raw datasets required):

```bash
python3 quick_verify.py
```

This runs four checks:
1. Live $8{,}281$-state automaton, Howard max-mean cycle, and $K_{\mathrm{int}}=10^{14}$ pure-integer Bellman certificates for Distinct (`Equal-MSE` / `Min-Sum-MSE`, `W90-Matched`, `Curve-Aware 50/50`), Top-$k$ (`B_cat=4` full-period $1\dots 995$), Cross-Family Distinct + Additive (exhaustive 9-pair brute-force check + live $C=50$ integer verification), and strict RLL($W$) Markov spectral lower bounds ($W=7, 30$).
2. Live C++17 `coupled_sparse_solver` cross-validation against Python ($W=7$ dense augmented check and $W=90$ 6,036,849-state sparse check with 20,041 reachable states and 0 integer violations).
3. Live C++17 `rll_streaming_engine --mode crash_self_test` verifying atomic CRC64-ECMA checkpointing, idempotent 3-day replay, 91-day warmup gating, and parameterized W90-Matched PAVA weights.
4. Regeneration of LaTeX tables (`paper_assets/tables_generated.tex`, `paper_assets/tables_appendix.tex`) and vector figures from `results/`.

*(Note: step 4 writes preview PNGs under `paper_assets/_previews/`, which are gitignored.)*

---

## Option 2: Full End-to-End Reproduction (E0–E6 + 4 Public Datasets)

Raw datasets are **not** bundled in this repository. To reproduce the full 511-day trace evaluation across all four public logs:

1. **MovieLens-32M**: Download `ml-32m.zip` from GroupLens (`https://files.grouplens.org/datasets/movielens/ml-32m.zip`) and place it at `data/ml-32m.zip` (or set `RLL_DP_DATA_DIR`).
2. **WildChat-4.8M**: `allenai/WildChat-4.8M` on Hugging Face (`https://huggingface.co/datasets/allenai/WildChat-4.8M`).
3. **StackOverflow-Posts**: `mikex86/stackoverflow-posts` shards 53–57 on Hugging Face (`https://huggingface.co/datasets/mikex86/stackoverflow-posts`).
4. **Amazon-Reviews-2023**: `McAuley-Lab/Amazon-Reviews-2023` 5-core rating-only CSVs on Hugging Face (`https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023`).

Items 2–4 are fetched automatically via public HTTP Range/CSV requests and cached under `cache/` on first run (both `data/` and `cache/` are gitignored). Then run:

```bash
python3 run_e0_to_e6.py --threads 16
python3 run_cross_family_pava_eval.py
python3 run_r4_bestd_extensions.py
python3 verify_indep_bestd_int.py
python3 run_r2_math_checks.py
python3 paper_assets/build_paper_assets.py
```

*(Expect ~15–25 minutes on a 16-core CPU depending on network download speed for raw datasets.)*
