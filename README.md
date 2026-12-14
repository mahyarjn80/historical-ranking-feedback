# Historical ranking feedback: reproducible illustrations

**Mahyar JafariNodeh** · mahyarjn@mit.edu

Companion code for *Online Learning from Rankings of Historical Means Without a Variation Assumption*, a MIT 6.7980 Multi-Agent Learning project report.

These experiments illustrate the feedback mechanism. They do **not** run the learning algorithms, estimate a regret rate, or certify a proof.

## Run

Python 3.10 or newer; standard library only. No downloads, credentials, packages, or archived project files are required.

```sh
python3 experiments.py
python3 tables.py
```

The first command generates the raw observations, a detailed experiment summary, and 600 exact-arithmetic identity checks. The second produces the paper's two LaTeX tables and full-precision numerical summaries in `outputs/`. Displayed table values use three decimal places; raw observations and computed statistics retain full precision. Results at the last floating-point digit may vary across platforms.

## Experiments

- **Dilution:** two actions, two uniformly drawn proposals per round, temperature 0.5, 100 new rounds, and 800 independent replicates for each initial history length (0, 50, 200, 1000, 5000). Initial sampled utilities are zero. Two coupled worlds have current utilities +0.5 and −0.5 for action 1. The reported win probability is implied by the final scores, not the pooled observed win fraction. Conditional path KL is accumulated only on informative pairs.
- **Inversion:** three actions with constant utilities (−0.4, 0.1, 0.4), two uniform proposals, temperature 0.5, and 400 replicates at each window length (100, 400, 1600, 6400). Invert clipped comparison frequencies to estimate the 0.8 gap. This isolates sampling noise; it does not test drifting scores.
- **Frozen baseline:** 600 exact rational checks over three selected-action labels and proposal counts 2 and 5, including the action-0 common-baseline correction. These use hidden scores as an algebraic check, not observations available to a learner.

All seeds are explicit in the code and output metadata. Each replicate has its own `random.Random` generator. The dilution worlds share proposals and comparison uniforms only to compare their distributions; the learner is not given extra information.

The dilution intervals are mean ± 1.96 standard errors. RMSE intervals use 2,000 percentile-bootstrap resamples of the independent run errors, seed 20261213074, processing windows in increasing order. These quantify Monte Carlo uncertainty, not the error of an individual utility estimate. Rounded interval endpoints may coincide.

## Files

- `experiments.py`: regenerate all raw data and exact identity checks.
- `tables.py`: summarize the data and write the paper tables.
- `CITATION.cff`: author and citation metadata.

The author is Mahyar JafariNodeh. AI tools assisted implementation and numerical checking; the report contains the detailed research AI-use disclosure. This repository contains only reproduction material, not internal drafting or review records.
