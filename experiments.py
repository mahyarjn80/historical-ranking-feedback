#!/usr/bin/env python3
"""Reproducible mechanism illustrations, NOT a regret benchmark.

By Mahyar JafariNodeh (mahyarjn@mit.edu).
Python standard library only. Run from any directory. Writes generated data
to outputs/. Each replicate has its own documented deterministic seed.
"""
import csv
import hashlib
import json
import math
import random
import statistics
import sys
from fractions import Fraction as F
from pathlib import Path

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
BASE_SEED = 20261128


def logistic(x):
    return 1.0 / (1.0 + math.exp(-x))


def quantile(values, q):
    s = sorted(values)
    p = (len(s) - 1) * q
    lo, hi = math.floor(p), math.ceil(p)
    return s[lo] + (p - lo) * (s[hi] - s[lo])


def summary(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    se = sd / math.sqrt(len(values))
    return dict(n=len(values), mean=mean, sd=sd,
                mean_ci95_normal=[mean - 1.96 * se, mean + 1.96 * se],
                replicate_p05=quantile(values, .05),
                replicate_p50=quantile(values, .5),
                replicate_p95=quantile(values, .95))


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dilution():
    """Condition on H old occurrences per action, all with utility zero.

    The next 100 rounds use p=(1/2,1/2), K=2 and utilities (0,+/-1/2).
    Counts include both current proposals before the ranking. Worlds share
    proposals and uniforms (a coupling for comparison; not extra feedback).
    """
    repeats, rounds, tau, gap = 800, 100, .5, .5
    old_counts = [0, 50, 200, 1000, 5000]
    raw, endpoints = [], []
    for h_index, h in enumerate(old_counts):
        cell = []
        for rep in range(repeats):
            seed = BASE_SEED + 100000 * h_index + rep
            rng = random.Random(seed)
            fresh = [0, 0]
            mixed = wins_plus = wins_minus = 0
            kl = 0.0
            for t in range(1, rounds + 1):
                a, b = rng.randrange(2), rng.randrange(2)
                fresh[a] += 1
                fresh[b] += 1
                score = gap * fresh[1] / (h + fresh[1]) if h + fresh[1] else 0
                pplus = logistic(score / tau)
                pminus = logistic(-score / tau)
                draw = rng.random()  # consume one PL pair draw on every round
                if a != b:
                    mixed += 1
                    wins_plus += draw < pplus
                    wins_minus += draw < pminus
                    # Conditional KL: identical proposal laws, only rankings differ.
                    kl += (pplus * math.log(pplus / pminus)
                           + (1-pplus) * math.log((1-pplus)/(1-pminus)))
            assert sum(fresh) == 2 * rounds
            row = dict(old_count_per_action=h, replicate=rep, seed=seed,
                       rounds=rounds, fresh_count_0=fresh[0], fresh_count_1=fresh[1],
                       mixed_pairs=mixed, wins_plus=wins_plus, wins_minus=wins_minus,
                       final_score_plus=score, final_pair_probability_plus=pplus,
                       final_pair_probability_minus=pminus, conditional_path_kl=kl)
            raw.append(row)
            cell.append(row)
        endpoints.append(dict(
            old_count_per_action=h,
            final_pair_probability_plus=summary([r["final_pair_probability_plus"] for r in cell]),
            conditional_path_kl=summary([r["conditional_path_kl"] for r in cell]),
            pooled_win_rate_plus=sum(r["wins_plus"] for r in cell)/sum(r["mixed_pairs"] for r in cell),
            pooled_win_rate_minus=sum(r["wins_minus"] for r in cell)/sum(r["mixed_pairs"] for r in cell),
            mean_mixed_pairs=statistics.mean(r["mixed_pairs"] for r in cell)))
    write_csv("dilution_raw.csv", raw)
    return dict(parameters=dict(repetitions=repeats, tail_rounds=rounds, n=2, K=2,
                                strategy=[.5,.5], B=1, tau=tau,
                                tail_utilities_plus=[0,gap], tail_utilities_minus=[0,-gap],
                                old_counts_per_action=old_counts, old_utilities=0,
                                seed_formula="20261128 + 100000*h_index + replicate"),
                endpoints=endpoints)


def inversion():
    """Stationary utilities make the historical gap exactly constant on pairs."""
    repeats, n, K, tau, B = 400, 3, 2, .5, 1
    utilities = [-.4, .1, .4]
    true_gap = utilities[2] - utilities[0]
    true_p = logistic(true_gap/tau)
    pmin = logistic(-2*B/tau)
    windows = [100, 400, 1600, 6400]
    raw, cells = [], []
    for mi, m in enumerate(windows):
        rows = []
        for rep in range(repeats):
            seed = BASE_SEED + 1000000 + 100000*mi + rep
            rng = random.Random(seed)
            counts, wins, pairs = [0]*n, 0, 0
            for t in range(m):
                a, b = rng.randrange(n), rng.randrange(n)
                counts[a] += 1
                counts[b] += 1
                # Current occurrences guarantee each ranked action has its
                # stationary score, even when this is its first proposal.
                first_wins = rng.random() < logistic((utilities[a]-utilities[b])/tau)
                if {a,b} == {0,2}:
                    pairs += 1
                    wins += (a == 2 and first_wins) or (b == 2 and not first_wins)
            phat = wins/pairs if pairs else .5
            clipped = min(1-pmin, max(pmin, phat))
            estimate = tau*math.log(clipped/(1-clipped))
            assert sum(counts) == K*m
            row = dict(window_rounds=m, replicate=rep, seed=seed, pair_count=pairs,
                       wins_2_over_0=wins, win_fraction=phat, clipped_fraction=clipped,
                       clipped=int(phat != clipped), gap_estimate=estimate,
                       error=estimate-true_gap, count0=counts[0],count1=counts[1],count2=counts[2])
            rows.append(row)
            raw.append(row)
        cells.append(dict(window_rounds=m,
                          estimate=summary([r["gap_estimate"] for r in rows]),
                          pair_count=summary([r["pair_count"] for r in rows]),
                          error=summary([r["error"] for r in rows]),
                          rmse=math.sqrt(statistics.mean(r["error"]**2 for r in rows)),
                          clipped_fraction=statistics.mean(r["clipped"] for r in rows),
                          empty_pair_replicates=sum(r["pair_count"] == 0 for r in rows)))
    write_csv("inversion_raw.csv", raw)
    return dict(parameters=dict(repetitions=repeats,n=n,K=K,tau=tau,B=B,
                                utilities=utilities,strategy=[1/n]*n,
                                gap_action_2_minus_0=true_gap, true_pair_probability=true_p,
                                clip_probability=[pmin,1-pmin],windows=windows,
                                seed_formula="20261128 + 1000000 + 100000*window_index + replicate"),
                cells=cells)


def frozen_identity():
    """Exact rational arithmetic, including the selected-label-zero conversion."""
    raw, examples = [], []
    initial_counts = [120,80,60]
    initial_means = [F(1,5),F(-3,10),F(1,10)]
    M = 40
    max_float_error = 0.
    for K in [2,5]:
        for a in range(3):
            for rep in range(100):
                seed = BASE_SEED + 2000000 + K*10000 + a*1000 + rep
                rng = random.Random(seed)
                utilities = [F(rng.randrange(-20,21),20) for _ in range(M)]
                g = sum(utilities,F(0))/M
                r = 0 if a != 0 else 1
                nstart, nend = initial_counts[a], initial_counts[a]+K*M
                old_sum = initial_counts[a]*initial_means[a]
                new_sum = old_sum + K*sum(utilities,F(0))
                end_mean = new_sum/nend
                dstart = initial_means[a]-initial_means[r]
                dend = end_mean-initial_means[r]
                reconstructed = (nend*dend-nstart*dstart)/(K*M)
                assert reconstructed == g-initial_means[r]
                conversion = initial_means[1]-initial_means[0] if a == 0 else F(0)
                target = g-initial_means[0]
                recovered = reconstructed+conversion
                assert recovered == target
                error = abs((nend*float(dend)-nstart*float(dstart))/(K*M)
                            + float(conversion)-float(target))
                max_float_error = max(max_float_error,error)
                row = dict(K=K, selected_action=a, reference_action=r,replicate=rep,seed=seed,
                           M=M,N_start=nstart,N_end=nend,
                           delta_start=float(dstart),delta_end=float(dend),
                           true_block_mean=float(g),conversion=float(conversion),
                           common_baseline=float(initial_means[0]),
                           target=float(target),reconstructed=float(recovered),
                           exact_error=str(recovered-target),float_error=error)
                raw.append(row)
                if rep == 0:
                    examples.append({**row,"block_utilities":[float(u) for u in utilities]})
    write_csv("frozen_identity_raw.csv",raw)
    return dict(parameters=dict(repetitions_per_K_action=100, Ks=[2,5],n=3,M=M,
                                initial_counts=initial_counts,
                                initial_means=[float(x) for x in initial_means],
                                selected_utilities="iid integers -20..20 divided by 20, fixed before block",
                                seed_formula="20261128 + 2000000 + K*10000 + action*1000 + replicate"),
                exact_cases=len(raw),exact_failures=0,max_float_error=max_float_error,
                examples=examples,
                limitation="Exact latent endpoint identity only; no window estimator or learner is run.")


def main():
    result = dict(schema_version=1,base_seed=BASE_SEED,
                  purpose="Mechanism illustrations, not algorithm regret or theorem validation",
                  uncertainty="mean_ci95_normal is an approximate Monte Carlo mean CI; p05/p95 are replicate spread",
                  dilution=dilution(),inversion=inversion(),frozen_identity=frozen_identity())
    result["provenance"] = dict(
        python_random="random.Random per replicate; Python standard library",
        python_version=sys.version,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        raw_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(OUT.glob("*_raw.csv"))})
    target=OUT/"mechanisms.json"
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Generated dilution, inversion, and 600 exact identity checks in outputs/.")



if __name__ == "__main__":
    main()
