import argparse
import os

import matplotlib.pyplot as plt
import numpy as np


def run_bandit_experiment_stationary(
    T,
    S,
    *,
    p_best,
    p_worse,
    epsilon_0,
    n_trials,
    seed,
):
    """Two-armed stationary Bernoulli bandit with epsilon-greedy + linear time-conditioned epsilon schedule.

    Rewards: r_t ~ Bernoulli(p_arm), with fixed (stationary) probabilities.

    Epsilon schedule (design horizon S):
      eps_t = epsilon_0 * (1 - t/S) for t < S else 0.

    Returns:
      Monte-Carlo estimate of horizon-normalized return: E[(1/T) * sum_t r_t]
    """

    rng = np.random.default_rng(seed)

    probs = np.array([float(p_best), float(p_worse)], dtype=float)
    n_arms = 2

    counts = np.zeros((n_trials, n_arms), dtype=float)
    values = np.zeros((n_trials, n_arms), dtype=float)
    q_estimates = np.zeros((n_trials, n_arms), dtype=float)
    total_rewards = np.zeros(n_trials, dtype=float)

    for t in range(int(T)):
        if t < int(S):
            eps_t = float(epsilon_0) * (1.0 - t / float(S))
        else:
            eps_t = 0.0

        explore = rng.random(n_trials) < eps_t
        exploit = ~explore

        actions = np.zeros(n_trials, dtype=int)
        actions[explore] = rng.integers(0, n_arms, size=int(np.sum(explore)))
        if np.any(exploit):
            actions[exploit] = np.argmax(q_estimates[exploit], axis=1)

        rewards = (rng.random(n_trials) < probs[actions]).astype(float)
        total_rewards += rewards

        for arm in range(n_arms):
            mask = actions == arm
            if np.any(mask):
                counts[mask, arm] += 1.0
                values[mask, arm] += rewards[mask]
                q_estimates[mask, arm] = values[mask, arm] / counts[mask, arm]

    return float(np.mean(total_rewards / float(T)))


def grid_search_epsilon_0(
    *,
    T,
    S,
    eps_grid,
    p_best,
    p_worse,
    n_trials,
    seed,
    refine=True,
    refine_points=201,
    refine_radius_steps=4,
    refine_levels=3,
):
    eps_grid = np.asarray(list(eps_grid), dtype=float)
    eps_grid = np.unique(np.clip(eps_grid, 0.0, 1.0))
    eps_grid.sort()

    def eval_eps(eps0):
        return run_bandit_experiment_stationary(
            T,
            S,
            p_best=p_best,
            p_worse=p_worse,
            epsilon_0=float(eps0),
            n_trials=int(n_trials),
            seed=seed,
        )

    vals = np.array([eval_eps(eps0) for eps0 in eps_grid], dtype=float)
    best_idx = int(np.argmax(vals))
    best_eps = float(eps_grid[best_idx])
    best_v = float(vals[best_idx])

    if not refine or eps_grid.size < 2:
        return best_eps, best_v

    cur_grid = eps_grid
    cur_best_eps = best_eps
    cur_best_v = best_v

    for _ in range(max(1, int(refine_levels))):
        if cur_grid.size < 2:
            break
        step = float(cur_grid[1] - cur_grid[0])
        if step <= 0.0:
            break

        r = max(1, int(refine_radius_steps))
        lo = max(0.0, cur_best_eps - r * step)
        hi = min(1.0, cur_best_eps + r * step)
        if hi - lo <= 0.0:
            break

        fine_grid = np.linspace(lo, hi, int(refine_points))
        fine_vals = np.array([eval_eps(eps0) for eps0 in fine_grid], dtype=float)
        fine_best_idx = int(np.argmax(fine_vals))
        fine_best_eps = float(fine_grid[fine_best_idx])
        fine_best_v = float(fine_vals[fine_best_idx])

        if fine_best_v >= cur_best_v:
            cur_best_eps = fine_best_eps
            cur_best_v = fine_best_v

        cur_grid = fine_grid

    return cur_best_eps, cur_best_v


def _parse_int_list(s):
    s = str(s).strip()
    if not s:
        return []
    return [int(p.strip()) for p in s.split(',') if p.strip()]


def _parse_eps_map(s):
    """Parse mapping like '10:0.76,25:0.49' into {10: 0.76, 25: 0.49}."""
    s = str(s).strip()
    if not s:
        return {}
    out = {}
    for part in s.split(','):
        part = part.strip()
        if not part:
            continue
        if ':' not in part:
            raise ValueError(f"Bad --heuristic-eps-map entry '{part}'. Expected 'T:eps'.")
        k, v = part.split(':', 1)
        k = int(k.strip())
        v = float(v.strip())
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"Heuristic eps for T={k} must be in [0,1], got {v}.")
        out[k] = v
    return out


def _plot_combined(datasets_by_T, *, x_key, xlabel, title, out_path):
    """Plot all (T,S) datapoints together + one global trendline.

    This intentionally does NOT color by T.
    """
    xs_all = []
    ys_all = []
    yerr_all = []
    for T in sorted(datasets_by_T.keys()):
        xs_all.extend(list(datasets_by_T[T][x_key]))
        ys_all.extend(list(datasets_by_T[T]['delta']))
        if 'delta_stderr' in datasets_by_T[T]:
            yerr_all.extend(list(datasets_by_T[T]['delta_stderr']))

    xs = np.array(xs_all, dtype=float)
    ys = np.array(ys_all, dtype=float)
    yerr = np.array(yerr_all, dtype=float) if len(yerr_all) == len(xs_all) else None
    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    if yerr is not None:
        yerr = yerr[order]

    plt.figure(figsize=(10, 6))
    if yerr is not None:
        plt.errorbar(
            xs,
            ys,
            yerr=yerr,
            fmt='o',
            color='black',
            ecolor='black',
            elinewidth=1.0,
            capsize=2,
            alpha=0.6,
            markersize=4,
        )
    else:
        plt.scatter(xs, ys, c='black', s=30, alpha=0.6)

    if len(np.unique(xs)) >= 2:
        z = np.polyfit(xs, ys, 1)
        p = np.poly1d(z)
        xline = np.linspace(float(xs.min()), float(xs.max()), 200)
        plt.plot(xline, p(xline), color='black', linewidth=2.0)
        print(f"Global fit for {x_key}: Delta = {z[0]:.6f} * x + {z[1]:.6f}")

    plt.axhline(0, color='black', linewidth=0.5)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Performance Loss ΔV(T, T')")
    plt.grid(True, alpha=0.3)
    plt.savefig(out_path)
    print(f"Saved plot -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)

    parser.add_argument('--p-best', type=float, default=0.8)
    parser.add_argument('--p-worse', type=float, default=0.2)

    parser.add_argument('--T-values', type=str, default='10,25,50,100')
    parser.add_argument('--S-values', type=str, default='10,25,50,100')

    parser.add_argument('--n-trials', type=int, default=200000, help='Trials for final value reporting.')
    parser.add_argument('--grid-trials', type=int, default=50000, help='Trials per epsilon during grid-search.')

    parser.add_argument(
        '--n-repeats',
        type=int,
        default=1,
        help='Number of independent repetitions (different RNG seeds) used to estimate mean/std.',
    )
    parser.add_argument(
        '--repeat-seed-offset',
        type=int,
        default=1000000,
        help='Seed offset added per repeat: seed_r = seed_base + r*repeat_seed_offset.',
    )
    parser.add_argument(
        '--out-csv',
        type=str,
        default='',
        help='Optional CSV output path for aggregated statistics.',
    )

    parser.add_argument('--eps-grid-max', type=float, default=0.5)
    parser.add_argument('--eps-grid-n', type=int, default=201)

    parser.add_argument(
        '--use-heuristic-eps',
        action='store_true',
        help=(
            "If set, bypass grid-search and use --heuristic-eps-map values. "
            "Interprets the provided eps0 as a function of the *design* horizon (S)."
        ),
    )
    parser.add_argument(
        '--heuristic-eps-map',
        type=str,
        default='',
        help="Mapping like '10:0.76,25:0.49,50:0.35,100:0.23'",
    )

    parser.add_argument('--no-eps-grid-refine', action='store_true')
    parser.add_argument('--eps-grid-refine-levels', type=int, default=3)
    parser.add_argument('--eps-grid-refine-n', type=int, default=201)
    parser.add_argument('--eps-grid-refine-radius', type=int, default=4)

    parser.add_argument(
        '--out-stem',
        type=str,
        default='experiment_10_allT',
        help='Output stem under experiments/. Writes <stem>_abs.png and <stem>_normalized.png',
    )

    args = parser.parse_args()

    T_values = _parse_int_list(args.T_values)
    S_values = _parse_int_list(args.S_values)

    if not T_values or not S_values:
        raise ValueError('Need non-empty --T-values and --S-values')

    heuristic_eps = _parse_eps_map(args.heuristic_eps_map)

    eps_grid = np.linspace(0.0, float(args.eps_grid_max), int(args.eps_grid_n))
    refine = not bool(args.no_eps_grid_refine)

    print('Experiment 10: Stationary Bernoulli bandit, time-conditioned epsilon-greedy')
    print(f'Arms: Bernoulli({args.p_best}) and Bernoulli({args.p_worse})')
    print(f'T values: {T_values}')
    print(f"T' (S) values: {S_values}")
    print(f'Epsilon coarse grid: [0, {args.eps_grid_max}] with n={args.eps_grid_n}')
    print(f'Grid trials: {args.grid_trials} | Final trials: {args.n_trials}')
    print(f'Repeats: {int(args.n_repeats)}')
    if args.use_heuristic_eps:
        print('Using heuristic eps0 mapping (bypassing grid search).')
        print(f'heuristic_eps_map={heuristic_eps}')
    if refine:
        print(
            'Refinement enabled: '
            f'levels={args.eps_grid_refine_levels}, n={args.eps_grid_refine_n}, radius={args.eps_grid_refine_radius}'
        )
    else:
        print('Refinement disabled')

    datasets_by_T = {}

    def _repeat_seed(base_seed, repeat_idx):
        return int(base_seed) + int(repeat_idx) * int(args.repeat_seed_offset)

    # First compute baseline eps*(T;T) and baseline value for each T.
    baseline_by_T = {}
    for T in T_values:
        print('\n' + '=' * 80)
        print(f'Baseline optimization for T={T} (using S=T)')
        if args.use_heuristic_eps:
            if int(T) not in heuristic_eps:
                raise ValueError(f"Missing heuristic eps for T={int(T)} in --heuristic-eps-map")
            eps_star = float(heuristic_eps[int(T)])
            grid_v = float('nan')
        else:
            eps_star, grid_v = grid_search_epsilon_0(
                T=T,
                S=T,
                eps_grid=eps_grid,
                p_best=args.p_best,
                p_worse=args.p_worse,
                n_trials=int(args.grid_trials),
                seed=int(args.seed) + 101 + int(T) * 9176,
                refine=refine,
                refine_points=int(args.eps_grid_refine_n),
                refine_radius_steps=int(args.eps_grid_refine_radius),
                refine_levels=int(args.eps_grid_refine_levels),
            )
        baseline_returns = []
        for r in range(int(args.n_repeats)):
            v_r = run_bandit_experiment_stationary(
                T,
                T,
                p_best=args.p_best,
                p_worse=args.p_worse,
                epsilon_0=float(eps_star),
                n_trials=int(args.n_trials),
                seed=_repeat_seed(int(args.seed) + 202 + int(T) * 9176, r),
            )
            baseline_returns.append(float(v_r))
        baseline_returns = np.asarray(baseline_returns, dtype=float)
        v_report = float(np.mean(baseline_returns))
        v_std = float(np.std(baseline_returns, ddof=1)) if baseline_returns.size > 1 else 0.0
        v_stderr = float(v_std / np.sqrt(float(baseline_returns.size))) if baseline_returns.size > 0 else 0.0
        baseline_by_T[int(T)] = {
            'eps_star': float(eps_star),
            'grid_v': float(grid_v),
            'v_report': float(v_report),
            'v_std': float(v_std),
            'v_stderr': float(v_stderr),
            'v_by_repeat': baseline_returns,
        }
        if args.use_heuristic_eps:
            print(f"T={T}: eps0(heuristic)={eps_star:.5f}, reportV={v_report:.5f} ± {v_std:.5f}")
        else:
            print(f"T={T}: eps*={eps_star:.5f}, gridV={grid_v:.5f}, reportV={v_report:.5f} ± {v_std:.5f}")

    print('\n' + '=' * 80)
    print('Optimal eps*(T;T) summary:')
    for T in T_values:
        b = baseline_by_T[int(T)]
        label = 'eps0' if args.use_heuristic_eps else 'eps*'
        print(f"  T={int(T):>3}: {label}={b['eps_star']:.5f} (reportV={b['v_report']:.5f})")

    # Now compute mismatch losses for each (T,S) using eps*(S;T).
    for T in T_values:
        print('\n' + '=' * 80)
        print(f'Computing Δ(T,S) for T={T}')
        baseline_returns = baseline_by_T[int(T)]['v_by_repeat']

        data = {
            'S': [],
            'mismatch_abs': [],
            'mismatch_norm': [],
            'delta': [],
            'delta_std': [],
            'delta_stderr': [],
            'eps_star': [],
        }
        for S in S_values:
            if args.use_heuristic_eps:
                if int(S) not in heuristic_eps:
                    raise ValueError(f"Missing heuristic eps for S={int(S)} in --heuristic-eps-map")
                eps_star = float(heuristic_eps[int(S)])
                grid_v = float('nan')
            else:
                eps_star, grid_v = grid_search_epsilon_0(
                    T=T,
                    S=S,
                    eps_grid=eps_grid,
                    p_best=args.p_best,
                    p_worse=args.p_worse,
                    n_trials=int(args.grid_trials),
                    seed=int(args.seed) + 303 + int(T) * 9176 + int(S) * 1009,
                    refine=refine,
                    refine_points=int(args.eps_grid_refine_n),
                    refine_radius_steps=int(args.eps_grid_refine_radius),
                    refine_levels=int(args.eps_grid_refine_levels),
                )
            returns = []
            for r in range(int(args.n_repeats)):
                v_r = run_bandit_experiment_stationary(
                    T,
                    S,
                    p_best=args.p_best,
                    p_worse=args.p_worse,
                    epsilon_0=float(eps_star),
                    n_trials=int(args.n_trials),
                    seed=_repeat_seed(int(args.seed) + 404 + int(T) * 9176 + int(S) * 1009, r),
                )
                returns.append(float(v_r))
            returns = np.asarray(returns, dtype=float)
            deltas = baseline_returns - returns
            delta = float(np.mean(deltas))
            delta_std = float(np.std(deltas, ddof=1)) if deltas.size > 1 else 0.0
            delta_stderr = float(delta_std / np.sqrt(float(deltas.size))) if deltas.size > 0 else 0.0

            mismatch_abs = abs(int(T) - int(S))
            mismatch_norm = mismatch_abs / float(T)

            if args.use_heuristic_eps:
                print(
                    f"T={int(T)}, S={int(S)}: |T-S|={mismatch_abs}, eps0(heuristic)={eps_star:.5f}, "
                    f"meanΔ={delta:.5f} ± {delta_std:.5f}"
                )
            else:
                print(
                    f"T={int(T)}, S={int(S)}: |T-S|={mismatch_abs}, eps*={eps_star:.5f}, "
                    f"gridV={grid_v:.5f}, meanΔ={delta:.5f} ± {delta_std:.5f}"
                )

            data['S'].append(int(S))
            data['mismatch_abs'].append(float(mismatch_abs))
            data['mismatch_norm'].append(float(mismatch_norm))
            data['delta'].append(float(delta))
            data['delta_std'].append(float(delta_std))
            data['delta_stderr'].append(float(delta_stderr))
            data['eps_star'].append(float(eps_star))

        datasets_by_T[int(T)] = data

    out_dir = os.path.dirname(__file__)
    out_abs = os.path.join(out_dir, f"{args.out_stem}_abs.png")
    out_norm = os.path.join(out_dir, f"{args.out_stem}_normalized.png")

    if str(args.out_csv).strip():
        csv_path = str(args.out_csv).strip()
        header = (
            'T,S,mismatch_abs,mismatch_norm,eps0,baseline_mean,baseline_std,baseline_stderr,'
            'delta_mean,delta_std,delta_stderr\n'
        )
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write(header)
            for T in sorted(datasets_by_T.keys()):
                b = baseline_by_T[int(T)]
                data = datasets_by_T[int(T)]
                for i, S in enumerate(data['S']):
                    f.write(
                        f"{int(T)},{int(S)},"
                        f"{float(data['mismatch_abs'][i]):.6f},{float(data['mismatch_norm'][i]):.6f},"
                        f"{float(data['eps_star'][i]):.8f},"
                        f"{float(b['v_report']):.8f},{float(b['v_std']):.8f},{float(b['v_stderr']):.8f},"
                        f"{float(data['delta'][i]):.8f},{float(data['delta_std'][i]):.8f},{float(data['delta_stderr'][i]):.8f}"
                        "\n"
                    )
        print(f"Saved CSV -> {csv_path}")

    _plot_combined(
        datasets_by_T,
        x_key='mismatch_abs',
        xlabel="Horizon mismatch |T - T'|",
        title="Experiment 10: Stationary Bernoulli Bandit Δ vs |T-T'| (all T)",
        out_path=out_abs,
    )
    _plot_combined(
        datasets_by_T,
        x_key='mismatch_norm',
        xlabel="Normalized mismatch |T - T'| / T",
        title="Experiment 10: Stationary Bernoulli Bandit Δ vs |T-T'|/T (all T)",
        out_path=out_norm,
    )


if __name__ == '__main__':
    main()
