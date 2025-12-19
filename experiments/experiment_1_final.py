import numpy as np
import matplotlib.pyplot as plt
import os

def run_bandit_experiment(T, S, mu_best=0.8, mu_worse=0.2, epsilon_0=0.2, n_trials=20000, seed=None):
    """
    Runs the bandit experiment for a specific horizon T and schedule horizon S.
    
    Args:
        T: The actual horizon of the task.
        S: The design horizon for the epsilon schedule.
        mu_best: Mean reward of the best arm.
        mu_worse: Mean reward of the worse arm.
        epsilon_0: Initial exploration rate.
        n_trials: Number of Monte Carlo trials.
        
    Returns:
        Average horizon-normalized return.
    """
    rng = np.random.default_rng(seed)

    # True means for the two arms
    means = np.array([mu_best, mu_worse])
    
    # We can vectorize the simulation across trials for speed
    # Shape: (n_trials, T)
    
    # 1. Generate rewards for all steps and trials in advance (or on the fly)
    # However, actions depend on history, so we must iterate step-by-step.
    # But we can iterate steps 0 to T-1, updating all trials in parallel.
    
    n_arms = 2
    # Q-values: sum of rewards / count
    # Initialize counts and sums
    counts = np.zeros((n_trials, n_arms))
    values = np.zeros((n_trials, n_arms)) # This will store sum of rewards
    # To avoid division by zero, we can track estimated means directly or handle init.
    # Standard epsilon-greedy usually initializes Q=0.
    q_estimates = np.zeros((n_trials, n_arms))
    
    total_rewards = np.zeros(n_trials)
    
    for t in range(T):
        # Calculate epsilon for this step based on schedule S
        # Schedule: linearly decays to 0 at S.
        # epsilon_t = epsilon_0 * (1 - t/S)
        # We clamp it at 0 if t >= S.
        if t < S:
            eps_t = epsilon_0 * (1.0 - t / S)
        else:
            eps_t = 0.0
        
        # Vectorized epsilon-greedy decision
        random_vals = rng.random(n_trials)
        explore_indices = random_vals < eps_t
        exploit_indices = ~explore_indices
        
        actions = np.zeros(n_trials, dtype=int)
        
        # Exploration: choose random arm
        actions[explore_indices] = rng.integers(0, n_arms, size=np.sum(explore_indices))
        
        # Exploitation: choose best arm based on current estimates.
        # IMPORTANT: If Q-values tie (true at initialization since Q=[0,0]),
        # np.argmax would always pick arm 0. To "randomly initialize" behavior
        # (without forced one-pull-per-arm), we break ties randomly.
        if np.any(exploit_indices):
            q_exploit = q_estimates[exploit_indices]
            exploit_actions = np.argmax(q_exploit, axis=1)
            if n_arms == 2:
                ties = q_exploit[:, 0] == q_exploit[:, 1]
                if np.any(ties):
                    exploit_actions[ties] = rng.integers(0, 2, size=int(np.sum(ties)))
            actions[exploit_indices] = exploit_actions
        
        # Get rewards
        # Bernoulli rewards based on chosen arm
        # means[actions] gives the prob of 1 for each trial
        probs = means[actions]
        rewards = (rng.random(n_trials) < probs).astype(float)
        
        # Update stats
        total_rewards += rewards
        
        # Update Q-estimates
        # We need to update only the chosen arms
        # q_new = q_old + (r - q_old) / (n + 1)
        
        # Advanced indexing to update specific arms for specific trials
        # This is a bit tricky in pure numpy without loops, but doable with linear indices or similar.
        # Let's use a loop over arms for the update step to keep it readable and correct.
        
        for arm in range(n_arms):
            mask = (actions == arm)
            if np.any(mask):
                counts[mask, arm] += 1
                # Standard incremental update
                # q_estimates[mask, arm] += (rewards[mask] - q_estimates[mask, arm]) / counts[mask, arm]
                
                # Alternatively, track sums and divide.
                values[mask, arm] += rewards[mask]
                q_estimates[mask, arm] = values[mask, arm] / counts[mask, arm]

    # Horizon-normalized return
    avg_return_per_trial = total_rewards / T
    return np.mean(avg_return_per_trial)

def main():
    print("Starting Experiment 1: Linear scaling of mismatch...")
    
    # Parameters
    mu_best = 0.8
    mu_worse = 0.2
    # Heuristic eps0 schedule (as requested): larger horizons receive *smaller* eps0.
    # Start high at S=10 and decrease linearly until S=200.
    eps0_at_Smin = 0.4
    eps0_span = 0.01  # total drop from S_min to S_max
    
    # We want to plot Delta(T, T') vs |T - T'| for a fixed T.
    # Let's pick a fixed T.
    fixed_T = 100

    # Replications for confidence intervals
    n_repeats = 20
    seed_base = 123
    
    # Range of T' (S values)
    # We want |T - T'| to vary.
    # Let's vary S from 10 to 200.
    S_values = np.arange(10, 201, 10)

    S_min = float(np.min(S_values))
    S_max = float(np.max(S_values))

    eps0_min = float(np.clip(eps0_at_Smin, 0.0, 1.0))
    eps0_max = float(np.clip(eps0_min - eps0_span, 0.0, 1.0))

    def eps0_for_S(S: int) -> float:
        # Linear ramp from eps0_min at S_min DOWN to eps0_max at S_max
        if S_max <= S_min:
            return float(np.clip(eps0_min, 0.0, 1.0))
        frac = (float(S) - S_min) / (S_max - S_min)
        return float(np.clip(eps0_min + frac * (eps0_max - eps0_min), 0.0, 1.0))

    print(
        f"Heuristic eps0(S) ramp: eps0_min={eps0_min:.3f} at S={int(S_min)}, "
        f"eps0_max={eps0_max:.3f} at S={int(S_max)} (so eps0 decreases with S; eps0(T={fixed_T})={eps0_for_S(int(fixed_T)):.3f})"
    )
    
    deltas = []
    abs_diffs = []
    
    print(f"Fixed Horizon T = {fixed_T}")
    print(f"Varying Design Horizon S in {S_values}")
    
    # Run repeated evaluations so we can plot confidence intervals.
    # We compute baseline per repeat and then compute Δ per repeat for each S.
    n_S = len(S_values)
    deltas_mat = np.zeros((n_repeats, n_S), dtype=float)
    returns_mat = np.zeros((n_repeats, n_S), dtype=float)
    baseline_returns = np.zeros(n_repeats, dtype=float)

    def _seed(repeat_idx: int, tag: int) -> int:
        # Deterministic but well-separated seeds across repeats and per-S calls.
        return int(seed_base + repeat_idx * 10_000 + tag)

    for r in range(n_repeats):
        eps0_baseline = eps0_for_S(int(fixed_T))
        baseline_r = run_bandit_experiment(
            fixed_T,
            fixed_T,
            mu_best,
            mu_worse,
            eps0_baseline,
            seed=_seed(r, 0),
        )
        baseline_returns[r] = baseline_r
        for j, S in enumerate(S_values):
            if int(S) == int(fixed_T):
                deltas_mat[r, j] = 0.0
                returns_mat[r, j] = baseline_r
                continue
            eps0_S = eps0_for_S(int(S))
            actual_r = run_bandit_experiment(
                fixed_T,
                int(S),
                mu_best,
                mu_worse,
                eps0_S,
                seed=_seed(r, 1 + j),
            )
            returns_mat[r, j] = actual_r
            deltas_mat[r, j] = baseline_r - actual_r

    baseline_mean = float(np.mean(baseline_returns))
    baseline_std = float(np.std(baseline_returns, ddof=1)) if n_repeats > 1 else 0.0
    baseline_stderr = baseline_std / np.sqrt(n_repeats) if n_repeats > 1 else 0.0
    print(
        f"Baseline Return (S=T={fixed_T}, eps0={eps0_for_S(int(fixed_T)):.3f}) over {n_repeats} runs: "
        f"mean={baseline_mean:.4f}, std={baseline_std:.4f}, stderr={baseline_stderr:.4f}"
    )

    # Verbose per-S summary lines in the exact format you requested.
    for j, S in enumerate(S_values):
        mismatch = abs(fixed_T - int(S)) / float(fixed_T)
        abs_diffs.append(mismatch)
        deltas.append(0.0)  # placeholder

        r_samples = returns_mat[:, j]
        d_samples = deltas_mat[:, j]
        r_mean = float(np.mean(r_samples))
        d_mean = float(np.mean(d_samples))
        print(f"S={int(S)}, |T-S|/T={mismatch:.3f}, Return={r_mean:.4f}, Delta={d_mean:.4f}")

    # Plotting (modern + colorful)
    # Use a modern Matplotlib style if available.
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except Exception:
        try:
            plt.style.use('seaborn-whitegrid')
        except Exception:
            pass

    fig, ax = plt.subplots(figsize=(9, 6), dpi=180)

    abs_diffs_arr = np.asarray(abs_diffs, dtype=float)

    # Colors
    cmap = plt.get_cmap('tab10')
    color_neg = cmap(3)  # red-ish
    color_pos = cmap(0)  # blue-ish
    color_zero = (0.4, 0.4, 0.4, 1.0)

    # Summarize by side (S<T vs S>T) at each mismatch level so x has no duplicates.
    # 95% CI via normal approximation: mean ± 1.96 * stderr
    z95 = 1.96
    S_arr = np.asarray(S_values, dtype=int)
    side_arr = np.sign(S_arr - int(fixed_T)).astype(int)  # -1,0,+1
    uniq_x = np.unique(abs_diffs_arr)
    uniq_x = np.sort(uniq_x)

    pos_x = []
    pos_mean = []
    pos_ci = []

    neg_x = []
    neg_mean = []
    neg_ci = []

    for x in uniq_x:
        idxs = np.where(abs_diffs_arr == x)[0]
        # Note: by construction there is one S on each side per x (except x==0)
        idx_pos = idxs[side_arr[idxs] > 0]
        idx_neg = idxs[side_arr[idxs] < 0]

        if idx_pos.size:
            samples = deltas_mat[:, int(idx_pos[0])]
            m = float(np.mean(samples))
            s = float(np.std(samples, ddof=1)) if n_repeats > 1 else 0.0
            se = s / np.sqrt(n_repeats) if n_repeats > 1 else 0.0
            pos_x.append(float(x))
            pos_mean.append(m)
            pos_ci.append(z95 * se)

        if idx_neg.size:
            samples = deltas_mat[:, int(idx_neg[0])]
            m = float(np.mean(samples))
            s = float(np.std(samples, ddof=1)) if n_repeats > 1 else 0.0
            se = s / np.sqrt(n_repeats) if n_repeats > 1 else 0.0
            neg_x.append(float(x))
            neg_mean.append(m)
            neg_ci.append(z95 * se)

    pos_x = np.asarray(pos_x, dtype=float)
    pos_mean = np.asarray(pos_mean, dtype=float)
    pos_ci = np.asarray(pos_ci, dtype=float)
    neg_x = np.asarray(neg_x, dtype=float)
    neg_mean = np.asarray(neg_mean, dtype=float)
    neg_ci = np.asarray(neg_ci, dtype=float)

    # Curves + confidence bands
    ax.fill_between(pos_x, pos_mean - pos_ci, pos_mean + pos_ci, color=color_pos, alpha=0.18, linewidth=0)
    ax.plot(pos_x, pos_mean, color=color_pos, linewidth=2.6, marker='o', markersize=5.5,
            markeredgecolor='white', markeredgewidth=0.8, label=f"S > T (mean ± 95% CI), n={n_repeats}")

    ax.fill_between(neg_x, neg_mean - neg_ci, neg_mean + neg_ci, color=color_neg, alpha=0.18, linewidth=0)
    ax.plot(neg_x, neg_mean, color=color_neg, linewidth=2.6, marker='o', markersize=5.5,
            markeredgecolor='white', markeredgewidth=0.8, label=f"S < T (mean ± 95% CI), n={n_repeats}")

    # Explicitly show the anchor point at mismatch 0
    ax.scatter([0.0], [0.0], s=70, color=color_zero, edgecolor='white', linewidth=0.8, zorder=5, label='S = T')

    # Reference line at 0 loss
    ax.axhline(0.0, color=(0, 0, 0, 0.35), linewidth=1.2)

    ax.set_title(
        f"Performance Loss vs Horizon Mismatch (Fixed T={fixed_T}, {n_repeats} runs; eps0 {eps0_min:.2f}→{eps0_max:.2f} as S increases)",
        pad=12,
        fontsize=14,
        weight='bold',
    )
    ax.set_xlabel("Normalized mismatch |T − T'| / T", fontsize=12)
    ax.set_ylabel("Performance loss ΔV(T, T')", fontsize=12)

    # Cleaner axes (modern look)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, framealpha=0.92, fontsize=10)

    ax.set_xlim(0.0, max(abs_diffs_arr) if abs_diffs_arr.size else 1.0)
    
    output_path = os.path.join(os.path.dirname(__file__), 'experiment_1_plot.png')
    fig.tight_layout()
    fig.savefig(output_path)
    print(f"Plot saved to {output_path}")
    # plt.show() # Commented out for headless environments

if __name__ == "__main__":
    main()
