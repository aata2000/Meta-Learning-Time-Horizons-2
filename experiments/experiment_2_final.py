import numpy as np
import matplotlib.pyplot as plt
import os
import argparse

def run_bandit_experiment(T, S=None, fixed_epsilon=None, mu_best=0.8, mu_worse=0.2, epsilon_0=0.2, n_trials=100000):
    """
    Runs the bandit experiment with high precision.
    """
    means = np.array([mu_best, mu_worse])
    n_arms = 2
    
    counts = np.zeros((n_trials, n_arms))
    values = np.zeros((n_trials, n_arms))
    q_estimates = np.zeros((n_trials, n_arms))
    total_rewards = np.zeros(n_trials)
    
    for t in range(T):
        if fixed_epsilon is not None:
            eps_t = fixed_epsilon
        elif S is not None:
            if t < S:
                eps_t = epsilon_0 * (1.0 - t / S)
            else:
                eps_t = 0.0
        else:
            raise ValueError("Must provide either S or fixed_epsilon")
        
        random_vals = np.random.rand(n_trials)
        explore_indices = random_vals < eps_t
        exploit_indices = ~explore_indices
        
        actions = np.zeros(n_trials, dtype=int)
        actions[explore_indices] = np.random.randint(0, n_arms, size=np.sum(explore_indices))
        actions[exploit_indices] = np.argmax(q_estimates[exploit_indices], axis=1)
        
        probs = means[actions]
        rewards = (np.random.rand(n_trials) < probs).astype(float)
        
        total_rewards += rewards
        
        for arm in range(n_arms):
            mask = (actions == arm)
            if np.any(mask):
                counts[mask, arm] += 1
                values[mask, arm] += rewards[mask]
                q_estimates[mask, arm] = values[mask, arm] / counts[mask, arm]

    return np.mean(total_rewards / T)

def main():
    print("Starting Experiment 2 (High Precision)...")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--n-trials",
        type=int,
        default=100000,
        help="Number of Monte Carlo trials (higher = smoother, slower).",
    )
    parser.add_argument(
        "--out-file",
        type=str,
        default="",
        help="Optional output PNG path. Defaults to experiments/experiment_2_plot.png",
    )
    args = parser.parse_args()

    np.random.seed(int(args.seed))

    mu_best = 0.8
    mu_worse = 0.2
    epsilon_0 = 0.2
    
    T_values = np.array([50, 100, 200, 300, 400, 500, 750, 1000])
    inv_T_values = 1.0 / T_values
    gaps = []
    
    print(f"{'T':<10} | {'1/T':<10} | {'J_tuned':<10} | {'J_stat':<10} | {'Gap':<10}")
    
    for T in T_values:
        J_tuned = run_bandit_experiment(
            T,
            S=T,
            mu_best=mu_best,
            mu_worse=mu_worse,
            epsilon_0=epsilon_0,
            n_trials=int(args.n_trials),
        )
        J_stat = run_bandit_experiment(
            T,
            fixed_epsilon=epsilon_0 / 2,
            mu_best=mu_best,
            mu_worse=mu_worse,
            epsilon_0=epsilon_0,
            n_trials=int(args.n_trials),
        )
        gap = J_tuned - J_stat
        gaps.append(gap)
        print(f"{T:<10} | {1/T:<10.4f} | {J_tuned:<10.4f} | {J_stat:<10.4f} | {gap:<10.6f}")

    plt.figure(figsize=(10, 6))
    plt.scatter(inv_T_values, gaps, color='purple')
    
    z = np.polyfit(inv_T_values, gaps, 1)
    p = np.poly1d(z)
    plt.plot(inv_T_values, p(inv_T_values), 'r--', label=f'Fit: y={z[0]:.4f}x + {z[1]:.4f}')
    
    plt.title('Suboptimality Gap vs 1/T')
    plt.xlabel('1/T')
    plt.ylabel('Gap (Tuned - Stationary)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(left=0)
    
    output_path = (
        str(args.out_file).strip()
        or os.path.join(os.path.dirname(__file__), 'experiment_2_plot.png')
    )
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    main()
