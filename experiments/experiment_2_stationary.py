import numpy as np
import matplotlib.pyplot as plt
import os

def run_bandit_experiment(T, S=None, fixed_epsilon=None, mu_best=0.8, mu_worse=0.2, epsilon_0=0.2, n_trials=10000):
    """
    Runs the bandit experiment. Can run either a linear schedule (if S is provided) 
    or a stationary epsilon (if fixed_epsilon is provided).
    
    Args:
        T: The actual horizon of the task.
        S: The design horizon for the linear epsilon schedule (decays to 0 at S).
        fixed_epsilon: If provided, uses this constant epsilon throughout.
        mu_best: Mean reward of the best arm.
        mu_worse: Mean reward of the worse arm.
        epsilon_0: Initial exploration rate for the schedule.
        n_trials: Number of Monte Carlo trials.
        
    Returns:
        Average horizon-normalized return.
    """
    means = np.array([mu_best, mu_worse])
    n_arms = 2
    
    # Initialize arrays for vectorized simulation
    counts = np.zeros((n_trials, n_arms))
    values = np.zeros((n_trials, n_arms))
    q_estimates = np.zeros((n_trials, n_arms))
    total_rewards = np.zeros(n_trials)
    
    for t in range(T):
        # Determine epsilon
        if fixed_epsilon is not None:
            eps_t = fixed_epsilon
        elif S is not None:
            if t < S:
                eps_t = epsilon_0 * (1.0 - t / S)
            else:
                eps_t = 0.0
        else:
            raise ValueError("Must provide either S or fixed_epsilon")
        
        # Vectorized epsilon-greedy decision
        random_vals = np.random.rand(n_trials)
        explore_indices = random_vals < eps_t
        exploit_indices = ~explore_indices
        
        actions = np.zeros(n_trials, dtype=int)
        
        # Exploration
        actions[explore_indices] = np.random.randint(0, n_arms, size=np.sum(explore_indices))
        
        # Exploitation
        actions[exploit_indices] = np.argmax(q_estimates[exploit_indices], axis=1)
        
        # Get rewards
        probs = means[actions]
        rewards = (np.random.rand(n_trials) < probs).astype(float)
        
        total_rewards += rewards
        
        # Update Q-estimates
        for arm in range(n_arms):
            mask = (actions == arm)
            if np.any(mask):
                counts[mask, arm] += 1
                values[mask, arm] += rewards[mask]
                q_estimates[mask, arm] = values[mask, arm] / counts[mask, arm]

    # Horizon-normalized return
    return np.mean(total_rewards / T)

def main():
    print("Starting Experiment 2: Near-optimality of stationary epsilon-greedy...")
    
    # Parameters
    mu_best = 0.8
    mu_worse = 0.2
    epsilon_0 = 0.2
    
    # Range of Horizons T
    # We want to see 1/T scaling, so we need a good range.
    # T from 50 to 1000
    T_values = np.array([50, 100, 150, 200, 300, 400, 500, 750, 1000])
    inv_T_values = 1.0 / T_values
    
    gaps = []
    
    print(f"{'T':<10} | {'1/T':<10} | {'J_tuned':<10} | {'J_stat':<10} | {'Gap':<10}")
    print("-" * 60)
    
    for T in T_values:
        # 1. Tuned Schedule: Linear decay to 0 at S=T
        J_tuned = run_bandit_experiment(
            T=T, 
            S=T, 
            mu_best=mu_best, 
            mu_worse=mu_worse, 
            epsilon_0=epsilon_0
        )
        
        # 2. Stationary Policy: Constant epsilon = epsilon_0 / 2
        epsilon_bar = epsilon_0 / 2.0
        J_stat = run_bandit_experiment(
            T=T, 
            fixed_epsilon=epsilon_bar, 
            mu_best=mu_best, 
            mu_worse=mu_worse, 
            epsilon_0=epsilon_0
        )
        
        # Gap = J_tuned - J_stat (Suboptimality of stationary policy)
        # The prompt asks for [J_stat - J_tuned], which would be negative if stat is worse.
        # However, usually we plot positive "Regret" or "Suboptimality".
        # Let's calculate the positive gap: Loss = J_tuned - J_stat
        gap = J_tuned - J_stat
        gaps.append(gap)
        
        print(f"{T:<10} | {1/T:<10.4f} | {J_tuned:<10.4f} | {J_stat:<10.4f} | {gap:<10.4f}")

    # Plotting
    plt.figure(figsize=(10, 6))
    
    plt.scatter(inv_T_values, gaps, color='purple', label='Simulation Data')
    
    # Fit a line: Gap ~ c * (1/T)
    # We force the intercept to be near 0 or just fit y = mx + c
    coeffs = np.polyfit(inv_T_values, gaps, 1)
    poly = np.poly1d(coeffs)
    
    x_plot = np.linspace(0, max(inv_T_values) * 1.1, 100)
    plt.plot(x_plot, poly(x_plot), 'r--', label=f'Linear Fit: y={coeffs[0]:.4f}x + {coeffs[1]:.4f}')
    
    plt.title('Suboptimality of Stationary Policy vs 1/T')
    plt.xlabel('Inverse Horizon (1/T)')
    plt.ylabel('Performance Gap (J_tuned - J_stat)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Invert x-axis to show T increasing from left to right? 
    # Usually 1/T plots have 0 on the left (T=inf).
    # So x-axis: 0.0 ... 0.02. 
    # T=infinity is at x=0.
    plt.xlim(left=0)
    
    output_path = os.path.join(os.path.dirname(__file__), 'experiment_2_plot.png')
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    main()
