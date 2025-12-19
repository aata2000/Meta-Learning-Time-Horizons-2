import numpy as np
import matplotlib.pyplot as plt
import os

def run_bandit_experiment(T, S, mu_best=0.8, mu_worse=0.2, epsilon_0=0.2, n_trials=20000):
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
        random_vals = np.random.rand(n_trials)
        explore_indices = random_vals < eps_t
        exploit_indices = ~explore_indices
        
        actions = np.zeros(n_trials, dtype=int)
        
        # Exploration: choose random arm
        actions[explore_indices] = np.random.randint(0, n_arms, size=np.sum(explore_indices))
        
        # Exploitation: choose best arm based on current estimates
        # Break ties randomly? Or just argmax (usually first index). 
        # For 2 arms, simple logic.
        # If q0 > q1 -> 0, else 1.
        # If equal, we can default to 0 or random. Let's default to argmax (stable).
        # To be more robust, let's handle ties by adding tiny noise or random choice.
        # But standard np.argmax takes the first one.
        # Let's just use np.argmax for simplicity as variance is low.
        actions[exploit_indices] = np.argmax(q_estimates[exploit_indices], axis=1)
        
        # Get rewards
        # Bernoulli rewards based on chosen arm
        # means[actions] gives the prob of 1 for each trial
        probs = means[actions]
        rewards = (np.random.rand(n_trials) < probs).astype(float)
        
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
    epsilon_0 = 0.2
    
    # We want to plot Delta(T, T') vs |T - T'| for a fixed T.
    # Let's pick a fixed T.
    fixed_T = 100
    
    # Range of T' (S values)
    # We want |T - T'| to vary.
    # Let's vary S from 10 to 200.
    S_values = np.arange(10, 201, 10)
    
    deltas = []
    abs_diffs = []
    
    print(f"Fixed Horizon T = {fixed_T}")
    print(f"Varying Design Horizon S in {S_values}")
    
    # 1. Compute V_T(pi_T) - the baseline performance when tuned correctly
    # S = T
    baseline_return = run_bandit_experiment(fixed_T, fixed_T, mu_best, mu_worse, epsilon_0)
    print(f"Baseline Return (S=T={fixed_T}): {baseline_return:.4f}")
    
    for S in S_values:
        # Compute V_T(pi_S)
        actual_return = run_bandit_experiment(fixed_T, S, mu_best, mu_worse, epsilon_0)
        
        # Delta = V_T(pi_T) - V_T(pi_S)
        delta = baseline_return - actual_return
        
        mismatch = abs(fixed_T - S)
        
        deltas.append(delta)
        abs_diffs.append(mismatch)
        
        print(f"S={S}, |T-S|={mismatch}, Return={actual_return:.4f}, Delta={delta:.4f}")

    # Plotting
    plt.figure(figsize=(8, 6))
    plt.scatter(abs_diffs, deltas, color='blue', alpha=0.6, label='Simulation Data')
    
    # Fit a line to check linearity
    # We expect Delta ~ c * |T - S|
    # Let's fit a line through origin or just standard linear regression
    coeffs = np.polyfit(abs_diffs, deltas, 1)
    poly = np.poly1d(coeffs)
    
    x_plot = np.linspace(min(abs_diffs), max(abs_diffs), 100)
    plt.plot(x_plot, poly(x_plot), 'r--', label=f'Linear Fit: y={coeffs[0]:.4f}x + {coeffs[1]:.4f}')
    
    plt.title(f'Performance Loss vs Horizon Mismatch (Fixed T={fixed_T})')
    plt.xlabel('Horizon Mismatch |T - T\'|')
    plt.ylabel('Performance Loss ΔV(T, T\')')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    output_path = os.path.join(os.path.dirname(__file__), 'experiment_1_plot.png')
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")
    # plt.show() # Commented out for headless environments

if __name__ == "__main__":
    main()
