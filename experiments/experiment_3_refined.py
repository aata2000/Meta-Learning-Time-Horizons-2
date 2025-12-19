import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
import os

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def run_experiment_3_refined(n_train_tasks_list, d=5, m_steps=20, epsilon=0.2, n_test_tasks=1000, n_seeds=5):
    """
    Runs the meta-bandit experiment tracking both Value Gap and Parameter Error.
    """
    avg_deltas = []
    avg_param_errors = []
    
    print(f"Starting Experiment 3 (Refined)...")
    
    for n_train in n_train_tasks_list:
        print(f"Running for n={n_train}...")
        seed_deltas = []
        seed_param_errors = []
        
        for seed in range(n_seeds):
            np.random.seed(seed + n_train * 100)
            
            # True parameters
            theta_star = np.random.randn(2, d)
            
            # Data collection
            X_data = [ [], [] ] # List of lists for Arm 0 and Arm 1
            y_data = [ [], [] ]
            
            for _ in range(n_train):
                x_task = np.random.randn(d)
                mus = sigmoid(np.dot(theta_star, x_task))
                
                # Simple epsilon-greedy data collection
                for _ in range(m_steps):
                    if np.random.rand() < epsilon:
                        action = np.random.randint(0, 2)
                    else:
                        # Random policy for data collection is fine/better for coverage
                        # But let's stick to epsilon-greedy with random tie breaking
                        action = np.random.randint(0, 2) 
                    
                    reward = 1 if np.random.rand() < mus[action] else 0
                    X_data[action].append(x_task)
                    y_data[action].append(reward)

            # Train Meta-Learner
            models = []
            estimated_thetas = np.zeros((2, d))
            
            for arm in [0, 1]:
                X = np.array(X_data[arm])
                y = np.array(y_data[arm])
                
                # Use large C (small regularization) and no intercept to match data gen
                clf = LogisticRegression(solver='lbfgs', C=1e5, fit_intercept=False, max_iter=2000)
                
                if len(X) > 10 and len(np.unique(y)) > 1:
                    clf.fit(X, y)
                    estimated_thetas[arm] = clf.coef_.flatten()
                else:
                    # Fallback if not enough data
                    estimated_thetas[arm] = np.zeros(d)
                
                models.append(clf)

            # 1. Compute Parameter Error (L2 norm)
            # Average error across the two arms
            param_error = np.mean([np.linalg.norm(estimated_thetas[arm] - theta_star[arm]) for arm in [0,1]])
            seed_param_errors.append(param_error)

            # 2. Compute Value Gap
            test_contexts = np.random.randn(n_test_tasks, d)
            true_logits = np.dot(test_contexts, theta_star.T)
            true_mus = sigmoid(true_logits)
            optimal_vals = np.max(true_mus, axis=1)
            
            # Predict using estimated theta directly to be consistent
            pred_logits = np.dot(test_contexts, estimated_thetas.T)
            pred_mus = sigmoid(pred_logits)
            chosen_arms = np.argmax(pred_mus, axis=1)
            
            meta_vals = true_mus[np.arange(n_test_tasks), chosen_arms]
            seed_deltas.append(np.mean(optimal_vals - meta_vals))
        
        avg_deltas.append(np.mean(seed_deltas))
        avg_param_errors.append(np.mean(seed_param_errors))
        print(f"  Gap={avg_deltas[-1]:.5f}, ParamError={avg_param_errors[-1]:.5f}")

    # Plotting
    plt.figure(figsize=(10, 6))
    
    # Plot Parameter Error
    plt.loglog(n_train_tasks_list, avg_param_errors, 'b-o', label='Parameter Error ||θ - θ*||')
    
    # Reference O(n^-0.5) for Parameter Error
    ref_x = np.array(n_train_tasks_list)
    ref_y_param = avg_param_errors[0] * (ref_x[0] / ref_x)**0.5
    plt.loglog(ref_x, ref_y_param, 'b--', alpha=0.5, label='O(n^{-1/2}) Reference')

    # Plot Value Gap
    plt.loglog(n_train_tasks_list, avg_deltas, 'r-s', label='Value Gap δ(n)')
    
    plt.xlabel('Number of Training Tasks (n)')
    plt.ylabel('Error / Gap')
    plt.title('Convergence of Meta-Bandit: Parameters vs Value')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.3)
    
    output_path = os.path.join(os.path.dirname(__file__), 'experiment_3_refined_plot.png')
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    n_values = (
        [2, 3, 4, 5, 6, 7, 8, 9] +
        list(range(10, 51, 2)) +
        list(range(55, 101, 5)) +
        list(range(110, 201, 10)) +
        list(range(220, 501, 20)) +
        list(range(550, 1001, 50)) +
        list(range(1100, 3001, 100))
    )
    run_experiment_3_refined(n_values)
