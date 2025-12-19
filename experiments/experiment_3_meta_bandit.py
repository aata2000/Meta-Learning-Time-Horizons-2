import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
import os

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def run_experiment_3(n_train_tasks_list, d=5, m_steps=20, epsilon=0.2, n_test_tasks=1000, n_seeds=5):
    """
    Runs the meta-bandit experiment.
    
    Args:
        n_train_tasks_list: List of number of training tasks to try (the 'n' in the plot).
        d: Dimension of context vector.
        m_steps: Number of interaction steps per training task.
        epsilon: Exploration rate during training.
        n_test_tasks: Number of tasks for evaluation.
        n_seeds: Number of independent runs to average over.
    """
    
    # Store results
    avg_deltas = []
    std_deltas = []
    
    print(f"Starting Experiment 3: Meta-bandit learning rate...")
    print(f"Dimension d={d}, Steps per task m={m_steps}, Test tasks={n_test_tasks}")
    
    for n_train in n_train_tasks_list:
        print(f"Running for n={n_train} training tasks...")
        seed_deltas = []
        
        for seed in range(n_seeds):
            np.random.seed(seed + n_train * 100) # Ensure different seeds for different n
            
            # 1. Define Global Parameters theta* for 2 arms
            # Randomly initialized
            theta_star = np.random.randn(2, d)
            
            # 2. Generate Training Data
            # We collect datasets for Arm 0 and Arm 1 separately
            X_0, y_0 = [], []
            X_1, y_1 = [], []
            
            for _ in range(n_train):
                # Task context
                x_task = np.random.randn(d)
                
                # True means for this task
                # mu(a) = sigmoid(theta_a . x)
                mus = sigmoid(np.dot(theta_star, x_task))
                
                # Run epsilon-greedy for m steps
                for _ in range(m_steps):
                    if np.random.rand() < epsilon:
                        action = np.random.randint(0, 2)
                    else:
                        # During training, we don't have a trained model yet!
                        # The prompt says: "Run epsilon-greedy... Collect approximate mu_hat".
                        # But what policy does it use? 
                        # Usually in meta-learning, you might use a prior or just pure exploration if you know nothing.
                        # Or you update online.
                        # The prompt implies "per-task exploration".
                        # If we treat each task as a fresh bandit, we can maintain a local estimate.
                        # But for m=20, local estimates are noisy.
                        # Let's use a simple local sample average agent.
                        # Or even simpler: just random exploration? 
                        # "Run epsilon-greedy with per-task exploration rate epsilon"
                        # This implies we track local Q-values.
                        pass
                
                # Let's implement the local epsilon-greedy agent
                local_counts = np.zeros(2)
                local_values = np.zeros(2) # Sum of rewards
                
                for _ in range(m_steps):
                    # Decision
                    if np.random.rand() < epsilon:
                        action = np.random.randint(0, 2)
                    else:
                        # Greedy w.r.t local estimates
                        # Handle zeros
                        q_est = np.divide(local_values, local_counts, out=np.zeros(2), where=local_counts!=0)
                        # Tie-breaking
                        if q_est[0] == q_est[1]:
                            action = np.random.randint(0, 2)
                        else:
                            action = np.argmax(q_est)
                    
                    # Reward
                    reward = 1 if np.random.rand() < mus[action] else 0
                    
                    # Update local stats
                    local_counts[action] += 1
                    local_values[action] += reward
                    
                    # Store data for meta-learner
                    # The meta-learner learns from (context, action, reward)
                    if action == 0:
                        X_0.append(x_task)
                        y_0.append(reward)
                    else:
                        X_1.append(x_task)
                        y_1.append(reward)

            # 3. Train Meta-Learner (Logistic Regression)
            # We train one model per arm to predict reward prob from context
            models = []
            for arm in [0, 1]:
                X_data = X_0 if arm == 0 else X_1
                y_data = y_0 if arm == 0 else y_1
                
                if len(y_data) < 2 or sum(y_data) == 0 or sum(y_data) == len(y_data):
                    # Not enough data or only one class - fallback to random/prior
                    # We can just use a dummy model that predicts 0.5 or the mean
                    # For simplicity, let's just fit with what we have, sklearn handles single class by warning usually
                    # But to be safe, let's create a "dummy" model object if needed or just handle exception
                    # Better: Add some dummy prior data (regularization)
                    # Or just use sklearn with C=1.0 (L2 regularization)
                    pass
                
                clf = LogisticRegression(solver='lbfgs', C=1.0, max_iter=1000)
                
                # Handle edge cases with empty data
                if len(X_data) == 0:
                    # No data for this arm
                    # Create a dummy model that predicts 0.5
                    # We can simulate this by fitting on dummy data
                    clf.fit(np.random.randn(2, d), [0, 1]) 
                    # But coefficients will be random. 
                    # Ideally we want 0 coefficients (0.5 prob).
                    clf.coef_ = np.zeros((1, d))
                    clf.intercept_ = np.zeros(1)
                else:
                    # Check for single class
                    if len(set(y_data)) == 1:
                        # Sklearn can't handle single class well in `predict_proba` sometimes without complaining or weirdness
                        # We force it by adding two dummy samples
                        X_aug = np.vstack([X_data, np.zeros((2, d))])
                        y_aug = np.concatenate([y_data, [0, 1]])
                        clf.fit(X_aug, y_aug)
                    else:
                        clf.fit(X_data, y_data)
                
                models.append(clf)

            # 4. Evaluation on Held-out Tasks
            # Generate test tasks
            test_contexts = np.random.randn(n_test_tasks, d)
            
            # True values
            # Shape (n_test, 2)
            true_logits = np.dot(test_contexts, theta_star.T)
            true_mus = sigmoid(true_logits)
            optimal_vals = np.max(true_mus, axis=1)
            
            # Meta-policy values
            # Predict with trained models
            pred_mus = np.zeros((n_test_tasks, 2))
            for arm in [0, 1]:
                # predict_proba returns [prob_0, prob_1]
                # We want prob_1
                probs = models[arm].predict_proba(test_contexts)[:, 1]
                pred_mus[:, arm] = probs
            
            # Meta-policy chooses arm with highest predicted mu
            chosen_arms = np.argmax(pred_mus, axis=1)
            
            # The value of the meta-policy is the TRUE mean of the chosen arm
            # (We care about the expected reward we get, which is the true mean)
            meta_vals = true_mus[np.arange(n_test_tasks), chosen_arms]
            
            # Gap
            gaps = optimal_vals - meta_vals
            avg_gap = np.mean(gaps)
            seed_deltas.append(avg_gap)
        
        avg_deltas.append(np.mean(seed_deltas))
        std_deltas.append(np.std(seed_deltas))
        print(f"  Delta(n={n_train}) = {avg_deltas[-1]:.5f}")

    # Plotting
    plt.figure(figsize=(8, 6))
    
    # Log-Log Plot
    plt.loglog(n_train_tasks_list, avg_deltas, 'o-', label='Simulation Delta(n)')
    
    # Reference line for O(n^-0.5)
    # We anchor it to the first point
    ref_x = np.array(n_train_tasks_list)
    ref_y = avg_deltas[0] * (ref_x[0] / ref_x)**0.5
    plt.loglog(ref_x, ref_y, 'k--', label='O(n^{-1/2}) Reference')
    
    plt.xlabel('Number of Training Tasks (n)')
    plt.ylabel('Meta-Value Gap δ(n)')
    plt.title('Meta-Learning Convergence Rate')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.3)
    
    output_path = os.path.join(os.path.dirname(__file__), 'experiment_3_plot.png')
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    # n values to test: detailed grid (logarithmic and linear)
    n_values = (
        [2, 3, 4, 5, 6, 7, 8, 9] +
        list(range(10, 51, 2)) +
        list(range(55, 101, 5)) +
        list(range(110, 201, 10)) +
        list(range(220, 501, 20)) +
        list(range(550, 1001, 50)) +
        list(range(1100, 3001, 100))
    )
    run_experiment_3(n_values)
