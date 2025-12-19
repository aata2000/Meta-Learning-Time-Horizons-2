import torch

def check_max_reward():
    theta_star = torch.tensor([[0.8, -0.1], [0.2, 0.1]])
    
    # Check T from 1 to 2000
    T_values = torch.linspace(1, 2000, 2000)
    logT = torch.log(T_values)
    ones = torch.ones_like(logT)
    X = torch.stack([ones, logT], dim=-1)
    
    logits = X @ theta_star.t()
    mu = torch.sigmoid(logits)
    
    # Optimal reward per horizon
    max_mu = mu.max(dim=1).values
    mean_max_mu = max_mu.mean().item()
    
    print(f"Average Optimal Reward (Theoretical Max): {mean_max_mu:.4f}")

if __name__ == "__main__":
    check_max_reward()
