import torch

def check_optimality():
    theta_star = torch.tensor([[0.6, 0.25], [0.55, -0.25]])
    
    # Check T from 1 to 2000
    T_values = torch.linspace(1, 2000, 2000)
    logT = torch.log(T_values)
    ones = torch.ones_like(logT)
    X = torch.stack([ones, logT], dim=-1)
    
    logits = X @ theta_star.t()
    mu = torch.sigmoid(logits)
    
    # Check if Arm 0 is always better than Arm 1
    diff = mu[:, 0] - mu[:, 1]
    min_diff = diff.min().item()
    max_diff = diff.max().item()
    
    print(f"Min difference (Arm0 - Arm1): {min_diff}")
    print(f"Max difference (Arm0 - Arm1): {max_diff}")
    
    if min_diff > 0:
        print("Arm 0 is strictly optimal for all T in [1, 2000].")
    else:
        print("Optimal arm changes.")

if __name__ == "__main__":
    check_optimality()
