import torch


def gen_noise(B, device):
    return torch.randn(B, 1, 16, 16, device=device)


def sampling(model, B, alpha_t, alpha_barre_t, beta_t, device="cpu"):
    alpha_t = torch.from_numpy(alpha_t).to(device)
    alpha_barre_t = torch.from_numpy(alpha_barre_t).to(device)
    beta_t = torch.from_numpy(beta_t).to(device)

    sigma_t = torch.sqrt(beta_t)
    T = len(beta_t)
    assert T == len(alpha_t) and T == len(alpha_barre_t)
    x_t = gen_noise(B, device)
    model.eval()
    with torch.no_grad():
        for t in range(T - 1, -1, -1):
            z = gen_noise(B, device) if t > 0 else 0
            step = torch.full((B,), t, dtype=torch.long, device=device)
            noise_pred = model(x_t, step)
            x_t = (
                1
                / torch.sqrt(alpha_t[t])
                * (
                    x_t
                    - (1 - alpha_t[t]) / torch.sqrt(1 - alpha_barre_t[t]) * noise_pred
                )
                + sigma_t[t] * z
            )
    return x_t
