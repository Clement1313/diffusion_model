import torch


def gen_noise(B):
    return torch.randn(B, 1, 16, 16)


def sampling(model, B, alpha_t, alpha_barre_t, beta_t):
    sigma_t = torch.sqrt(beta_t)
    T = len(beta_t)
    assert T == len(alpha_t) and T == len(alpha_barre_t)
    x_t = gen_noise(B)
    model.eval()
    with torch.no_grad():
        for t in range(T - 1, -1, -1):
            z = gen_noise(B) if t > 0 else 0
            step = torch.full((B,), t, dtype=torch.long)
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
