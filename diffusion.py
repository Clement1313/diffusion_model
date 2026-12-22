import numpy as np
import torch


def compute_beta(T, mode="linear", beta_start=1e-4, beta_end=0.02):
    if mode == "linear":
        beta_t = np.linspace(beta_start, beta_end, num=T, dtype=np.float32)
        # assert np.all(beta_t < 1) and np.all(beta_t > 0) 
        return beta_t
    else:
        raise NotImplementedError

def compute_alpha(beta_t):
    alpha =  1 - beta_t
    # assert abs(alpha[0] - 1) < 1e-3 # close to 1
    return alpha


def compute_alpha_barre(alpha_t):
    alpha_barre = np.cumprod(alpha_t)
    # assert abs(alpha_barre[-1] - 1) < 0.1 # close to 0
    return alpha_barre


def schedule(T, mode="linear", s=0.008, beta_start=1e-4, beta_end=0.02):
    if mode == "linear":
        beta_t = compute_beta(T, mode, beta_start, beta_end)
        alpha_t = compute_alpha(beta_t)
        alpha_barre = compute_alpha_barre(alpha_t)
        return beta_t, alpha_t, alpha_barre
    elif mode == "cos":
        t = np.linspace(0, T, num=T+1)
        f = lambda t : np.cos(((t / T) + s) / (1 + s) * np.pi/2) ** 2
        alpha_barre = f(t) / f(0)
        alpha_barre_current = alpha_barre[1:]
        alpha_barre_prev = alpha_barre[:-1]
        beta_t = np.clip(1 - alpha_barre_current / alpha_barre_prev, 0, 0.999)
        alpha_t = compute_alpha(beta_t)
        alpha_barre = compute_alpha_barre(alpha_t)
        return np.astype(beta_t, np.float32), np.astype(alpha_t, np.float32), np.astype(alpha_barre, np.float32)
    else: raise NotImplementedError

def q_sample(x_0, t, eps, alpha_barre):
    """
    compute x_t = √ᾱ_t · x0 + √(1 − ᾱ_t) · ε
    x_0, eps, t: tensor pytorch
    """
    alpha_barre_t = alpha_barre[t]
    alpha_barre_t = alpha_barre_t.reshape((alpha_barre_t.shape[0], 1, 1, 1))
    x_t = torch.sqrt(alpha_barre_t) * x_0 + torch.sqrt(1 - alpha_barre_t) * eps
    return x_t
