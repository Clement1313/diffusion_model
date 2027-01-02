import json

import torch
from torchvision.utils import save_image

from .config import Config
from .diffusion import schedule
from .unet import Unet


def gen_noise(B, device, img_size, generator=None):
    return torch.randn(B, 1, img_size, img_size, device=device, generator=generator)


def sampling(model, B, alpha_t, alpha_barre_t, beta_t, img_size=16, device="cpu",
             return_history=False, generator=None):
    alpha_t = torch.from_numpy(alpha_t).to(device)
    alpha_barre_t = torch.from_numpy(alpha_barre_t).to(device)
    beta_t = torch.from_numpy(beta_t).to(device)

    sigma_t = torch.sqrt(beta_t)
    T = len(beta_t)
    assert T == len(alpha_t) and T == len(alpha_barre_t)
    x_t = gen_noise(B, device, img_size, generator)

    history = []

    if return_history:
        history.append(x_t[0].detach().cpu().clone())

    model.eval()
    with torch.no_grad():
        for t in range(T - 1, -1, -1):
            z = gen_noise(B, device, img_size, generator) if t > 0 else 0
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

            if return_history:
                history.append(x_t[0].detach().cpu().clone())

    if return_history:
        return x_t, history

    return x_t


def save_samples(model, diffusion_schedule, config, device, path):
    beta_t, alpha_t, alpha_barre = diffusion_schedule
    generator = torch.Generator(device=device).manual_seed(config.seed)

    images = sampling(model, 16, alpha_t, alpha_barre, beta_t,
                      img_size=config.img_size, device=device, generator=generator)
    save_image((images.cpu().clamp(-1, 1) + 1) / 2, path, nrow=4)


def run_inference(run_dir, seed=None):
    config_path = run_dir / "config.json"
    weights_path = run_dir / "model.pt"
    for path in (config_path, weights_path):
        if not path.is_file():
            raise FileNotFoundError(f"Fichier manquant : {path}")

    saved = json.loads(config_path.read_text(encoding="utf-8"))
    config = Config(T=saved["T"], img_size=saved["img_size"],
                    seed=saved["seed"] if seed is None else seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.use_deterministic_algorithms(True)
    model = Unet().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))

    filename = "inference.png" if seed is None else f"inference_seed_{seed}.png"
    output = run_dir / filename
    save_samples(model, schedule(config.T), config, device, output)
    print(f"Grille sauvegardée dans {output}")
