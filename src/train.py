import csv
import json
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import torch
from matplotlib.figure import Figure
from torch.nn.functional import mse_loss

from .config import Config
from .data import load_data
from .diffusion import q_sample, schedule
from .sample import save_samples
from .unet import Unet


def run_epoch(model, dataloader, alpha_barre, config, optimizer=None):
    device = alpha_barre.device

    training = optimizer is not None
    model.train(training)

    generator = None

    if not training:
        generator = torch.Generator(device=device).manual_seed(config.seed)

    total_loss = 0.0
    nb_images = 0

    with torch.set_grad_enabled(training):
        for x_0, _ in dataloader:

            x_0 = x_0.to(device)
            B = x_0.shape[0]
            t = torch.randint(0, config.T, (B,), device=device, generator=generator)

            eps = torch.randn(x_0.shape, dtype=x_0.dtype, device=device, generator=generator)
            x_t = q_sample(x_0, t, eps, alpha_barre)
            loss = mse_loss(model(x_t, t), eps)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * B
            nb_images += B

    return total_loss / nb_images


def save_results(model, run_dir, losses, overfit=False):
    columns = ("step", "train_loss") if overfit else ("epoch", "train_loss", "test_loss")

    with (run_dir / "losses.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(losses)

    steps, train_losses, *test_losses = zip(*losses)
    fig = Figure()
    ax = fig.subplots()
    ax.plot(steps, train_losses, color="red", label="Entraînement")

    if test_losses:
        ax.plot(steps, test_losses[0], color="blue", label="Test")

    ax.set(xlabel="Mise à jour" if overfit else "Époque", ylabel="Perte MSE")
    ax.grid()
    ax.legend()

    fig.savefig(run_dir / "loss.png", bbox_inches="tight")
    torch.save(model.state_dict(), run_dir / "model.pt")


def train(config, run_dir, device):
    train_loader, test_loader = load_data(config)

    model = Unet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)

    diffusion_schedule = schedule(config.T)
    alpha_barre = torch.as_tensor(diffusion_schedule[2], device=device)

    losses = []

    if config.overfit_steps:
        batch = [next(iter(train_loader))]
        before = run_epoch(model, batch, alpha_barre, config)

        for step in range(1, config.overfit_steps + 1):
            loss = run_epoch(model, batch, alpha_barre, config, optimizer)
            losses.append((step, loss))

        after = run_epoch(model, batch, alpha_barre, config)

        reduction = 1 - after / before
        result = f"MSE sur le mini-batch : {before:.6f} - {after:.6f} (baisse de {reduction:.1%})"

        print(result, flush=True)

        (run_dir / "overfit.txt").write_text(result + "\n", encoding="utf-8")

        save_samples(model, diffusion_schedule, config, device,
                     run_dir / "images" / f"step_{config.overfit_steps:03d}.png")
        
        save_results(model, run_dir, losses, overfit=True)

        if not reduction >= 0.5:
            raise SystemExit("Surapprentissage : baisse de la MSE inférieure à 50 %.")
        return

    for epoch in range(1, config.epochs + 1):
        loss = run_epoch(model, train_loader, alpha_barre, config, optimizer)
        test_loss = run_epoch(model, test_loader, alpha_barre, config)

        losses.append((epoch, loss, test_loss))

        print(f"Époque {epoch}/{config.epochs} | MSE train : {loss:.6f} | MSE test : {test_loss:.6f}", flush=True)

        if epoch % config.sample_every == 0 or epoch == config.epochs:
            save_samples(model, diffusion_schedule, config, device,
                         run_dir / "images" / f"epoch_{epoch:03d}.png")
            
    save_results(model, run_dir, losses)


def run_training(config_path=None, **options):
    saved = json.loads(config_path.read_text(encoding="utf-8")) if config_path else {}

    for name in ("test_batch_size", "mode", "sample_seed", "device", "num_samples"):
        saved.pop(name, None)

    overrides = {name: value for name, value in options.items() if value is not None}
    config = Config(**(saved | overrides))

    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    runs_dir = Path(config.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=runs_dir))

    (run_dir / "images").mkdir()
    (run_dir / "config.json").write_text(json.dumps(vars(config), indent=2) + "\n", encoding="utf-8")

    print(f"Essai : {run_dir}", flush=True)

    train(config, run_dir, device)
