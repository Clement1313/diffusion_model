import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import Config


def load_data(config):
    transform = transforms.Compose([
        transforms.Resize((config.img_size, config.img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    def loader(train):
        dataset = datasets.MNIST(config.data_dir, train=train, download=True, transform=transform)

        return DataLoader(dataset, batch_size=config.batch_size, shuffle=train,
                          generator=torch.Generator().manual_seed(config.seed))

    return loader(True), loader(False)


if __name__ == "__main__":
    config = Config()
    for split, dataloader in zip(("Entraînement", "Test"), load_data(config)):
        
        images, _ = next(iter(dataloader))

        low, high = images.aminmax()

        if images.shape[1:] != (1, config.img_size, config.img_size) or not -1 <= low <= high <= 1:
            raise ValueError(f"{split} | taille {tuple(images.shape)} | valeurs [{low}, {high}]")
        
        print(f"{split} | {len(dataloader.dataset)} images | {tuple(images.shape)} | [{low:.3f}, {high:.3f}]")
