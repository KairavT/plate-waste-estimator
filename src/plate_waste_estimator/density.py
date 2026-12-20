"""A grams map: how much each patch of a photo weighs, learned only from the weight of whole plates."""

import numpy as np
import torch
from torch import nn

from plate_waste_estimator.features import GRID


def stand():
    """Patches at the edge of a Nutrition5k photo, which show the camera stand and never the plate.
    Holding these at zero grams teaches the map what is not food."""
    edge = np.zeros(GRID, bool)
    edge[:, :5] = edge[:, -1:] = edge[:1] = edge[-1:] = True
    return edge.ravel()


class GramsMap(nn.Module):
    """Every patch gets a weight that cannot be negative, and the plate weighs their sum."""

    def __init__(self, features=128, hidden=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(features), nn.Linear(features, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        nn.init.constant_(self.layers[-1].bias, -3.0)

    def forward(self, patches):
        return nn.functional.softplus(self.layers(patches).squeeze(-1))


def fit(patches, grams, epochs=30, batch=64, rate=1e-3, seed=0, device="cpu"):
    torch.manual_seed(seed)
    model = GramsMap(patches.shape[-1]).to(device)
    y = torch.as_tensor(grams, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.01)
    steps = epochs * (len(y) // batch)
    edge = torch.as_tensor(stand(), device=device)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3 * rate, total_steps=steps)
    for _ in range(epochs):
        for index in torch.randperm(len(y))[: len(y) // batch * batch].split(batch):
            x = torch.as_tensor(patches[index.numpy()], dtype=torch.float32, device=device)
            target = y[index].to(device)
            grams_at = model(x)
            loss = (grams_at.sum(dim=1) - target).abs().mean() / 100
            loss = loss + grams_at[:, edge].sum(dim=1).mean() / 20
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return model.eval()


@torch.inference_mode()
def grams_map(model, patches, batch=256):
    device = next(model.parameters()).device
    parts = [
        model(torch.as_tensor(patches[i : i + batch], dtype=torch.float32, device=device)).cpu()
        for i in range(0, len(patches), batch)
    ]
    return torch.cat(parts).numpy()


def later_days(blocks, share=0.2):
    """True for the last days, which hold out plates that were photographed again minutes later."""
    days = np.array(sorted(set(blocks)))
    counts = np.array([np.sum(blocks == day) for day in days])
    first = np.searchsorted(np.cumsum(counts), (1 - share) * len(blocks))
    return np.isin(blocks, days[first:])
