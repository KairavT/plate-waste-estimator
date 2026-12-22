"""The simple ways to turn weighed trays into forecasts. All of them work in grams."""

import numpy as np
import torch

from plate_waste_estimator.adapt import UNIT


def same_guess(grams, count, usual):
    """The middle of the weighed trays, or of the practice trays when nothing is weighed yet."""
    return np.full(count, np.median(grams) if len(grams) else usual)


def one_factor(first_seen, grams, first_new, trust):
    """Multiply every first estimate by one number. `trust` is how many typical trays it takes to
    move that number halfway from 1 to what the weighed trays say."""
    if not len(grams):
        return first_new
    size = trust * np.mean(first_seen**2 + 25)
    return first_new * (size + first_seen @ grams) / (size + first_seen @ first_seen)


def alone(seen, grams, new, stiff, bend=None):
    """Ridge regression on this kitchen's own photos and nothing else. With `bend`, a smooth curve
    instead of a straight line."""
    middle, scale = seen.mean(axis=0), seen.std() + 1e-6
    a, b = (seen - middle) / scale, (new - middle) / scale
    if bend is None:
        inner, across = a @ a.T / a.shape[1], b @ a.T / a.shape[1]
    else:
        far = lambda x, y: ((x[:, None] - y[None]) ** 2).mean(axis=2)
        inner, across = np.exp(-far(a, a) / bend), np.exp(-far(b, a) / bend)
    level = grams.mean()
    weights = np.linalg.solve(inner + stiff * np.eye(len(grams)), grams - level)
    return np.clip(level + across @ weights, 0, None)


def fine_tuned(model, seen, grams, new, steps, rate):
    """Ordinary fine-tuning: keep training the blind model on the weighed trays, gently.

    `seen` and `new` are patches. Only the last layer moves, which is safest with few trays."""
    weights = model.usual.detach().clone().requires_grad_(True)
    with torch.no_grad():
        x, asked = model.points(seen), model.points(new)
    y = torch.as_tensor(grams / UNIT, dtype=torch.float32, device=x.device)
    optimizer = torch.optim.Adam([weights], rate)
    for _ in range(steps if len(grams) else 0):
        loss = (torch.nn.functional.softplus(x @ weights, beta=8) - y).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return UNIT * torch.nn.functional.softplus(asked @ weights, beta=8).cpu().numpy()
