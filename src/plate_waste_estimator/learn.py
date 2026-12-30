"""Practise in other dining halls: weigh a few trays on some days, guess the trays of another."""

import time

import numpy as np
import torch

from plate_waste_estimator.adapt import UNIT, crps

WEIGHED = (0, 1, 2, 3, 5, 8, 12, 18)
TILT, SCALE = 6.0, 0.8


def plate_halls(kinds, allowed, count, days, trays, rng):
    """Halls that serve real plates as they were photographed: the row of a plate for every hall and
    tray. Like the made-up halls, each has a menu of 10 kinds of food and 4 of them on a day.

    `kinds` is the kind of food on each plate, and only `allowed` plates are used."""
    here, halls = np.unique(kinds[allowed]), []
    for _ in range(count):
        menu = rng.choice(here, min(len(here), 10), replace=False)
        rows = []
        for _ in range(days):
            today = rng.choice(menu, min(len(menu), 4), replace=False)
            fits = np.flatnonzero(np.isin(kinds, today) & allowed)
            rows.append(rng.choice(fits, trays, replace=len(fits) < trays))
        halls.append(np.concatenate(rows))
    return np.stack(halls)


def exercise(patches, grams, days, rng, halls=10, usual=None, tilt=TILT, scale=SCALE):
    """Some halls, each with a few weighed trays and unseen ones from a day nothing was weighed on.

    `patches` is halls x trays x patches x features. Days are equally long and in order. Real halls
    differ far more than the made-up ones in how full trays come back and in what a portion weighs,
    so each exercise keeps 6 in 10 of the trays, leaning to the light or the heavy ones by a random
    amount (`tilt`), and multiplies all grams of a hall by a random number (`scale`).

    `usual` is the average patch of each tray. If given, what a hall looks like on average, over a
    random number of its photos, is taken off first: photos are free, so this needs no weighing."""
    pick = torch.randperm(patches.shape[0], generator=rng)[:halls]
    long = patches.shape[1] // days
    keep = max(1, round(0.6 * long))
    order = grams[pick].argsort(1).argsort(1) / patches.shape[1] - 0.5
    lean = tilt * torch.randn(halls, 1, generator=rng) * order
    luck = -torch.log(-torch.log(torch.rand(order.shape, generator=rng).clamp(1e-6, 1 - 1e-6)))
    kept = (lean + luck).reshape(halls, days, long).topk(keep, dim=2).indices
    kept = kept + long * torch.arange(days)[None, :, None]
    options = [count for count in WEIGHED if count <= keep * (days - 1)]
    count = options[int(torch.randint(len(options), (1,), generator=rng))]
    seen, asked = [], []
    for trays in kept:
        day = int(torch.randint(days, (1,), generator=rng))
        others = trays[torch.arange(days) != day].flatten()
        seen.append(others[torch.randperm(len(others), generator=rng)[:count]])
        asked.append(trays[day])
    seen, asked = torch.stack(seen), torch.stack(asked)
    heavier = torch.exp(scale * torch.randn(halls, 1, generator=rng))
    where = pick[:, None]
    take = lambda index: patches[where.to(patches.device), index.to(patches.device)].float()
    weigh = lambda index: grams[where, index] * heavier / UNIT
    shown, unseen = take(seen), take(asked)
    if usual is not None:
        here = usual[where, kept.flatten(1)]
        some = torch.rand(here.shape[:2], generator=rng)
        some = (some < torch.rand(halls, 1, generator=rng).clamp(0.15)).float()
        some[:, 0] = 1
        middle = (here * some[..., None]).sum(1) / some.sum(1, keepdim=True)
        middle = middle[:, None, None].to(patches.device)
        shown, unseen = shown - middle, unseen - middle
    return shown, weigh(seen), unseen, weigh(asked)


def practise(model, patches, grams, days, steps=2500, rate=2e-3, seed=0, device="cpu", blind=False,
             rest=0.0, centred=True, tilt=TILT, scale=SCALE, note=None):
    """Train on random exercises. A `blind` model is never shown the weighed trays.

    It rests for `rest` times as long as it works, to keep a laptop cool."""
    rng = torch.Generator().manual_seed(seed)
    model.train().describe.to(device)
    usual = patches.float().mean(dim=-2) if centred else None
    patches = patches.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(  # it cannot warm up in fewer than 20 steps
        optimizer, rate, total_steps=max(steps, 20), pct_start=0.1)
    running = 0.0
    for step in range(steps):
        began = time.monotonic()
        seen, weighed, new, actual = exercise(patches, grams, days, rng, usual=usual, tilt=tilt,
                                                scale=scale)
        if blind:
            seen, weighed = seen[:, :0], weighed[:, :0]
        mean, spread = model(seen, weighed, new)
        loss = crps(mean, spread, actual.to(mean.device)).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        running = 0.98 * running + 0.02 * loss.item() if step else loss.item()
        time.sleep(rest * (time.monotonic() - began))
        if note and step % 500 == 499:
            note(step + 1, running)
    return model.eval()
