"""Which tray to weigh next. Photos are free and weighing is work, so choose from the photos."""

import numpy as np
import torch


def spread_out(count):
    """The numbers below `count`, the middle one first and then always halfway between earlier ones,
    so that however soon one stops, the ones so far cover the whole range evenly."""
    order, step = [], 1
    while len(order) < count:
        step *= 2
        for part in range(1, step, 2):
            number = part * count // step
            if number not in order:
                order.append(number)
        if step > count:
            order += [number for number in range(count) if number not in order]
    return order


def light_to_heavy(guess):
    """All trays in the order to weigh them: a middle one by the first estimates, a light and a
    heavy one, and so on."""
    ranked = np.argsort(guess, kind="stable")
    return ranked[spread_out(len(ranked))]


def gains(model, points, weighed, grams, can_weigh, matter):
    """How much weighing each of the `can_weigh` trays would narrow the ranges of the `matter` trays.

    Only works for the closed-form model, because it can say what a weighing will teach before it is
    done."""
    root = points @ model.varies
    guess, _ = model.adapt(points[weighed], grams, points)
    if len(weighed):
        known = root[weighed]
        shared = known @ known.mT + torch.diag(model.error(grams) ** 2)
        chol = torch.linalg.cholesky(shared)
        half = torch.linalg.solve_triangular(chol, known @ root.mT, upper=False)
    else:
        half = torch.zeros(1, len(points), dtype=points.dtype)
    linked = root[matter] @ root[can_weigh].mT - half[:, matter].mT @ half[:, can_weigh]
    own = (root[can_weigh] ** 2).sum(-1) - (half[:, can_weigh] ** 2).sum(0)
    return (linked**2).sum(0) / (own + model.error(guess[can_weigh]) ** 2)


@torch.inference_mode()
def next_tray(models, points, weighed, grams, can_weigh, matter):
    """The tray all copies of the model together would learn the most from. `points` holds each
    copy's description of every photo, `weighed` and `grams` are what is known so far."""
    gain = sum(gains(model, one, weighed, grams, can_weigh, matter)
               for model, one in zip(models, points))
    gain[torch.isin(can_weigh, weighed)] = -1
    return int(can_weigh[gain.argmax()])
