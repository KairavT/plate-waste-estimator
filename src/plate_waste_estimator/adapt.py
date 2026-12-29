"""Models that learn a new dining hall from a few weighed trays, without any retraining.

Both turn a photo into a short description that adds up over its patches, so two plates are
described by the sum of the two. They differ in how they use the weighed trays:

Closed   grams are a weighted sum of the description. Practice kitchens teach the usual weights and
         how they vary between kitchens, and the weighed trays update them by Bayes' rule. It can
         also learn from this kitchen's own trays what practice did not teach, see `alike`.
Reader   a small transformer that is shown the weighed trays and the new photo together.
"""

import math

import torch
from torch import nn

UNIT = 100.0  # the models count in hundreds of grams
OWN, BEND, LEVEL = 1.0, 4.0, 1.0  # how much a kitchen's own trays may add, from scripts/mix.py


class Describe(nn.Module):
    def __init__(self, features, size, hidden=96):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(features), nn.Linear(features, hidden), nn.GELU(), nn.Linear(hidden, size)
        )

    def forward(self, patches):
        return self.layers(patches).sum(dim=-2) / 100


def crps(mean, spread, y):
    """How far a bell curve is from what happened. Rewards being close and being honest."""
    z = (y - mean) / spread
    density = torch.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
    below = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    return spread * (z * (2 * below - 1) + 2 * density - 1 / math.sqrt(math.pi))


def looks(whole):
    """The average patch of every photo of a kitchen, in units of how much they differ there."""
    return whole / (whole.std(correction=0) + 1e-6)


def alike(a, b, own, bend, level):
    """How far the grams of two trays go together for reasons that practice cannot know: everything in
    this kitchen may be heavier (`level`), and trays that look alike weigh alike (`own`). `a` and `b`
    are from `looks`, and `bend` is how different two trays may look and still count as alike."""
    far = torch.cdist(a, b) ** 2 / a.shape[-1]
    return level**2 + own**2 * torch.exp(-far / bend)


def read(model, seen, grams, new):
    """Describe all photos at once, where the photos are, and go on where the rest of the model is.
    The describing is heavy and suits a graphics chip, the rest is small and does not."""
    points = model.points(torch.cat([seen, new], dim=-3)).to(model.usual.device)
    count = seen.shape[-3]
    return points[..., :count, :], grams.to(points.device), points[..., count:, :]


class Closed(nn.Module):
    belief = 3.0
    own = (OWN, BEND, LEVEL)

    def __init__(self, features=64, size=24):
        super().__init__()
        self.describe = Describe(features, size)
        self.usual = nn.Parameter(torch.randn(size + 1) * 0.1)
        self.varies = nn.Parameter(torch.eye(size + 1) * 0.3)
        self.noise = nn.Parameter(torch.tensor([-2.0, -1.5]))

    def points(self, patches):
        x = self.describe(patches)
        return torch.cat([x, 0.1 * torch.ones_like(x[..., :1])], dim=-1)

    def error(self, grams):
        fixed, relative = nn.functional.softplus(self.noise)
        return fixed + relative * grams.clamp(min=0)

    def adapt(self, seen, grams, new, own=None):
        """Mean and spread for each new photo. `seen` may be empty.

        `own` holds the `looks` of the seen and of the new photos. Without it, all the model can learn
        here is how this kitchen differs in the ways that kitchens differed in practice.

        If the weighed trays surprise the model more than it expects, every spread grows, and it
        shrinks if they surprise it less. `belief` is how many trays its own expectation counts for."""
        mean = new @ self.usual
        root = new @ self.varies
        variance = (root**2).sum(-1) + (0 if own is None else alike(own[1][:1], own[1][:1], *self.own)[0])
        surprise = 1.0
        if seen.shape[-2]:
            known = seen @ self.varies
            shared = known @ known.mT + torch.diag_embed(self.error(grams) ** 2)
            across = root @ known.mT
            if own is not None:
                shared = shared + alike(own[0], own[0], *self.own)
                across = across + alike(own[1], own[0], *self.own)
            chol = torch.linalg.cholesky(shared)
            missed = (grams - seen @ self.usual).unsqueeze(-1)
            mean = mean + (across @ torch.cholesky_solve(missed, chol)).squeeze(-1)
            half = torch.linalg.solve_triangular(chol, across.mT, upper=False)
            variance = variance - (half**2).sum(-2)
            if not self.training:
                missed = torch.linalg.solve_triangular(chol, missed, upper=False).squeeze(-1)
                total = (missed**2).sum(-1, keepdim=True)
                surprise = (self.belief + total) / (self.belief + missed.shape[-1])
        mean = nn.functional.softplus(mean, beta=8)
        return mean, torch.sqrt(surprise * (variance.clamp(min=1e-6) + self.error(mean) ** 2))

    def forward(self, seen, grams, new):
        return self.adapt(*read(self, seen, grams, new))


class Reader(nn.Module):
    def __init__(self, features=64, size=24, width=96, layers=3, heads=4):
        super().__init__()
        self.describe = Describe(features, size)
        self.usual = nn.Parameter(torch.randn(size) * 0.1)
        self.seen_in = nn.Sequential(nn.Linear(size + 3, width), nn.GELU(), nn.Linear(width, width))
        self.new_in = nn.Sequential(nn.Linear(size + 1, width), nn.GELU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout=0.0, batch_first=True, norm_first=True
        )
        self.read = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.start = nn.Parameter(torch.zeros(width))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))
        nn.init.zeros_(self.out[-1].weight)

    def points(self, patches):
        return self.describe(patches)

    def adapt(self, seen, grams, new):
        usual_seen, usual_new = seen @ self.usual, new @ self.usual
        facts = torch.stack([grams, usual_seen, grams - usual_seen], dim=-1)
        shown = self.seen_in(torch.cat([seen, facts], dim=-1))
        asked = self.new_in(torch.cat([new, usual_new.unsqueeze(-1)], dim=-1))
        start = self.start.expand(*new.shape[:-2], 1, -1)
        tokens = torch.cat([start, shown, asked], dim=-2)
        known, total = 1 + seen.shape[-2], tokens.shape[-2]
        hidden = torch.ones(total, total, dtype=torch.bool, device=new.device)
        hidden[:, :known] = False  # everyone looks at the weighed trays, nobody at other new photos
        hidden.fill_diagonal_(False)
        scale, shift, spread = self.out(self.read(tokens, mask=hidden)[..., known:, :]).unbind(-1)
        mean = nn.functional.softplus(usual_new * torch.exp(scale) + shift, beta=8)
        return mean, nn.functional.softplus(spread) * (0.1 + mean) + 0.01

    def forward(self, seen, grams, new):
        return self.adapt(*read(self, seen, grams, new))
