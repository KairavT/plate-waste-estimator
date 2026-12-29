# Plate Waste Estimator

How many returned trays does a dining hall have to weigh before a camera can tell how much food is left on the others, and can practice in other halls cut that number?

It did in one of two real kitchens. In an Italian canteen, 5 weighed trays with a model that had practised on 200 made-up dining halls were worth 23 weighed trays without it (95 percent interval 16 to 35). On Indonesian dishes from a second place it was no help: from the second weighing on, a simple model that knew only that kitchen's own dishes was better.

**[plate-waste-estimator.vercel.app](https://plate-waste-estimator.vercel.app)** does it in the browser: add photos of trays, type in what a few of them weigh, and the estimates for the others adjust.

![Grams off per tray against the number of trays weighed, in both kitchens](figures/trays-weighed.png)

## How It Works

A photo shows how much of a tray is covered but not how heavy it is. That depends on the food, the plates and the height of the camera, which is why a model trained in one place gets the grams wrong in the next. So the model here is not trained to know the grams. It is trained to work them out from a few weighed trays.

1. **Reading a photo.** A frozen DINOv2 (small) describes each part of the photo. Nothing in it is trained here.
2. **Practice halls.** There is no public set with hundreds of dining halls, so they are made up. Food is cut out of 2,600 weighed [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) plates, partly eaten, and put on drawn plates and trays. Each of the 200 halls has its own menu, camera, light, tableware and clutter, and its own way of being off: the same food can weigh more or less there.
3. **Learning to adapt.** In each exercise the model gets 0 to 18 weighed trays from a hall and has to guess trays from another day. The exercises lean to halls where trays come back nearly empty or nearly full, and to halls where everything weighs much more or less. An earlier version without that was hopelessly slow to adapt to full trays: it had hardly practised in halls so far from the average. It learns which differences between halls to expect and how far to trust a few weighings. In a new hall, the update is Bayes' rule in closed form: no training, and a few milliseconds in a browser.
4. **The look of the room.** Photos are free, so what all photos of a hall have in common is taken off first. That needs nothing weighed. The price is that it also hides how full the trays usually are, so the first estimates, before any weighing, are only good for telling fuller trays from emptier ones.
5. **Ranges.** Every estimate comes with a range that should hold the true weight 8 times in 10. If the weighed trays surprise the model, all its ranges widen.
6. **The next tray.** Because the update has a closed form, the model can say which tray would narrow the ranges most before anyone weighs it.

A small transformer that reads the weighed trays and the new photo together was built as the alternative to step 3.

![Three made-up halls, four trays each, with the grams left on them](figures/made-up-halls.jpg)

### The Rivals

| Method | What it does with the weighed trays |
|---|---|
| Same guess | Guesses their median for every tray |
| No weighing | Nothing: the adapting model before any tray is weighed |
| One factor | Multiplies the line above by one number |
| Fine-tuned | Keeps training its last layer on them |
| Own trays only | Fits a smooth curve (kernel ridge regression) to the DINOv2 features of this hall's trays, with nothing learned elsewhere |
| Outlined by hand | Works out the grams per pixel of food, with every photo outlined by a person. Only the canteen set has outlines |

Every learned method is the average of three copies trained from different starting points. The rivals were given their best settings on the early canteen days, the same days the design of the model was chosen on. One factor and fine-tuned start from the adapting model, which served them better than a model trained the ordinary way, without ever seeing a weighed tray.

## Results

Grams off per tray, on average. Lower is better. The weighed trays and the guessed trays never come from the same day in the canteen. The Indonesian set has no dates, so there they are only different dishes. Each number averages 100 random choices of trays (40 for the Indonesian set).

These are the canteen's last 11 days and the whole Indonesian set. Both were scored once, after everything was settled, and nothing was changed afterwards.

**Canteen, leftovers** (242 trays)

| Trays weighed | 0 | 1 | 3 | 5 | 12 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Same guess | 66 | 63 | 57 | 54 | 51 | 49 | 49 |
| No weighing | 46 | 46 | 46 | 46 | 46 | 46 | 46 |
| One factor | 46 | 37 | 38 | 37 | 34 | 33 | 32 |
| Fine-tuned | 46 | 43 | 43 | 39 | 34 | 33 | 31 |
| Own trays only | 66 | 63 | 51 | 44 | 39 | 35 | 29 |
| Outlined by hand | 66 | 42 | 26 | 24 | 21 | 20 | 20 |
| **Adapting model** | 46 | 40 | 36 | 34 | 30 | 29 | 28 |
| Transformer | 47 | 44 | 41 | 38 | 35 | 34 | 33 |

**Indonesian dishes, leftovers** (524 dishes)

| Trays weighed | 0 | 1 | 3 | 5 | 12 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Same guess | 75 | 50 | 31 | 30 | 28 | 28 | 28 |
| No weighing | 117 | 117 | 117 | 117 | 117 | 117 | 117 |
| One factor | 117 | 73 | 45 | 38 | 29 | 28 | 26 |
| Fine-tuned | 117 | 52 | 31 | 29 | 28 | 28 | 29 |
| Own trays only | 75 | 50 | 27 | 22 | 18 | 15 | 12 |
| **Adapting model** | 117 | 49 | 30 | 26 | 23 | 21 | 19 |
| Transformer | 93 | 50 | 36 | 32 | 29 | 30 | 30 |

With 5 weighed trays in the canteen, the model is 10.1 g closer than the canteen's own trays alone (8.2 to 12.0), and 3.5 g closer than one factor (1.6 to 5.7). With a single tray weighed, one factor is the better choice. The day's total is off by 34% instead of 53%. After 50 weighed trays the lead over the canteen's own trays is gone. A person outlining the food in every photo is still better than any of them.

On the Indonesian dishes it is 4.4 g worse at 5 weighed (3.4 to 5.4).

### Full Trays

The same trays before anyone ate. Here a hall's own trays are the better teacher in both places: by 14 g at 5 weighed in the canteen, where that could still be chance (32 g worse to 1 g better), and by 22 g on the Indonesian dishes (19 to 25).

**Canteen, full trays**

| Trays weighed | 0 | 1 | 3 | 5 | 12 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Same guess | 304 | 93 | 82 | 75 | 71 | 70 | 69 |
| No weighing | 210 | 210 | 210 | 210 | 210 | 210 | 210 |
| One factor | 210 | 116 | 92 | 89 | 85 | 85 | 84 |
| Fine-tuned | 210 | 95 | 87 | 84 | 83 | 83 | 83 |
| Own trays only | 304 | 93 | 78 | 72 | 68 | 66 | 64 |
| Outlined by hand | 304 | 110 | 100 | 98 | 92 | 89 | 89 |
| **Adapting model** | 210 | 105 | 89 | 86 | 81 | 79 | 74 |
| Transformer | 224 | 104 | 80 | 78 | 75 | 75 | 73 |

**Indonesian dishes, full**

| Trays weighed | 0 | 1 | 3 | 5 | 12 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Same guess | 58 | 62 | 52 | 50 | 45 | 43 | 43 |
| No weighing | 88 | 88 | 88 | 88 | 88 | 88 | 88 |
| One factor | 88 | 112 | 69 | 65 | 59 | 57 | 55 |
| Fine-tuned | 88 | 93 | 60 | 57 | 53 | 52 | 51 |
| Own trays only | 58 | 62 | 36 | 29 | 21 | 18 | 15 |
| **Adapting model** | 88 | 101 | 57 | 51 | 40 | 35 | 30 |
| Transformer | 73 | 92 | 64 | 63 | 61 | 61 | 60 |

### Why It Helps in One Place Only

I have not tested the reasons. Two seem likely. The Indonesian plates hold one dish each, and the same dishes turn up among the weighed and the guessed ones, so a few weighings already say what a plate of rice looks like. And the model boils a photo down to 24 numbers that it learned from food in one American cafeteria. What they leave out, it cannot learn from any number of weighings: after 80 weighed dishes it is still 18 g off, while the simple model is down to 11 g.

### Ranges

How often the 80 percent range held the true weight:

| Trays weighed | 0 | 1 | 3 | 5 | 12 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Canteen, leftovers | 100% | 86% | 82% | 81% | 81% | 80% | 80% |
| Canteen, full trays | 78% | 78% | 75% | 74% | 73% | 73% | 74% |
| Indonesian dishes, leftovers | 100% | 82% | 89% | 88% | 87% | 87% | 88% |
| Indonesian dishes, full | 82% | 57% | 71% | 71% | 76% | 79% | 81% |

They hold for leftovers in both kitchens, and are too narrow for full trays. With nothing weighed they are so wide that they say little, which is right: at that point the model is off by 117 g on the Indonesian leftovers.

### Which Trays to Weigh

| Grams off after 5 weighed trays | Canteen, leftovers | Canteen, full trays | Indonesian, leftovers | Indonesian, full |
|---|---|---|---|---|
| Trays as they come | 33 | 85 | 27 | 55 |
| Fullest first | 33 | 97 | 24 | 56 |
| A middle, a light, a heavy one, and so on | 33 | 88 | 28 | 52 |
| The one that should narrow the ranges most | 32 | 95 | 21 | 45 |

Weighing the tray that should narrow the ranges most is the best choice by theory, and it was at or near the top on the made-up halls. In the real kitchens it helped with the Indonesian dishes, made no difference on the canteen's leftovers and hurt with its full trays. The website suggests a middle, a light and a heavy tray, a choice made on the early days that turned out no better than taking trays as they come.

### What Did Not Work

- **The transformer.** It was as good as the closed form or slightly better on the made-up halls and on full canteen trays, but worse on leftovers in both real kitchens, where its 80 percent ranges held only 52 to 68 percent of the time once anything was weighed.
- **A larger model.** In an early comparison, twice the size and twice the practice did slightly better on the made-up halls and no better in the canteen. The limit seems to be how real the practice is, not the size of the model.
- **Estimates without any weighing.** On the canteen's leftovers an early version was only 38 g off with nothing weighed, which looked like a result. The same version read full trays as 142 g when they held 374. It had guessed the level and got lucky once.

## Limits

- Two kitchens are few. The canteen is the same one the model was designed on, only on later days, so the Indonesian set is the only fully new place.
- The intervals come from redrawing whole days. They do not cover how much another canteen would differ.
- The made-up halls serve food from one American cafeteria on plain round plates. Bowls, soups and wrapped food are missing from the practice.

## Website

The page in `web/` uses the adapting model, which helped with the canteen's trays and not with single dishes on a plate. The photos never leave the browser. It is static files only, with no server, database or key. The live site is on Vercel, and this updates it once `scripts/build_site.py` has run:

```bash
npx vercel deploy web --prod --project plate-waste-estimator
```

## Data

| Set | Used for | Licence |
|---|---|---|
| [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k), 3,261 overhead photos | Food for the made-up halls | CC BY 4.0 |
| [FLIC](https://doi.org/10.3390/app16115465), 401 trays from an Italian canteen, before and after eating | First 11 days for design, last 11 for the final score | CC BY 4.0 |
| [LeFood-Set](https://data.mendeley.com/datasets/cchsk79jkt), 524 Indonesian dishes, before and after eating | Final score only | CC BY 4.0 |

## Run It

```bash
uv sync --all-groups
uv run python scripts/download.py
uv run python scripts/download.py --lefood-zip path/to/the.zip   # that site only lets people download
uv run python scripts/read_photos.py
uv run python scripts/make_kitchens.py
uv run python scripts/read_canteens.py
uv run python scripts/train.py
uv run python scripts/tune.py
uv run python scripts/score.py canteen-late canteen-late-full --draws 100
uv run python scripts/score.py lefood lefood-full --draws 40
uv run python scripts/pick_trays.py canteen-late canteen-late-full --draws 100
uv run python scripts/pick_trays.py lefood lefood-full --draws 40
uv run python scripts/summarize.py closed canteen-late canteen-late-full lefood lefood-full
uv run python scripts/build_site.py
```

Training takes about 10 minutes on a MacBook. Everything rests between steps to keep a laptop cool.

### Tests

`uv run pytest` runs the scripts the way a reader would, checks that the numbers in this file and on the website are the ones in `results/`, and tests the parts from the inside. `npm test` checks that the website gives the same numbers as Python. `uv run python scripts/plant_bugs.py` breaks one line at a time in a copy of the code and checks that the tests notice.
