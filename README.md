# Plate Waste Estimator

How many returned trays does a dining hall have to weigh before a camera can tell how much food is left on the others, and can practice in other halls cut that number?

It did in two of the three places I tested. In an Italian canteen, 5 weighed trays with a model that had practised on 300 made-up dining halls were worth 23 weighed trays without it (95 percent interval 14 to 39). On Indonesian dishes from a second place it was no help: from the second weighing on, a simple model that knew only that kitchen's own dishes was better. On full set meals from a lab in Kazakhstan, which I tested only after the model was finished, 5 weighed trays were worth 14, but the estimates were still 204 g off per tray.

**[plate-waste-estimator.vercel.app](https://plate-waste-estimator.vercel.app)** does it in the browser: add photos of trays, type in what a few of them weigh, and the estimates for the others adjust.

![Grams off per tray against the number of trays weighed, in the canteen and on the Indonesian dishes](figures/trays-weighed.png)

## How It Works

A photo shows how much of a tray is covered but not how heavy it is. That depends on the food, the plates and the height of the camera, which is why a model trained in one place gets the grams wrong in the next. So the model here is not trained to know the grams. It is trained to work them out from a few weighed trays.

1. **Reading a photo.** A frozen DINOv2 (small) describes each part of the photo. Nothing in it is trained here.
2. **Practice halls.** There is no public set with hundreds of dining halls, so they are made up. Food is cut out of 2,600 weighed [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) plates, partly eaten, and put on drawn plates and trays. Each of 200 halls has its own menu, camera, light, tableware and clutter, and its own way of being off: the same food can weigh more or less there. Another 100 halls serve real Nutrition5k plates, as they were photographed.
3. **Learning to adapt.** In each exercise the model gets 0 to 18 weighed trays from a hall and has to guess trays from another day. The exercises lean to halls where trays come back nearly empty or nearly full, and to halls where everything weighs much more or less. An earlier version without that was hopelessly slow to adapt to full trays: it had hardly practised in halls so far from the average. It learns which differences between halls to expect and how far to trust a few weighings. In a new hall, the update is Bayes' rule in closed form: no training, and a few milliseconds in a browser.
4. **The hall's own trays.** Practice cannot know everything. So the model also expects that a hall may be heavier as a whole, and that trays that look alike there weigh about the same. Both are part of the same update: the more trays are weighed, the more they count.
5. **The look of the room.** Photos are free, so what all photos of a hall have in common is taken off first. That needs nothing weighed. The price is that it also hides how full the trays usually are, so the first estimates, before any weighing, are only good for telling fuller trays from emptier ones.
6. **Ranges.** Every estimate comes with a range that should hold the true weight 8 times in 10. If the weighed trays surprise the model, all its ranges widen.
7. **The next tray.** Because the update has a closed form, the practised part can say which tray would narrow the ranges most before anyone weighs it.

A small transformer that reads the weighed trays and the new photo together was built as the alternative to steps 3 and 4.

![Three made-up halls, four trays each, with the grams left on them](figures/made-up-halls.jpg)

### The Rivals

| Method | What it does with the weighed trays |
|---|---|
| Same guess | Guesses their median for every tray |
| No weighing | Nothing: the model before any tray is weighed |
| One factor | Multiplies the line above by one number |
| Fine-tuned | Keeps training its last layer on them |
| Own trays only | Fits a smooth curve (kernel ridge regression) to the DINOv2 features of this hall's trays, with nothing learned elsewhere |
| Practice only | Everything above but step 4 |
| Outlined by hand | Works out the grams per pixel of food, with every photo outlined by a person. Only the canteen set has outlines |

Every learned method is the average of three copies trained from different starting points. The rivals were given their best settings on the early canteen days, the same days the design of the model was chosen on. One factor and fine-tuned start from the practised model, which served them better than a model trained the ordinary way, without ever seeing a weighed tray.

## Results

Grams off per tray, on average. Lower is better. The weighed trays and the guessed trays never come from the same day in the canteen. The Indonesian set has no dates, so there they are only different dishes. Each number averages 100 random choices of trays (40 for the Indonesian set).

These are the canteen's last 11 days and the whole Indonesian set. They are less unseen than they should be. A first version was scored on them, and those scores showed that it learned too little from a hall's own trays and did badly with full ones. The version here was then built and set on other photos (the early canteen days, Nutrition5k plates kept out of the practice, and the made-up halls) and scored on these sets once. The fairer test is the [third kitchen](#a-third-kitchen) below.

| Grams off, 5 weighed | First version | This version |
|---|---|---|
| Canteen, leftovers | 34 | 34 |
| Canteen, full trays | 86 | 61 |
| Indonesian dishes, leftovers | 26 | 25 |
| Indonesian dishes, full | 51 | 32 |

Two things changed: the practice halls with real plates, and step 4. On full trays that made it 24.5 g closer in the canteen (14.2 to 36.2) and 18.6 g on the Indonesian dishes (16.3 to 21.1), mostly thanks to the real plates. On leftovers it changed nothing at 5 weighed. With 50 weighed, the Indonesian leftovers went from 19 g to 15 g, about half of it thanks to step 4. The first version's scores are in the git history.

**Canteen, leftovers** (242 trays)

| Trays weighed | 0 | 1 | 3 | 5 | 12 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Same guess | 66 | 63 | 57 | 54 | 51 | 49 | 49 |
| No weighing | 55 | 55 | 55 | 55 | 55 | 55 | 55 |
| One factor | 55 | 39 | 40 | 39 | 35 | 34 | 33 |
| Fine-tuned | 55 | 47 | 45 | 40 | 33 | 31 | 28 |
| Own trays only | 66 | 63 | 51 | 44 | 39 | 35 | 29 |
| Outlined by hand | 66 | 42 | 26 | 24 | 21 | 20 | 20 |
| Practice only | 55 | 41 | 37 | 34 | 31 | 30 | 28 |
| Transformer | 61 | 44 | 41 | 38 | 35 | 34 | 33 |
| **Practice and own trays** | 55 | 38 | 36 | 34 | 30 | 29 | 27 |

**Indonesian dishes, leftovers** (524 dishes)

| Trays weighed | 0 | 1 | 3 | 5 | 12 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Same guess | 75 | 50 | 31 | 30 | 28 | 28 | 28 |
| No weighing | 118 | 118 | 118 | 118 | 118 | 118 | 118 |
| One factor | 118 | 63 | 40 | 34 | 26 | 25 | 24 |
| Fine-tuned | 118 | 37 | 30 | 28 | 28 | 28 | 29 |
| Own trays only | 75 | 50 | 27 | 22 | 18 | 15 | 12 |
| Practice only | 118 | 37 | 26 | 23 | 20 | 18 | 17 |
| Transformer | 100 | 36 | 28 | 26 | 23 | 23 | 23 |
| **Practice and own trays** | 118 | 48 | 31 | 25 | 20 | 17 | 15 |

With 5 weighed trays in the canteen, the model is 10.2 g closer than the canteen's own trays alone (7.4 to 13.1), and 4.8 g closer than one factor (2.8 to 6.5). With a single tray weighed, one factor is as good. The day's total is off by 34% instead of 53%. After 50 weighed trays the lead over the canteen's own trays is down to 2 g. A person outlining the food in every photo is still better than any of them.

On the Indonesian dishes it is 3.9 g worse than the kitchen's own dishes alone at 5 weighed (2.7 to 5.3). There, step 4 also costs something at first: up to 5 weighed, practice alone does better.

### Full Trays

The same trays before anyone ate. In the canteen the model is 10.4 g closer than the canteen's own trays alone at 5 weighed (0.6 to 20.9). On the Indonesian dishes it is 3.2 g worse (2.1 to 4.4), and level from 20 on.

**Canteen, full trays**

| Trays weighed | 0 | 1 | 3 | 5 | 12 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Same guess | 304 | 93 | 82 | 75 | 71 | 70 | 69 |
| No weighing | 200 | 200 | 200 | 200 | 200 | 200 | 200 |
| One factor | 200 | 105 | 77 | 71 | 65 | 64 | 64 |
| Fine-tuned | 200 | 89 | 75 | 71 | 69 | 69 | 69 |
| Own trays only | 304 | 93 | 78 | 72 | 68 | 66 | 64 |
| Outlined by hand | 304 | 110 | 100 | 98 | 92 | 89 | 89 |
| Practice only | 200 | 81 | 70 | 68 | 64 | 64 | 63 |
| Transformer | 202 | 84 | 67 | 65 | 62 | 61 | 61 |
| **Practice and own trays** | 200 | 75 | 64 | 61 | 57 | 57 | 55 |

**Indonesian dishes, full**

| Trays weighed | 0 | 1 | 3 | 5 | 12 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Same guess | 58 | 62 | 52 | 50 | 45 | 43 | 43 |
| No weighing | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| One factor | 100 | 84 | 61 | 58 | 54 | 53 | 51 |
| Fine-tuned | 100 | 84 | 46 | 41 | 32 | 29 | 26 |
| Own trays only | 58 | 62 | 36 | 29 | 21 | 18 | 15 |
| Practice only | 100 | 77 | 40 | 34 | 27 | 25 | 22 |
| Transformer | 90 | 82 | 60 | 59 | 57 | 57 | 57 |
| **Practice and own trays** | 100 | 78 | 41 | 32 | 22 | 18 | 14 |

### A Third Kitchen

Both kitchens above had been scored before this version was built, so I looked for one that had not. The [Food Portion Benchmark](https://huggingface.co/datasets/issai/Food_Portion_Benchmark) has set meals on trays, photographed in a lab in Kazakhstan on 12 dates. These rules were written down before any method saw the photos:

- One photo from above for each tray of the validation part. Nobody had eaten from them, so this tests full trays only.
- The grams are those of the food. Drinks are not counted, as in the other sets.
- A tray is left out if a food on it has no weight, or if the labels of the two cameras above it disagree about the food.
- The model and all settings stay as they were. Weighed and guessed trays are from different dates, with 100 random choices, scored once.

The rules leave 207 of 235 trays, with 557 g of food on average.

| Trays weighed | 0 | 1 | 3 | 5 | 12 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Same guess | 462 | 328 | 295 | 286 | 260 | 252 | 243 |
| No weighing | 344 | 344 | 344 | 344 | 344 | 344 | 344 |
| One factor | 344 | 241 | 209 | 203 | 193 | 191 | 190 |
| Fine-tuned | 344 | 273 | 236 | 236 | 217 | 212 | 208 |
| Own trays only | 462 | 328 | 260 | 237 | 208 | 192 | 177 |
| Practice only | 344 | 223 | 212 | 208 | 195 | 195 | 192 |
| Transformer | 342 | 253 | 216 | 212 | 200 | 198 | 196 |
| **Practice and own trays** | 344 | 224 | 206 | 204 | 188 | 185 | 176 |

With 5 weighed, the model is 32.8 g closer than this kitchen's own trays alone (6.3 to 54.2), and 5 weighed trays are worth 14 without it (6 to 29). The first version was 223 g off, so this one is 18.7 g closer (4.8 to 35.2). It is no better than one factor here, except with a single tray weighed.

It is still far off, by more than a third of the food on a tray. It misses heavy trays most: nine of the 12 worst misses have a bowl of soup on them, which weighs much more than it seems to from above.

### Where It Helps

It helped in the canteen and in the third kitchen, and not on the Indonesian dishes. One reason seems likely, though I have not tested it. The Indonesian plates hold one dish each, and the same dishes turn up among the weighed and the guessed ones, so a few weighings already say what a plate of rice looks like. There is little left for practice to add. The third kitchen is the opposite: 86 of its 87 foods were served on one date only, so the trays to guess hold food that was never weighed.

### Ranges

How often the 80 percent range held the true weight:

| Trays weighed | 0 | 1 | 3 | 5 | 12 | 20 | 50 |
|---|---|---|---|---|---|---|---|
| Canteen, leftovers | 100% | 97% | 92% | 90% | 87% | 85% | 83% |
| Canteen, full trays | 98% | 92% | 90% | 87% | 83% | 80% | 77% |
| Indonesian dishes, leftovers | 100% | 97% | 95% | 94% | 91% | 90% | 87% |
| Indonesian dishes, full | 100% | 85% | 89% | 91% | 93% | 93% | 90% |
| Third kitchen, full | 66% | 66% | 64% | 65% | 69% | 70% | 70% |

In the first two kitchens they are wider than they need to be, most of all after few weighings, and a little too narrow for the canteen's full trays from 30 weighed on. In the third they are too narrow throughout: the truth is outside about 1 time in 3 instead of 1 in 5. With nothing weighed they are so wide that they say little, which is right: at that point the model is off by 118 g on the Indonesian leftovers.

### Which Trays to Weigh

| Grams off after 5 weighed trays | Canteen, leftovers | Canteen, full trays | Indonesian, leftovers | Indonesian, full |
|---|---|---|---|---|
| Trays as they come | 33 | 67 | 25 | 36 |
| Fullest first | 37 | 73 | 20 | 51 |
| A middle, a light, a heavy one, and so on | 34 | 65 | 22 | 32 |
| The one that should narrow the ranges most | 32 | 83 | 19 | 30 |

This was tried with the practised part alone, without step 4. Weighing the tray that should narrow the ranges most is the best choice by theory, and it came out best everywhere but with the canteen's full trays, where it was by far the worst. The website suggests a middle, a light and a heavy tray, a choice made on the early days. In the canteen that turned out no better than taking trays as they come, and on the Indonesian dishes 3 to 4 g better.

### What Did Not Work

- **The transformer.** With the same practice it was slightly better than the closed form on the made-up halls and on full canteen trays, but worse on leftovers in both real kitchens and much worse on full Indonesian dishes (59 g off instead of 34 at 5 weighed). There and on the canteen's leftovers, its 80 percent ranges held only 46 to 59 percent of the time once anything was weighed.
- **More real plates in the practice.** With 200 halls of real plates in place of 100, plates from the same camera came out better still, and the early canteen days a little worse. It seems to start learning the camera.
- **Dirtier practice trays.** The model takes sauce in empty bowls, wrappers and cutlery for food: with 5 weighed trays it guesses 30 g for canteen trays that hold 8 g. Practice trays with all three, 200 halls of them, changed next to nothing on the early canteen days (41.6 g off instead of 42.0, and still 30 g for those trays). With the trays of all other days weighed it is 32 g off, close to the 29 g of food outlined by hand, so what is missing is examples from the kitchen itself.
- **A larger model.** In an early comparison, twice the size and twice the practice did slightly better on the made-up halls and no better in the canteen. The limit seems to be how real the practice is, not the size of the model.
- **Estimates without any weighing.** On the canteen's leftovers an early version was only 38 g off with nothing weighed, which looked like a result. The same version read full trays as 142 g when they held 374. It had guessed the level and got lucky once.

## Limits

- Three places are few. Two of them have been scored twice, and the canteen is also the one the model was designed on, only on later days. The third has no leftovers, only full trays in a lab.
- The intervals come from redrawing whole days. They do not cover how much another canteen would differ.
- The made-up halls serve food from one American cafeteria on plain round plates. Bowls, soups and wrapped food are missing from the practice.

## Website

The page in `web/` uses this model. It also lets people mark a tray as empty, which counts as 0 g and needs no scale. Next to 5 weighed trays, 2 marked ones brought the error from 32.0 to 30.2 g on the later canteen days and from 24.6 to 23.4 g on the Indonesian dishes, but made it 2 to 3 g worse on trays with more than 120 g. The empty trays were picked by their real weight here (5 g or less), where people would go by eye. The photos never leave the browser. It is static files only, with no server, database or key. The live site is on Vercel, and this updates it once `scripts/build_site.py` has run:

```bash
npx vercel deploy web --prod --project plate-waste-estimator
```

## Data

| Set | Used for | Licence |
|---|---|---|
| [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k), 3,261 overhead photos | Food for the made-up halls | CC BY 4.0 |
| [FLIC](https://doi.org/10.3390/app16115465), 401 trays from an Italian canteen, before and after eating | First 11 days for design, last 11 for the final score | CC BY 4.0 |
| [LeFood-Set](https://data.mendeley.com/datasets/cchsk79jkt), 524 Indonesian dishes, before and after eating | Final score only | CC BY 4.0 |
| [Food Portion Benchmark](https://huggingface.co/datasets/issai/Food_Portion_Benchmark), 235 set meals from Kazakhstan, seen from above | Final score only, never for training or on the website | CC BY-NC 4.0, not for commercial use |

## Run It

```bash
uv sync --all-groups
uv run python scripts/download.py
uv run python scripts/download.py --lefood-zip path/to/the.zip   # that site only lets people download
uv run python scripts/read_photos.py
uv run python scripts/make_kitchens.py
uv run python scripts/read_canteens.py
uv run python scripts/train.py
uv run python scripts/mix.py
uv run python scripts/tune.py
uv run python scripts/score.py canteen-late canteen-late-full --draws 100
uv run python scripts/score.py lefood lefood-full --draws 40
uv run python scripts/score.py fpb-full --draws 100
uv run python scripts/pick_trays.py canteen-late canteen-late-full --draws 100
uv run python scripts/pick_trays.py lefood lefood-full --draws 40
uv run python scripts/summarize.py both canteen-late canteen-late-full lefood lefood-full fpb-full
uv run python scripts/build_site.py
```

Training takes about 10 minutes on a MacBook. Everything rests between steps to keep a laptop cool.

### Tests

`uv run pytest` runs the scripts the way a reader would, checks that the numbers in this file and on the website are the ones in `results/`, and tests the parts from the inside. `npm test` checks that the website gives the same numbers as Python. `uv run python scripts/plant_bugs.py` breaks one line at a time in a copy of the code and checks that the tests notice.
