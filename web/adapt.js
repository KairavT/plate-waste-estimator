// The adapting model in the browser: the same sums as prepare, looks, Closed and light_to_heavy in Python.
// A photo arrives here as patches from the image model, so there is nothing heavy to do.

const UNIT = 100;
const softplus = (x, beta = 1) =>
  beta * x > 30 ? x : Math.log1p(Math.exp(beta * x)) / beta;
const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
const timesMatrix = (row, matrix) => matrix[0].map((_, c) => row.reduce((s, v, r) => s + v * matrix[r][c], 0));

/** The bell curve's share below x, for the smooth step the models were trained with. */
function below(x) {
  const t = 1 / (1 + Math.abs(x) / (2 * Math.SQRT2));
  const terms = [0.17087277, -0.82215223, 1.48851587, -1.13520398, 0.27886807, -0.18628806,
    0.09678418, 0.37409196, 1.00002368, -1.26551223];
  const tail = 0.5 * t * Math.exp(terms.reduce((sum, term) => sum * t + term, 0) - (x * x) / 2);
  return x >= 0 ? 1 - tail : tail;
}

/** What each photo shows beyond what all photos of the room have in common. `photos` holds one flat
 * list of patches per photo, `size` numbers for each patch. */
export function centre(photos, size) {
  const middle = new Float64Array(size);
  let count = 0;
  for (const photo of photos) {
    for (let i = 0; i < photo.length; i++) middle[i % size] += photo[i];
    count += photo.length / size;
  }
  return photos.map((photo) => photo.map((value, i) => value - middle[i % size] / count));
}

/** One photo in a few numbers that add up over its patches, as `Describe` does. */
export function describe({ norm, first, second }, patches) {
  const size = norm.scale.length;
  const sums = second.shift.map(() => 0);
  const patch = new Float64Array(size);
  for (let start = 0; start < patches.length; start += size) {
    let mean = 0;
    for (let i = 0; i < size; i++) mean += patches[start + i] / size;
    let variance = 0;
    for (let i = 0; i < size; i++) variance += (patches[start + i] - mean) ** 2 / size;
    const spread = Math.sqrt(variance + 1e-5);
    for (let i = 0; i < size; i++) {
      patch[i] = ((patches[start + i] - mean) / spread) * norm.scale[i] + norm.shift[i];
    }
    const hidden = first.weights.map((row, h) => {
      const x = dot(row, patch) + first.shift[h];
      return x * below(x);
    });
    second.weights.forEach((row, s) => (sums[s] += dot(row, hidden) + second.shift[s]));
  }
  return [...sums.map((sum) => sum / 100), 0.1];
}

/** The average patch of each photo, in units of how much they differ in this room. */
export function looks(photos, size) {
  const whole = photos.map((photo) => {
    const sums = new Float64Array(size);
    photo.forEach((value, i) => (sums[i % size] += value));
    return sums.map((sum) => (sum * size) / photo.length);
  });
  const all = whole.flatMap((row) => [...row]);
  const mean = all.reduce((sum, value) => sum + value, 0) / all.length;
  const spread = Math.sqrt(all.reduce((sum, value) => sum + (value - mean) ** 2, 0) / all.length);
  return whole.map((row) => row.map((value) => value / (spread + 1e-6)));
}

/** Everything the models need to know about the photos of one room. `photos` holds one flat list of
 * patches per photo, `size` numbers for each patch. */
export function read(models, photos, size) {
  const patches = centre(photos, size);
  return {
    points: models.map((model) => patches.map((photo) => describe(model.describe, photo))),
    looks: looks(patches, size),
  };
}

/** How far the grams of two trays go together for reasons that practice cannot know: everything here
 * may be heavier, and trays that look alike weigh alike. */
function alike({ size, bend, level }, a, b) {
  const far = a.reduce((sum, value, i) => sum + (value - b[i]) ** 2, 0) / a.length;
  return level ** 2 + size ** 2 * Math.exp(-far / bend);
}

/** Lower triangle L with L Lᵀ = matrix. */
function cholesky(matrix) {
  const lower = matrix.map((row) => row.map(() => 0));
  for (let r = 0; r < matrix.length; r++) {
    for (let c = 0; c <= r; c++) {
      let left = matrix[r][c];
      for (let k = 0; k < c; k++) left -= lower[r][k] * lower[c][k];
      lower[r][c] = r === c ? Math.sqrt(left) : left / lower[c][c];
    }
  }
  return lower;
}

/** x with L x = b. */
function solve(lower, b) {
  const x = [];
  for (let r = 0; r < b.length; r++) {
    let left = b[r];
    for (let c = 0; c < r; c++) left -= lower[r][c] * x[c];
    x.push(left / lower[r][r]);
  }
  return x;
}

const errorAt = (model, grams) =>
  softplus(model.noise[0]) + softplus(model.noise[1]) * Math.max(grams, 0);

/** Everything about the weighed trays that does not depend on the photo being asked about. */
function learn(model, points, looks, weighed) {
  const roots = points.map((point) => timesMatrix(point, model.varies));
  const usual = points.map((point) => dot(point, model.usual));
  const known = weighed.map(({ index }) => index);
  const together = (a, b) => dot(roots[a], roots[b]) + alike(model.own, looks[a], looks[b]);
  const shared = known.map((a, i) =>
    known.map((b, j) => together(a, b) + (i === j ? errorAt(model, weighed[i].grams / UNIT) ** 2 : 0)));
  const lower = cholesky(shared);
  const missed = solve(lower, weighed.map(({ index, grams }) => grams / UNIT - usual[index]));
  const halves = roots.map((_, i) => solve(lower, known.map((other) => together(other, i))));
  const means = halves.map((half, i) => softplus(usual[i] + dot(half, missed), 8));
  const total = missed.reduce((sum, value) => sum + value ** 2, 0);
  const surprise = (model.belief + total) / (model.belief + missed.length);
  const open = roots.map((_, i) => together(i, i) - dot(halves[i], halves[i]));
  return { open, means, surprise };
}

/** Grams and spread for every photo, averaged over the models. `photos` is from `read`, and `weighed`
 * lists the photos whose grams are known. */
export function estimate(models, { points, looks }, weighed) {
  const each = models.map((model, m) => {
    const { open, means, surprise } = learn(model, points[m], looks, weighed);
    const variances = open.map((left, i) => surprise *
      (Math.max(left, 1e-6) + errorAt(model, means[i]) ** 2));
    return { means, variances };
  });
  return points[0].map((_, i) => {
    const mean = each.reduce((sum, { means }) => sum + means[i], 0) / each.length;
    const variance = each.reduce(
      (sum, { means, variances }) => sum + variances[i] + (means[i] - mean) ** 2, 0) / each.length;
    return { grams: UNIT * mean, spread: UNIT * Math.sqrt(variance) };
  });
}

/** The numbers below `count`, the middle one first and then always halfway between earlier ones. */
export function spreadOut(count) {
  const order = new Set();
  for (let step = 2; order.size < count; step *= 2) {
    for (let part = 1; part < step; part += 2) order.add(Math.floor((part * count) / step));
    if (step > count) for (let number = 0; number < count; number++) order.add(number);
  }
  return [...order];
}

/** The photo to weigh next, or null if all are known. Going by the first estimates it takes a middle
 * tray, then a light and a heavy one, and so on, so that the weighed trays cover the whole range. */
export function nextToWeigh(models, photos, weighed) {
  const first = estimate(models, photos, []).map(({ grams }) => grams);
  const ranked = first.map((_, i) => i).sort((a, b) => first[a] - first[b]);
  const done = new Set(weighed.map(({ index }) => index));
  return spreadOut(ranked.length).map((rank) => ranked[rank]).find((i) => !done.has(i)) ?? null;
}
