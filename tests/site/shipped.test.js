// The models that are on the website, asked odd things: whatever people type, the answers must make sense.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { centre, describe, estimate, nextToWeigh, spreadOut } from "../../web/adapt.js";

const models = JSON.parse(readFileSync(new URL("../../web/models.json", import.meta.url)));
const SIZE = models[0].describe.norm.scale.length;

/** The same random numbers every time. */
function dice(seed) {
  return () => {
    seed = (seed * 48271) % 2147483647;
    return seed / 2147483647;
  };
}
const photo = (roll, patches = 192) =>
  Float32Array.from({ length: patches * SIZE }, () => 12 * (roll() + roll() + roll() - 1.5));
const photos = (count, seed = 7) => {
  const roll = dice(seed);
  return Array.from({ length: count }, () => photo(roll));
};
const pointsOf = (list) => {
  const patches = centre(list, SIZE);
  return models.map((model) => patches.map((one) => describe(model.describe, one)));
};
const makeSense = (found) => {
  for (const { grams, spread } of found) {
    assert.ok(Number.isFinite(grams) && grams >= 0, `${grams} g`);
    assert.ok(Number.isFinite(spread) && spread > 0, `${spread} g around it`);
  }
};
const TEN = pointsOf(photos(10));

test("one tray, sixty trays, equal trays and empty photos all get an estimate", () => {
  const same = photos(1)[0];
  const blank = new Float32Array(192 * SIZE);
  for (const list of [photos(1), photos(60), [same, same, same], [blank, blank], [blank, ...photos(3)]]) {
    const points = pointsOf(list);
    makeSense(estimate(models, points, []));
    makeSense(estimate(models, points, [{ index: 0, grams: 120 }]));
    makeSense(estimate(models, points, list.map((_, index) => ({ index, grams: 40 * index }))));
  }
});

test("empty trays, very heavy ones and wild mixes do not break it", () => {
  for (const weights of [[0], [5000], [0, 0, 0, 0, 0], [5000, 5000, 5000], [0, 5000, 0, 5000], [0.5, 1e-9]]) {
    makeSense(estimate(models, TEN, weights.map((grams, index) => ({ index, grams }))));
  }
});

test("photos that differ in nothing get the same estimate", () => {
  const [one, other] = photos(2);
  const found = estimate(models, pointsOf([one, other, one]), [{ index: 1, grams: 80 }]);
  assert.ok(Math.abs(found[0].grams - found[2].grams) < 1e-6);
});

test("the order of typing makes no difference, and a deleted weight leaves no trace", () => {
  const weighed = [[3, 200], [7, 40], [1, 95]].map(([index, grams]) => ({ index, grams }));
  const one = estimate(models, TEN, weighed);
  const other = estimate(models, TEN, [...weighed].reverse());
  one.forEach(({ grams, spread }, i) => {
    assert.ok(Math.abs(grams - other[i].grams) < 1e-6 && Math.abs(spread - other[i].spread) < 1e-6);
  });
  assert.deepEqual(estimate(models, TEN, []), estimate(models, TEN, weighed.slice(0, 0)));
});

test("heavier trays on the scale raise the others", () => {
  const sum = (grams) => estimate(models, TEN, [0, 1, 2, 3].map((index) => ({ index, grams })))
    .slice(4).reduce((total, tray) => total + tray.grams, 0);
  assert.ok(sum(50) < sum(200) && sum(200) < sum(800));
});

test("the estimate of a weighed tray moves to its weight", () => {
  const before = estimate(models, TEN, [])[2].grams;
  const after = estimate(models, TEN, [{ index: 2, grams: before + 300 }])[2].grams;
  assert.ok(after > before + 100 && after < before + 330);
});

test("it asks for every tray once and then stops", () => {
  const weighed = [];
  for (let i = 0; i < 10; i++) {
    const index = nextToWeigh(models, TEN, weighed);
    assert.ok(!weighed.some((tray) => tray.index === index) && index >= 0 && index < 10);
    weighed.push({ index, grams: 60 });
  }
  assert.equal(nextToWeigh(models, TEN, weighed), null);
});

test("the first trays to weigh cover the range from the start", () => {
  assert.deepEqual(spreadOut(8).slice(0, 4), [4, 2, 6, 1]);
  for (let count = 0; count < 70; count++) {
    assert.deepEqual([...spreadOut(count)].sort((a, b) => a - b), Array.from({ length: count }, (_, i) => i));
  }
});

test("another light in the whole room changes nothing, and the photos stay as they were", () => {
  const list = photos(4);
  const copy = list.map((one) => one.slice());
  const lit = list.map((one) => one.map((value, i) => value + (i % SIZE) / 10));
  const [plain, other] = [list, lit].map((set) => estimate(models, pointsOf(set), []));
  plain.forEach(({ grams }, i) => assert.ok(Math.abs(grams - other[i].grams) < 0.5));
  assert.deepEqual(list, copy);
});

test("sixty trays are worked out fast enough to type along", () => {
  const points = pointsOf(photos(60));
  const weighed = Array.from({ length: 40 }, (_, index) => ({ index, grams: 5 * index }));
  const began = performance.now();
  estimate(models, points, weighed);
  nextToWeigh(models, points, weighed);
  assert.ok(performance.now() - began < 200);
});
