// The browser has to give the same numbers as Python, which wrote expected.json.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { estimate, nextToWeigh, read } from "../../web/adapt.js";

const cases = JSON.parse(readFileSync(new URL("expected.json", import.meta.url)));
const close = (a, b, slack) => assert.ok(Math.abs(a - b) <= slack, `${a} is not ${b}`);

test("grams, spreads and the next tray match Python", () => {
  let checked = 0;
  for (const one of cases) {
    const photos = read(one.models, one.photos, 6);
    estimate(one.models, photos, one.weighed).forEach(({ grams, spread }, i) => {
      close(grams, one.grams[i], 0.02);
      close(spread, one.spreads[i], 0.05);
      checked += 1;
    });
    assert.equal(nextToWeigh(one.models, photos, one.weighed), one.next);
  }
  assert.ok(checked > 100);
});

test("asks for nothing when every tray is weighed", () => {
  const photos = read(cases[0].models, cases[0].photos, 6);
  const all = cases[0].photos.map((_, index) => ({ index, grams: 50 }));
  assert.equal(nextToWeigh(cases[0].models, photos, all), null);
});
