import assert from "node:assert/strict";
import { test } from "node:test";

import { asCsv, couldNotOpen } from "../../web/words.js";

test("names cannot break the table or run as a formula", () => {
  const rows = [["photo", "grams"], ["a.jpg", 12], ['a, "b"\nc.jpg', 0.5], ["=1+1.jpg", 3], ["-5.jpg", -5]];
  assert.equal(asCsv(rows), 'photo,grams\na.jpg,12\n"a, ""b""\nc.jpg",0.5\n\'=1+1.jpg,3\n\'-5.jpg,-5');
  assert.equal(asCsv([["@x"], ["+x"], ["a\rb"], ["x=1"]]), '\'@x\n\'+x\n"a\rb"\nx=1');
});

test("a folder full of wrong files gives a short note", () => {
  assert.equal(couldNotOpen(["a.txt"]), "Could not open a.txt. Use JPEG, PNG or WebP photos.");
  assert.match(couldNotOpen(["a", "b", "c"]), /open a, b, c\. /);
  assert.match(couldNotOpen(Array.from({ length: 60 }, (_, i) => `n${i}`)), /open n0, n1, n2 and 57 more\. /);
});
