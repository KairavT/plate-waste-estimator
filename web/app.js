// The page: open photos of trays, estimate what is left on them, learn from the ones weighed.

import { estimate, nextToWeigh, read } from "./adapt.js";
import { asCsv, couldNotOpen } from "./words.js";

const HEIGHT = 336;
const WIDTH = 448;
const MOST = 60;
const REACH = 1.2816; // 8 times in 10 the truth should be this many spreads away or less
const $ = (id) => document.getElementById(id);
const state = { models: null, trays: [], photos: null, picked: null, suggested: null, waiting: new Map(),
  asked: 0, worker: null, batch: 0 };

function make(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

// reading photos

/** The whole photo in a 4:3 frame, the way the practice photos were prepared. */
function framed(bitmap) {
  const canvas = new OffscreenCanvas(WIDTH, HEIGHT);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.fillStyle = "rgb(124, 116, 104)";
  context.fillRect(0, 0, WIDTH, HEIGHT);
  context.imageSmoothingQuality = "high";
  context.translate(WIDTH / 2, HEIGHT / 2);
  const tall = bitmap.height > bitmap.width;
  if (tall) context.rotate(-Math.PI / 2);
  const [long, short] = tall ? [bitmap.height, bitmap.width] : [bitmap.width, bitmap.height];
  const scale = Math.min(WIDTH / long, HEIGHT / short);
  const [w, h] = [bitmap.width * scale, bitmap.height * scale];
  context.drawImage(bitmap, -w / 2, -h / 2, w, h);
  const { data } = context.getImageData(0, 0, WIDTH, HEIGHT);
  const pixels = new Float32Array(WIDTH * HEIGHT * 3);
  for (let i = 0, j = 0; i < data.length; i += 4) {
    pixels[j++] = data[i];
    pixels[j++] = data[i + 1];
    pixels[j++] = data[i + 2];
  }
  return pixels;
}

function askWorker(pixels) {
  if (!state.worker) {
    state.worker = new Worker("worker.js", { type: "module" });
    state.worker.onmessage = ({ data }) => {
      if ("loading" in data) return showLoading(data.loading);
      const { resolve, reject } = state.waiting.get(data.id);
      state.waiting.delete(data.id);
      if (data.error) reject(new Error(data.error));
      else resolve({ patches: data.patches, size: data.size });
    };
    state.worker.onerror = () => {
      for (const { reject } of state.waiting.values()) reject(new Error("The model stopped."));
      state.waiting.clear();
      state.worker = null;
    };
  }
  const id = state.asked++;
  return new Promise((resolve, reject) => {
    state.waiting.set(id, { resolve, reject });
    state.worker.postMessage({ id, pixels, height: HEIGHT, width: WIDTH }, [pixels.buffer]);
  });
}

function showLoading(share) {
  if (share === 1) return;
  $("status").textContent = `Getting the image model, ${Math.round(share * 100)}%`;
  showDone(share);
}

/** The bar shows how far the reading is, and goes away with null. */
function showDone(share) {
  $("done").hidden = share === null;
  $("done").style.setProperty("--done", share ?? 0);
}

/** `files` are { name, blob, grams }. Replaces what was open, unless nothing can be read. */
async function open(files) {
  const batch = ++state.batch;
  showMessage("");
  const extra = files.length - MOST;
  const chosen = files.slice(0, MOST);
  const trays = [];
  const failed = [];
  let stopped = false;
  for (const [i, { name, blob, grams }] of chosen.entries()) {
    $("status").textContent = `Reading photo ${i + 1} of ${chosen.length}`;
    showDone(i / chosen.length);
    const bitmap = await createImageBitmap(blob).catch(() => null);
    if (batch !== state.batch) return;
    if (!bitmap) {
      failed.push(name);
      continue;
    }
    const answer = await askWorker(framed(bitmap)).catch(() => null);
    bitmap.close();
    if (batch !== state.batch) return;
    if (!answer) {
      stopped = true; // the other photos need the same model
      break;
    }
    trays.push({ name, blob, ...answer, known: grams, grams: null, empty: false });
  }
  showDone(null);
  if (trays.length) replaceTrays(trays);
  const count = trays.length === 1 ? "1 photo" : `${trays.length} photos`;
  $("status").textContent = trays.length ? `${count} read` : "";
  const notes = [];
  if (stopped) notes.push("The image model did not load. Check your connection and try again.");
  if (failed.length) notes.push(couldNotOpen(failed));
  if (extra > 0) notes.push(`Only the first ${MOST} photos were read.`);
  showMessage(notes.join(" "));
}

/** What the photos have in common, the room and the plates, only shows once all are read. */
function replaceTrays(trays) {
  for (const tray of state.trays) URL.revokeObjectURL(tray.url);
  $("trays").replaceChildren();
  state.photos = read(state.models, trays.map((tray) => tray.patches), trays[0].size);
  state.trays = trays;
  for (const tray of trays) {
    tray.url = URL.createObjectURL(tray.blob);
    addToList(tray);
  }
  state.picked = trays[0];
  update();
  pick(trays[state.suggested]);
  $("choose").textContent = "Other photos";
  document.body.classList.add("open"); // the start of the page shrinks to a menu
}

function showMessage(text) {
  $("message").textContent = text;
}

// the trays

/** A frame in the strip with the tray's photo and grams. Pressing it shows the tray large. */
function addToList(tray) {
  tray.says = make("span", { class: "grams" });
  tray.range = make("span", { class: "unseen" });
  tray.button = make("button", { type: "button", title: tray.name },
    make("img", { src: tray.url, alt: "" }),
    make("span", { class: "unseen" }, tray.name), tray.says, tray.range);
  tray.button.addEventListener("click", () => {
    pick(tray);
    if (tray.known === undefined && matchMedia("(hover: hover)").matches) $("grams").focus({ preventScroll: true });
  });
  $("trays").append(make("li", {}, tray.button));
}

function pick(tray) {
  state.picked.button.removeAttribute("aria-current");
  tray.button.setAttribute("aria-current", "true");
  state.picked = tray;
  $("photo").src = tray.url;
  $("name").textContent = $("name").title = tray.name;
  const [strip, frame] = [$("trays"), tray.button.parentElement];
  strip.scrollTo({ left: frame.offsetLeft - (strip.clientWidth - frame.clientWidth) / 2 });
  $("grams").value = tray.grams ?? "";
  const ours = tray.known !== undefined; // sample trays were weighed long ago, so nothing to type
  for (const part of document.querySelectorAll("[data-own-trays]")) part.hidden = ours;
  $("grams").disabled = ours;
  $("grams").removeAttribute("aria-invalid");
  showPicked();
}

function showPicked() {
  const tray = state.picked;
  const ours = tray.known !== undefined;
  const open = tray.grams === null;
  $("says").textContent = tray.empty ? "Empty" : `${whole(open ? tray.camera : tray.grams)} g`;
  $("detail").textContent = open ? `likely ${whole(tray.low)} to ${whole(tray.high)} g`
    : `${ours ? "real weight, the" : "the"} camera said ${whole(tray.camera)} g`;
  $("station").classList.toggle("known", !open);
  $("empty").hidden = ours || !open;
  $("go").textContent = ours && open ? "Show its real weight"
    : state.suggested === null ? "All weighed" : "Next tray";
}

/** Anyone can see that a tray is empty, and it teaches the model what leftovers do not look like. */
function markEmpty() {
  const tray = state.picked;
  tray.grams = 0;
  tray.empty = true;
  $("grams").value = 0;
  $("grams").removeAttribute("aria-invalid");
  update();
  $("go").focus({ preventScroll: true }); // the button that was pressed is gone
}

function type() {
  const input = $("grams");
  const grams = input.value.trim() === "" ? null : Number(input.value);
  const wrong = input.validity.badInput || (grams !== null && !(grams >= 0 && grams <= 5000));
  input.setAttribute("aria-invalid", String(wrong));
  state.picked.grams = wrong ? null : grams;
  state.picked.empty = false;
  update();
}

/** The one button: it shows what a sample tray really weighed, and then goes on to the next tray. */
function go() {
  const tray = state.picked;
  if (tray.grams === null && tray.known !== undefined) {
    tray.grams = tray.known;
    update();
  } else if (state.suggested !== null) {
    pick(state.trays[state.suggested]);
    if (state.picked.known === undefined) $("grams").focus({ preventScroll: true });
  }
}

const whole = (value) => Math.round(value).toLocaleString("en");

function update() {
  const { trays, models, photos } = state;
  const weighed = trays.flatMap(({ grams }, index) => (grams === null ? [] : [{ index, grams }]));
  const found = estimate(models, photos, weighed);
  state.suggested = nextToWeigh(models, photos, weighed);
  let sum = 0;
  trays.forEach((tray, i) => {
    const known = tray.grams !== null;
    if (!known) { // what it said last before the weighing stays, to compare
      const { grams, spread } = found[i];
      Object.assign(tray, { camera: grams, low: Math.max(0, grams - REACH * spread), high: grams + REACH * spread });
    }
    sum += known ? tray.grams : tray.camera;
    tray.button.classList.toggle("known", known);
    tray.says.textContent = `${whole(known ? tray.grams : tray.camera)} g`;
    tray.range.textContent = tray.empty ? "marked empty" : known ? "weighed"
      : `likely ${whole(tray.low)} to ${whole(tray.high)}`;
  });
  $("total").textContent = `${whole(sum)} g`;
  const count = weighed.length;
  $("basis").textContent =
    `left on ${trays.length === 1 ? "1 tray" : `${trays.length} trays`}, ` +
    (count ? `${count} ${trays.some((tray) => tray.empty) ? "weighed or empty" : "weighed"}` : "none weighed yet");
  for (const part of document.querySelectorAll("[data-needs-photos]")) part.hidden = false;
  showPicked();
}

function save() {
  const weighed = state.trays.flatMap(({ grams }, index) => (grams === null ? [] : [{ index, grams }]));
  const found = estimate(state.models, state.photos, weighed);
  const rows = [["photo", "grams", "low", "high", "weighed"]];
  state.trays.forEach((tray, i) => {
    const { grams, spread } = found[i];
    const row = tray.grams !== null
      ? [tray.grams, tray.grams, tray.grams, tray.empty ? "marked empty" : "yes"]
      : [grams, Math.max(0, grams - REACH * spread), grams + REACH * spread].map(Math.round).concat("no");
    rows.push([tray.name, ...row]);
  });
  const link = make("a", { download: "food-left.csv",
    href: URL.createObjectURL(new Blob([asCsv(rows)], { type: "text/csv" })) });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// starting up

async function openSample() {
  const batch = ++state.batch; // photos picked while the sample is on its way win over it
  showMessage("");
  $("status").textContent = "Getting the sample";
  try {
    const list = await (await fetch("sample/trays.json")).json();
    const files = await Promise.all(list.map(async ({ name, grams }) => ({
      name, grams, blob: await (await fetch(`sample/${name}`)).blob(),
    })));
    if (batch === state.batch) await open(files);
  } catch {
    if (batch !== state.batch) return;
    $("status").textContent = "";
    showMessage("The sample did not load. Check your connection and try again.");
  }
}

function openPicked(files) {
  if (files.length && state.models) open(files.map((file) => ({ name: file.name, blob: file })));
}

function acceptDrops() {
  const hasFile = (event) => event.dataTransfer?.types.includes("Files");
  const highlight = (on) => document.body.classList.toggle("over", on);
  addEventListener("dragover", (event) => {
    if (!hasFile(event)) return;
    event.preventDefault();
    highlight(true);
  });
  addEventListener("dragleave", (event) => {
    if (!event.relatedTarget) highlight(false);
  });
  addEventListener("drop", (event) => {
    if (!hasFile(event)) return;
    event.preventDefault();
    highlight(false);
    openPicked([...event.dataTransfer.files]);
  });
}

async function start() {
  $("entry").addEventListener("submit", (event) => event.preventDefault());
  $("file").addEventListener("change", () => {
    const files = [...$("file").files];
    $("file").value = "";
    openPicked(files);
  });
  $("use-sample").addEventListener("click", openSample);
  $("save").addEventListener("click", save);
  $("grams").addEventListener("input", type);
  $("empty").addEventListener("click", markEmpty);
  $("station").addEventListener("submit", (event) => {
    event.preventDefault();
    go();
  });
  acceptDrops();
  try {
    const response = await fetch("models.json");
    if (!response.ok) throw new Error();
    state.models = await response.json();
    $("entry").inert = false;
  } catch {
    showMessage("The page did not load fully. Check your connection and reload it.");
  }
}

start();
