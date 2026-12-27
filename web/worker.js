// Reads photos with the image model, away from the page so that it stays responsive.
import * as ort from "./ort/ort.wasm.min.mjs";

ort.env.wasm.numThreads = 1; // more threads need special headers, and one keeps a laptop cool
ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;

let session;

async function fetchWithProgress(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} did not load`);
  const parts = [];
  let size = 0;
  const total = Number(response.headers.get("x-size")) || 24e6;
  const reader = response.body.getReader();
  for (let part = await reader.read(); !part.done; part = await reader.read()) {
    parts.push(part.value);
    size += part.value.length;
    postMessage({ loading: Math.min(size / total, 1) });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function start() {
  session ??= fetchWithProgress("eye.onnx").then((bytes) =>
    ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }));
  return session.catch((error) => {
    session = undefined; // so that the next photo tries again
    throw error;
  });
}

onmessage = async ({ data: { id, pixels, height, width } }) => {
  try {
    const eye = await start();
    const photo = new ort.Tensor("float32", pixels, [height, width, 3]);
    const { patches } = await eye.run({ photo });
    postMessage({ id, patches: patches.data, size: patches.dims.at(-1) });
  } catch (error) {
    postMessage({ id, error: String(error?.message ?? error) });
  }
};
