// Text that leaves the page: the saved table and the note about files that would not open.

/** One cell. Names that a spreadsheet would run as a formula get an apostrophe in front. */
function cell(value) {
  let text = String(value);
  if (typeof value === "string" && /^[=+\-@\t\r]/.test(text)) text = `'${text}`;
  return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

export const asCsv = (rows) => rows.map((row) => row.map(cell).join(",")).join("\n");

/** Names the first few files, so that a folder full of the wrong kind does not fill the page. */
export function couldNotOpen(names, most = 3) {
  const more = names.length - most;
  const shown = names.slice(0, most).join(", ") + (more > 0 ? ` and ${more} more` : "");
  return `Could not open ${shown}. Use JPEG, PNG or WebP photos.`;
}
