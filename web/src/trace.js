export function handoffDetail(handed) {
  if (handed == null || handed === "") return "";
  if (typeof handed === "string") return handed;
  if (Array.isArray(handed)) return handed.filter(Boolean).join("、");
  const points = Array.isArray(handed.points) ? handed.points : [];
  const lines = [];
  for (const point of points) {
    const place = [point.new_chapter || point.old_chapter, point.new_section || point.old_section]
      .filter(Boolean)
      .join(" ");
    if (place) lines.push(place);
    if (point.new_text) lines.push(point.new_text);
    if (point.old_text) lines.push(point.old_text);
  }
  const sources = Array.isArray(handed.sources) ? handed.sources.filter(Boolean) : [];
  if (sources.length) lines.push(sources.join("、"));
  return lines.join("\n");
}

export function alignTraces(messages, traces) {
  const aligned = (messages || []).map(() => null);
  const rows = traces || [];
  let cursor = rows.length - 1;
  for (let index = aligned.length - 1; index >= 0 && cursor >= 0; index -= 1) {
    if (messages[index].role !== "assistant") continue;
    const question = questionBefore(messages, index);
    if (question == null) continue;
    if (rows[cursor].query !== question) continue;
    aligned[index] = rows[cursor];
    cursor -= 1;
  }
  return aligned;
}

function questionBefore(messages, index) {
  for (let i = index - 1; i >= 0; i -= 1) {
    if (messages[i].role === "assistant") return null;
    if (messages[i].role === "user") return messages[i].content;
  }
  return null;
}
