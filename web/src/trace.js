export function handoffTitle(handoff) {
  const role = handoff?.role || "";
  const tool = handoff?.tool || "";
  const core = tool ? `${role} · ${tool}` : role;
  if (role === "确认人") return core;
  const by = handoff?.by === "规则" || handoff?.by === "模型" ? `${handoff.by} · ` : "";
  const skipped = handoff?.executed === false ? " · 未执行" : "";
  const remote = handoff?.via === "mcp"
    && handoff?.executed === true
    && role !== "协调者"
    && role !== "核对专员"
    ? " · 经 MCP"
    : "";
  return `${by}${core}${skipped}${remote}`;
}

export function usageLine(steps) {
  /** 一行提问的花费汇总。没有模型调用时不显示整块。 */
  const usage = steps?.usage;
  if (!usage || typeof usage !== "object") return "";
  const calls = Number(usage.model_calls);
  if (!Number.isFinite(calls) || calls <= 0) return "";
  const parts = [`模型调用 ${calls} 次`];
  const tokens = Number(usage.tokens);
  if (Number.isFinite(tokens)) parts.push(`Token 合计 ${tokens}`);
  const elapsed = formatElapsed(usage.elapsed_ms);
  if (elapsed) parts.push(`耗时合计 ${elapsed}`);
  return parts.join(" · ");
}

export function formatElapsed(ms) {
  /** 毫秒转成人能读的形式：小于一秒写 840ms，否则写 1.2s。负数与坏值不显示。 */
  if (ms === null || ms === undefined || ms === "") return "";
  const value = Number(ms);
  if (!Number.isFinite(value) || value < 0) return "";
  if (value < 1000) return `${Math.round(value)}ms`;
  return `${(value / 1000).toFixed(1)}s`;
}

export function promptVersionLabel(value) {
  /** 版本串直接显示；`unregistered` 翻成一句能看懂的话。 */
  const text = typeof value === "string" ? value.trim() : "";
  if (!text) return "";
  return text === "unregistered" ? "提示词未登记" : text;
}

export function handoffNote(handoff) {
  const lines = [];
  const reason = typeof handoff?.reason === "string" ? handoff.reason.trim() : "";
  if (reason) lines.push(reason);

  // 第二行放观测字段：耗时、模型、提示词版本、Token。缺哪个就跳过哪个，
  // 不留「模型 」这种只有一个标签的空项。
  const facts = [];
  const elapsed = formatElapsed(handoff?.elapsed_ms);
  if (elapsed) facts.push(`耗时 ${elapsed}`);
  const model = typeof handoff?.model === "string" ? handoff.model.trim() : "";
  if (model) facts.push(`模型 ${model}`);
  const version = promptVersionLabel(handoff?.prompt_version);
  if (version) facts.push(`提示词 ${version}`);
  const tokens = handoff?.tokens;
  if (typeof tokens === "number") facts.push(`Token ${tokens}`);
  if (facts.length) lines.push(facts.join(" · "));

  return lines.join("\n");
}

export function handoffArgumentLines(arguments_) {
  if (!arguments_ || typeof arguments_ !== "object" || Array.isArray(arguments_)) return [];
  return Object.keys(arguments_).map((key) => `${key}：${arguments_[key]}`);
}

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

export function conflictSides(answer, segments) {
  const text = String(answer || "");
  if (!text.includes("两边不一致")) return null;
  const pieces = text.split(/(\n\n参考来源：[^\n]*)/);
  const sides = [];
  for (let index = 0; index < pieces.length; index += 1) {
    let body = pieces[index];
    let source = "";
    if (index + 1 < pieces.length && pieces[index + 1].startsWith("\n\n参考来源：")) {
      source = pieces[index + 1].replace(/^\n\n参考来源：/, "").trim();
      index += 1;
    }
    body = body.replaceAll("两边不一致。", "").replaceAll("两边不一致", "").trim();
    if (!body || !source) continue;
    sides.push({ body, source });
  }
  if (sides.length < 2) return null;
  const rows = Array.isArray(segments) ? segments : [];
  return sides.map((side, index) => {
    const row = rows[index] || {};
    return {
      body: side.body,
      source: side.source,
      id: row.id || "",
      chapter: row.chapter || "",
      version: row.version,
    };
  });
}

export function namedRetrievals(steps) {
  const handoffs = Array.isArray(steps?.handoffs) ? steps.handoffs : [];
  return handoffs.filter((item) => (
    item?.role === "检索专员"
    && item?.executed === true
    && typeof item?.arguments?.filename === "string"
    && item.arguments.filename.trim()
  ));
}

function peelSegmentMarkers(answer) {
  let text = String(answer || "").replace(/\s+$/, "");
  let truncated = false;
  if (text.endsWith("这次只查了前几段")) {
    truncated = true;
    text = text.slice(0, -"这次只查了前几段".length).trim();
  }
  const conflict = text.includes("两边不一致");
  if (conflict) {
    text = text.replaceAll("两边不一致。", "").replaceAll("两边不一致", "").trim();
  }
  return { text, truncated, conflict };
}

function segmentBlocks(text) {
  const pieces = text.split(/(\n\n参考来源：[^\n]*)/);
  const blocks = [];
  for (let index = 0; index < pieces.length; index += 1) {
    let chunk = pieces[index];
    let source = "";
    if (index + 1 < pieces.length && pieces[index + 1].startsWith("\n\n参考来源：")) {
      source = pieces[index + 1].replace(/^\n\n参考来源：/, "").trim();
      index += 1;
    }
    const parts = chunk.split(/\n\n/).map((item) => item.trim()).filter(Boolean);
    if (source) blocks.push({ body: parts.join("\n\n"), source });
    else parts.forEach((part) => blocks.push({ body: part, source: "" }));
  }
  return blocks.filter((item) => item.body);
}

function segmentChapter(body, source, filename, steps) {
  const handoffs = Array.isArray(steps?.handoffs) ? steps.handoffs : [];
  const checks = handoffs.filter((item) => item?.role === "核对专员" && item?.handed === "通过对齐");
  const segments = checks.length ? checks[checks.length - 1].segments || [] : [];
  const matched = segments.find((item) => (
    item?.chapter && item?.text && body.includes(String(item.text).trim())
  ));
  if (matched) return String(matched.chapter).trim();
  if (!source.startsWith(filename)) return "";
  return source.slice(filename.length).trim().replace(/^第\d+版\s*/, "").replace(/\s*第\d+页$/, "").trim();
}

export function answerSegments(answer, steps) {
  const retrievals = namedRetrievals(steps);
  const peeled = peelSegmentMarkers(answer);
  const named = retrievals.length >= 2 || (retrievals.length === 1 && peeled.truncated);
  if (!named) return null;
  const blocks = segmentBlocks(peeled.text);
  if (blocks.length !== retrievals.length) return null;
  const segments = [];
  for (let index = 0; index < retrievals.length; index += 1) {
    const filename = retrievals[index].arguments.filename;
    const block = blocks[index];
    const missed = block.body.startsWith("未找到：");
    if (missed && block.body !== `未找到：${filename}`) return null;
    if (!missed && block.source && !block.source.startsWith(filename)) return null;
    const chapter = missed ? "" : segmentChapter(block.body, block.source, filename, steps);
    segments.push({
      filename,
      title: chapter ? `${filename} ${chapter}` : filename,
      body: block.body,
      source: missed ? "" : block.source,
    });
  }
  return { conflict: peeled.conflict, truncated: peeled.truncated, segments };
}

export function retryReadout(steps) {
  const handoffs = Array.isArray(steps?.handoffs) ? steps.handoffs : [];
  const checks = handoffs.filter((item) => item?.role === "核对专员");
  const retrievals = handoffs.filter((item) => item?.role === "检索专员" && item?.executed === true);
  const failed = checks.find((item) => (
    typeof item?.handed === "string" && item.handed && item.handed !== "通过对齐"
  ));
  const handed = retrievals.length >= 2 ? retrievals[1]?.handed : null;
  const sources = Array.isArray(handed)
    ? handed.filter((item) => typeof item === "string" && item.trim())
    : [];
  return { failure: failed?.handed || "", sources };
}

export function retrievalQueries(steps) {
  /** 这次检索用到的问句。原句在最前，其余按变体来源标出。
   *
   * 关闭变体时后端不写这个字段，返回空数组，页面也就不出现这一块。
   */
  const rows = Array.isArray(steps?.queries) ? steps.queries : [];
  return rows
    .filter((item) => item && typeof item.text === "string" && item.text.trim())
    .map((item, index) => ({
      text: item.text.trim(),
      role: typeof item.role === "string" && item.role.trim() ? item.role.trim() : "原句",
      index,
    }));
}

export function queryRoleLabel(role) {
  // 把角色翻成页面上的一句话。未知角色原样显示，不猜。
  if (role === "原句") return "原句";
  if (role === "改写") return "改写后";
  if (role === "泛化") return "退一步";
  return role || "原句";
}

export function reviewStatements(steps) {
  const handoffs = Array.isArray(steps?.handoffs) ? steps.handoffs : [];
  const checks = handoffs.filter((item) => item?.role === "核对专员" && item?.handed === "通过对齐");
  const passing = checks.length ? checks[checks.length - 1] : null;
  const segments = Array.isArray(passing?.segments) ? passing.segments : [];
  return segments
    .filter((item) => typeof item?.text === "string" && item.text.trim())
    .map((item) => {
      const statement = {
        id: item.id || "",
        text: item.text,
        table: item.table === true,
      };
      if (item.page !== undefined && item.page !== null && item.page !== "") statement.page = item.page;
      return statement;
    });
}

export function highlightHits(statement, lists) {
  const pool = [...(lists?.lexical || []), ...(lists?.reranked || [])];
  if (!statement?.id) return { ids: [] };
  const matched = pool.filter((hit) => hit?.id === statement.id);
  const ids = [];
  for (const hit of matched) {
    if (hit.id && !ids.includes(hit.id)) ids.push(hit.id);
  }
  if (!ids.length) return { ids: [] };
  const result = { ids };
  const withPage = matched.find((hit) => hit.page !== undefined && hit.page !== null && hit.page !== "");
  if (withPage) result.page = withPage.page;
  if (statement.table && statement.text) result.cell = statement.text;
  return result;
}

export function markCell(content, cell) {
  const text = String(content || "");
  const needle = String(cell || "");
  if (!needle || !text.includes(needle)) return [{ text, mark: false }];
  const index = text.indexOf(needle);
  return [
    { text: text.slice(0, index), mark: false },
    { text: needle, mark: true },
    { text: text.slice(index + needle.length), mark: false },
  ].filter((part) => part.text);
}

export function alignTraces(messages, traces) {
  const list = messages || [];
  const aligned = list.map(() => null);
  const rows = traces || [];
  const claimed = rows.map(() => false);

  function claimLatest(accept) {
    for (let index = rows.length - 1; index >= 0; index -= 1) {
      if (claimed[index] || !accept(rows[index])) continue;
      claimed[index] = true;
      return rows[index];
    }
    return null;
  }

  for (let index = list.length - 1; index >= 0; index -= 1) {
    if ((list[index + 1] || {}).role === "assistant") continue;
    if (list[index].role !== "user") continue;
    const trace = claimLatest((row) => {
      const parked = row.steps?.status;
      return row.query === list[index].content && (
        parked === "待确认"
        || parked === "已取消"
        || parked === "回答模型不可用"
        || parked === "工具不可用"
        || parked === "超时"
      );
    });
    if (trace) aligned[index] = trace;
  }

  for (let index = list.length - 1; index >= 0; index -= 1) {
    if (list[index].role !== "assistant") continue;
    const question = questionBefore(list, index);
    if (question == null) continue;
    const trace = claimLatest((row) => row.query === question && row.steps?.status !== "待确认");
    if (trace) aligned[index] = trace;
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
