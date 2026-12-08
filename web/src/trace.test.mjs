import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  alignTraces,
  answerSegments,
  conflictSides,
  handoffArgumentLines,
  handoffDetail,
  formatElapsed,
  handoffNote,
  handoffTitle,
  highlightHits,
  markCell,
  namedRetrievals,
  promptVersionLabel,
  queryRoleLabel,
  retrievalQueries,
  retryReadout,
  reviewStatements,
  usageLine,
} from "./trace.js";

test("重新打开后，更早的复盘不会挂到后面的回答上", () => {
  const messages = [
    { role: "assistant", content: "旧回答" },
    { role: "user", content: "新问题" },
    { role: "assistant", content: "新回答" },
  ];
  const traces = [
    { id: "t-old", query: "更早的问题" },
    { id: "t-new", query: "新问题" },
  ];
  const aligned = alignTraces(messages, traces);
  assert.equal(aligned[0], null);
  assert.equal(aligned[2].id, "t-new");
});

test("同一句问题重复问时，用时间上更晚的那次复盘", () => {
  const messages = [
    { role: "user", content: "重复" },
    { role: "assistant", content: "第二次" },
  ];
  const traces = [
    { id: "first", query: "重复" },
    { id: "second", query: "重复" },
  ];
  const aligned = alignTraces(messages, traces);
  assert.equal(aligned[1].id, "second");
});

test("还没有复盘的旧回答保持空白", () => {
  const messages = [
    { role: "user", content: "旧问题" },
    { role: "assistant", content: "旧回答" },
    { role: "user", content: "新问题" },
    { role: "assistant", content: "新回答" },
  ];
  const traces = [{ id: "only-new", query: "新问题" }];
  const aligned = alignTraces(messages, traces);
  assert.equal(aligned[1], null);
  assert.equal(aligned[3].id, "only-new");
});

test("移交明细只写出交出去的内容", () => {
  assert.equal(
    handoffDetail(["员工手册.txt 第2版 第3章 休假"]),
    "员工手册.txt 第2版 第3章 休假",
  );
  assert.equal(handoffDetail("not_found"), "not_found");
  const compared = handoffDetail({
    points: [{
      new_chapter: "第3章 休假",
      new_section: "3.1 年假",
      new_text: "员工每年年假为五天。",
      old_chapter: "第3章 休假",
      old_section: "3.1 年假",
      old_text: "员工每年年假为三天。",
    }],
    sources: ["员工手册.txt 第2版 第3章 休假"],
    score: 0.2,
    id: "未移交",
  });
  assert.match(compared, /第3章 休假/);
  assert.match(compared, /五天/);
  assert.match(compared, /三天/);
  assert.equal(compared.includes("未移交"), false);
  assert.equal(compared.includes("score"), false);
});

test("待确认没有助手消息时挂在用户提问上，确认后改挂到回答上", () => {
  const pending = {
    id: "same",
    query: "按新版回答",
    steps: { status: "待确认" },
  };
  const waiting = alignTraces(
    [{ role: "user", content: "按新版回答" }],
    [pending],
  );
  assert.equal(waiting[0].id, "same");

  const confirmed = {
    id: "same",
    query: "按新版回答",
    steps: { status: "已答复" },
  };
  const answered = alignTraces(
    [
      { role: "user", content: "按新版回答" },
      { role: "assistant", content: "五天" },
    ],
    [confirmed],
  );
  assert.equal(answered[0], null);
  assert.equal(answered[1].id, "same");
});

test("待确认不会挡住更早一次已经回答的复盘", () => {
  const messages = [
    { role: "user", content: "年假有几天" },
    { role: "assistant", content: "五天" },
    { role: "user", content: "按新版回答" },
  ];
  const traces = [
    { id: "leave", query: "年假有几天", steps: { status: "已答复" } },
    { id: "adopt", query: "按新版回答", steps: { status: "待确认" } },
  ];
  const aligned = alignTraces(messages, traces);
  assert.equal(aligned[1].id, "leave");
  assert.equal(aligned[2].id, "adopt");
});

test("完整对话仍按提问顺序对应", () => {
  const messages = [
    { role: "user", content: "一" },
    { role: "assistant", content: "答一" },
    { role: "user", content: "二" },
    { role: "assistant", content: "答二" },
  ];
  const traces = [
    { id: "a", query: "一" },
    { id: "b", query: "二" },
  ];
  const aligned = alignTraces(messages, traces);
  assert.equal(aligned[1].id, "a");
  assert.equal(aligned[3].id, "b");
});

test("复盘标题分出规则、模型和未执行，确认人不写这两项", () => {
  assert.equal(
    handoffTitle({ role: "检索专员", tool: "rag_retrieve", by: "模型", executed: true }),
    "模型 · 检索专员 · rag_retrieve",
  );
  assert.equal(
    handoffTitle({ role: "对照专员", tool: "compare_points", by: "规则", executed: true }),
    "规则 · 对照专员 · compare_points",
  );
  const rejected = handoffTitle({
    role: "检索专员",
    tool: "query_material",
    by: "模型",
    executed: false,
    arguments: { material_code: "ABC" },
  });
  assert.equal(rejected, "模型 · 检索专员 · query_material · 未执行");
  assert.equal(rejected.includes("{"), false);
  assert.equal(rejected.includes("ABC"), false);
  assert.equal(handoffTitle({ role: "确认人", tool: "confirm" }), "确认人 · confirm");
  assert.equal(handoffTitle({ role: "确认人", tool: "reject", by: "模型" }), "确认人 · reject");
  assert.equal(
    handoffTitle({ role: "检索专员", tool: "rag_retrieve", executed: true }).includes("未执行"),
    false,
  );
});

test("经 MCP 只加在已执行的检索和对照上", () => {
  assert.equal(
    handoffTitle({
      role: "检索专员",
      tool: "rag_retrieve",
      by: "模型",
      executed: true,
      via: "mcp",
    }),
    "模型 · 检索专员 · rag_retrieve · 经 MCP",
  );
  assert.equal(
    handoffTitle({
      role: "对照专员",
      tool: "compare_points",
      by: "规则",
      executed: true,
      via: "mcp",
    }),
    "规则 · 对照专员 · compare_points · 经 MCP",
  );
  const skipped = handoffTitle({
    role: "检索专员",
    tool: "rag_retrieve",
    by: "模型",
    executed: false,
    via: "mcp",
  });
  assert.equal(skipped, "模型 · 检索专员 · rag_retrieve · 未执行");
  assert.equal(skipped.includes("经 MCP"), false);
  assert.equal(
    handoffTitle({ role: "确认人", tool: "confirm", via: "mcp", executed: true }),
    "确认人 · confirm",
  );
  assert.equal(
    handoffTitle({
      role: "核对专员",
      tool: "check_citation",
      by: "规则",
      executed: true,
      via: "mcp",
    }).includes("经 MCP"),
    false,
  );
  assert.equal(
    handoffTitle({
      role: "协调者",
      tool: "lookup_knowledge",
      by: "模型",
      executed: true,
      via: "mcp",
    }).includes("经 MCP"),
    false,
  );
});

test("原因和 Token 数写在标题下，经 MCP 的标题不变", () => {
  const step = {
    role: "检索专员",
    tool: "rag_retrieve",
    by: "模型",
    executed: true,
    via: "mcp",
    reason: "超时",
    tokens: 12,
  };
  assert.equal(handoffTitle(step), "模型 · 检索专员 · rag_retrieve · 经 MCP");
  assert.equal(handoffNote(step), "超时\nToken 12");
  assert.equal(handoffTitle(step).includes("超时"), false);
  assert.equal(handoffTitle(step).includes("Token"), false);
  const exhausted = {
    role: "回答模型",
    by: "模型",
    executed: false,
    reason: "重试已用尽",
    tokens: 4,
  };
  assert.equal(handoffTitle(exhausted), "模型 · 回答模型 · 未执行");
  assert.equal(handoffNote(exhausted), "重试已用尽\nToken 4");
  assert.equal(handoffNote({ tokens: 3, reason: "" }), "Token 3");
  assert.equal(handoffNote({}), "");
});

test("耗时按毫秒和秒两种形式显示", () => {
  assert.equal(formatElapsed(0), "0ms");
  assert.equal(formatElapsed(840), "840ms");
  assert.equal(formatElapsed(999), "999ms");
  assert.equal(formatElapsed(1000), "1.0s");
  assert.equal(formatElapsed(1240), "1.2s");
  assert.equal(formatElapsed(15400), "15.4s");
  // 坏值不显示，不留一个单位。
  assert.equal(formatElapsed(undefined), "");
  assert.equal(formatElapsed(null), "");
  assert.equal(formatElapsed(-5), "");
  assert.equal(formatElapsed("abc"), "");
});

test("观测字段拼在同一行，缺的跳过", () => {
  const full = {
    reason: "",
    elapsed_ms: 1240,
    model: "deepseek-chat",
    prompt_version: "compose:2",
    tokens: 41,
  };
  assert.equal(handoffNote(full), "耗时 1.2s · 模型 deepseek-chat · 提示词 compose:2 · Token 41");

  // 只缺模型时，其余照排，不留「模型 」这样的空项。
  assert.equal(
    handoffNote({ ...full, model: "" }),
    "耗时 1.2s · 提示词 compose:2 · Token 41",
  );
  // 只缺版本时。
  assert.equal(
    handoffNote({ ...full, prompt_version: "" }),
    "耗时 1.2s · 模型 deepseek-chat · Token 41",
  );
  // 只缺耗时。
  assert.equal(handoffNote({ ...full, elapsed_ms: undefined }), "模型 deepseek-chat · 提示词 compose:2 · Token 41");
});

test("旧 trace 只有 Token 时不出现空标签", () => {
  const old = { tokens: 12, reason: "" };
  assert.equal(handoffNote(old), "Token 12");
  assert.equal(handoffNote(old).includes("耗时"), false);
  assert.equal(handoffNote(old).includes("模型"), false);
  assert.equal(handoffNote(old).includes("提示词"), false);
});

test("有原因时原因单独一行，观测字段在下一行", () => {
  const step = {
    reason: "超时",
    elapsed_ms: 30000,
    model: "deepseek-chat",
    prompt_version: "compose:1",
    tokens: 20,
  };
  const lines = handoffNote(step).split("\n");
  assert.equal(lines[0], "超时");
  assert.equal(lines[1], "耗时 30.0s · 模型 deepseek-chat · 提示词 compose:1 · Token 20");
});

test("未登记的提示词版本翻成一句能看懂的话", () => {
  assert.equal(promptVersionLabel("compose:2"), "compose:2");
  assert.equal(promptVersionLabel("unregistered"), "提示词未登记");
  assert.equal(promptVersionLabel(""), "");
  assert.equal(promptVersionLabel(undefined), "");
  // 复盘里显示成一句中文，不是裸的英文标记。
  assert.equal(
    handoffNote({ prompt_version: "unregistered", tokens: 5 }),
    "提示词 提示词未登记 · Token 5",
  );
});

test("标题不因新增字段而变化", () => {
  const step = {
    role: "检索专员",
    tool: "rag_retrieve",
    by: "模型",
    via: "mcp",
    executed: true,
    elapsed_ms: 320,
    model: "deepseek-chat",
    prompt_version: "rag_tool:1",
    tokens: 40,
  };
  assert.equal(handoffTitle(step), "模型 · 检索专员 · rag_retrieve · 经 MCP");
  assert.equal(handoffTitle(step).includes("耗时"), false);
  assert.equal(handoffTitle(step).includes("提示词"), false);
});

test("花费汇总按次数、Token、耗时排，没有模型调用时不显示", () => {
  const steps = {
    usage: { model_calls: 3, tokens: 148, elapsed_ms: 2400, estimated: true },
  };
  assert.equal(usageLine(steps), "模型调用 3 次 · Token 合计 148 · 耗时合计 2.4s");

  // 没有这一块时不显示。
  assert.equal(usageLine({}), "");
  assert.equal(usageLine({ usage: null }), "");
  // 次数为 0 也不显示。
  assert.equal(usageLine({ usage: { model_calls: 0, tokens: 0, elapsed_ms: 0 } }), "");
});

test("汇总缺耗时字段时只显示次数和 Token", () => {
  assert.equal(
    usageLine({ usage: { model_calls: 2, tokens: 40 } }),
    "模型调用 2 次 · Token 合计 40",
  );
});

test("已取消和降级没有助手消息时挂在用户提问上", () => {
  const messages = [{ role: "user", content: "会议室在哪" }];
  const cancelled = alignTraces(messages, [{
    id: "stop",
    query: "会议室在哪",
    steps: { status: "已取消" },
  }]);
  assert.equal(cancelled[0].id, "stop");
  const degraded = alignTraces(messages, [{
    id: "down",
    query: "会议室在哪",
    steps: { status: "回答模型不可用" },
  }]);
  assert.equal(degraded[0].id, "down");
  const timed = alignTraces(messages, [{
    id: "late",
    query: "会议室在哪",
    steps: { status: "超时" },
  }]);
  assert.equal(timed[0].id, "late");
});

test("冲突答复拆成两块，每块一个不同的片段 id", () => {
  const answer = [
    "员工每年年假为五天。",
    "",
    "参考来源：员工手册.txt 第2版 第3章",
    "",
    "员工每年年假为九天。",
    "",
    "参考来源：考勤制度.txt 第1版 第1章",
    "",
    "两边不一致。",
  ].join("\n");
  const sides = conflictSides(answer, [
    { id: "chunk-five", chapter: "第3章", version: 2 },
    { id: "chunk-nine", chapter: "第1章", version: 1 },
  ]);
  assert.equal(sides.length, 2);
  assert.equal(sides[0].body, "员工每年年假为五天。");
  assert.equal(sides[0].source, "员工手册.txt 第2版 第3章");
  assert.equal(sides[0].id, "chunk-five");
  assert.equal(sides[1].body, "员工每年年假为九天。");
  assert.equal(sides[1].source, "考勤制度.txt 第1版 第1章");
  assert.equal(sides[1].id, "chunk-nine");
  assert.notEqual(sides[0].id, sides[1].id);
  assert.equal(sides[0].body.includes(sides[0].id), false);
  assert.equal(sides[1].source.includes(sides[1].id), false);
});

test("没有两边不一致的年假仍是一整段", () => {
  const answer = "员工每年年假为五天。\n\n参考来源：员工手册.txt 第2版 第3章";
  assert.equal(conflictSides(answer, [{ id: "chunk-five", chapter: "第3章", version: 2 }]), null);
});

test("退回一次后，复盘能读到第一次对不上的句子和第二次的来源", () => {
  const readout = retryReadout({
    handoffs: [
      { role: "检索专员", executed: true, handed: ["备忘.txt 第1版 第4章"] },
      { role: "核对专员", handed: "编码 GHOSTCODE", executed: true },
      { role: "检索专员", executed: true, handed: ["备忘.txt 第1版 第4章"] },
      { role: "核对专员", handed: "通过对齐", executed: true },
    ],
  });
  assert.equal(readout.failure, "编码 GHOSTCODE");
  assert.deepEqual(readout.sources, ["备忘.txt 第1版 第4章"]);
  assert.equal(retryReadout({ handoffs: [] }).failure, "");
  assert.deepEqual(retryReadout({ handoffs: [] }).sources, []);
});

test("点到的说法只突出这次 id 相同的块", () => {
  const lists = {
    lexical: [{ id: "chunk-keep", content: "编码 | PHASE10KEEP", page: 1 }],
    reranked: [{ id: "chunk-keep", content: "编码 | PHASE10KEEP\n数量 | PAGE8NUM", page: 1 }],
    dropped: [{ id: "chunk-low", content: "阈值之下", page: 9 }],
  };
  const picked = highlightHits(
    { id: "chunk-keep", text: "编码 | PHASE10KEEP", table: true, page: 1 },
    lists,
  );
  assert.deepEqual(picked.ids, ["chunk-keep"]);
  assert.equal(picked.page, 1);
  assert.equal(picked.cell, "编码 | PHASE10KEEP");
  assert.equal(picked.ids.includes("chunk-low"), false);
  const missed = highlightHits({ text: "编码 GHOSTCODE" }, lists);
  assert.deepEqual(missed.ids, []);
  assert.equal("page" in missed, false);
  assert.equal("cell" in missed, false);
  const onlyDropped = highlightHits({ id: "chunk-low", text: "阈值之下" }, lists);
  assert.deepEqual(onlyDropped.ids, []);
  const plain = highlightHits(
    { id: "chunk-txt", text: "会议室位于二楼东侧。" },
    { lexical: [{ id: "chunk-txt", content: "会议室位于二楼东侧。" }], reranked: [], dropped: [] },
  );
  assert.deepEqual(plain.ids, ["chunk-txt"]);
  assert.equal("page" in plain, false);
  const parts = markCell("编码 | PHASE10KEEP\n数量 | PAGE8NUM", "编码 | PHASE10KEEP");
  assert.equal(parts.some((part) => part.mark && part.text === "编码 | PHASE10KEEP"), true);
  assert.deepEqual(reviewStatements({
    handoffs: [{
      role: "核对专员",
      handed: "通过对齐",
      segments: [
        { id: "chunk-keep", text: "编码 | PHASE10KEEP", table: true, page: 1, chapter: "第1章 参数", version: 1 },
      ],
    }],
  }), [{ id: "chunk-keep", text: "编码 | PHASE10KEEP", table: true, page: 1 }]);
});

test("模型参数按字段分行，不放进标题", () => {
  const lines = handoffArgumentLines({ query: "年假有几天", top_k: 5 });
  assert.deepEqual(lines, ["query：年假有几天", "top_k：5"]);
  assert.deepEqual(handoffArgumentLines({}), []);
  assert.deepEqual(handoffArgumentLines(null), []);
});

function namedStep(filename, query) {
  return {
    role: "检索专员",
    tool: "rag_retrieve",
    by: "模型",
    executed: true,
    via: "mcp",
    arguments: { query, top_k: 5, filename },
  };
}

test("点名两段按文件名和章节排开，顺序和检索步骤一致", () => {
  const query = "员工手册.txt和布告.txt的年假";
  const answer = [
    "员工每年年假为5天。",
    "",
    "参考来源：员工手册.txt 第2版 第3章 休假 3.1 年假 第1页",
    "",
    "员工每年年假为3天。",
    "",
    "参考来源：布告.txt",
    "",
    "两边不一致。",
  ].join("\n");
  const steps = {
    handoffs: [
      { role: "协调者", tool: "lookup_knowledge", by: "模型", executed: true },
      namedStep("员工手册.txt", query),
      namedStep("布告.txt", query),
      {
        role: "核对专员",
        tool: "check_citation",
        by: "规则",
        executed: true,
        handed: "通过对齐",
        segments: [
          { id: "handbook-5", text: "员工每年年假为5天。", chapter: "第3章 休假" },
          { id: "notice-3", text: "员工每年年假为3天。", chapter: "" },
        ],
      },
    ],
  };
  const laid = answerSegments(answer, steps);
  assert.equal(laid.conflict, true);
  assert.equal(laid.truncated, false);
  assert.equal(laid.segments.length, 2);
  assert.equal(laid.segments[0].title, "员工手册.txt 第3章 休假");
  assert.equal(laid.segments[0].body, "员工每年年假为5天。");
  assert.equal(laid.segments[0].source, "员工手册.txt 第2版 第3章 休假 3.1 年假 第1页");
  assert.equal(laid.segments[0].body.includes("两边不一致"), false);
  assert.equal(laid.segments[0].title.includes("3.1"), false);
  assert.equal(laid.segments[1].title, "布告.txt");
  assert.equal(laid.segments[1].body, "员工每年年假为3天。");
  assert.equal(laid.segments[1].source, "布告.txt");
  const retrievals = namedRetrievals(steps);
  assert.deepEqual(
    retrievals.map((item) => item.arguments.filename),
    laid.segments.map((item) => item.filename),
  );
  assert.equal(handoffTitle(retrievals[0]), "模型 · 检索专员 · rag_retrieve · 经 MCP");
  assert.equal(handoffArgumentLines(retrievals[0].arguments).includes("filename：员工手册.txt"), true);
  assert.equal(handoffArgumentLines(retrievals[0].arguments).includes(`query：${query}`), true);
  assert.equal(handoffArgumentLines(retrievals[1].arguments).includes("filename：布告.txt"), true);
});

test("不同事项只分段，截断句留在最后一段下面", () => {
  const query = "员工手册.txt和布告.txt分别写什么";
  const other = [
    "员工每年年假为5天。",
    "",
    "参考来源：员工手册.txt",
    "",
    "食堂开放时间见布告。",
    "",
    "参考来源：布告.txt",
  ].join("\n");
  const laid = answerSegments(other, {
    handoffs: [namedStep("员工手册.txt", query), namedStep("布告.txt", query)],
  });
  assert.equal(laid.conflict, false);
  assert.equal(laid.segments[1].body, "食堂开放时间见布告。");
  assert.equal(laid.segments[1].title, "布告.txt");
  const capped = [
    "员工每年年假为5天。",
    "",
    "参考来源：员工手册.txt",
    "",
    "这次只查了前几段",
  ].join("\n");
  const cap = answerSegments(capped, { handoffs: [namedStep("员工手册.txt", query)] });
  assert.equal(cap.segments.length, 1);
  assert.equal(cap.truncated, true);
  assert.equal(cap.segments[0].title, "员工手册.txt");
  assert.equal(cap.segments[0].body.includes("这次只查了前几段"), false);
  const missed = [
    "员工每年年假为5天。",
    "",
    "参考来源：员工手册.txt",
    "",
    "未找到：布告.txt",
  ].join("\n");
  const miss = answerSegments(missed, {
    handoffs: [namedStep("员工手册.txt", query), namedStep("布告.txt", query)],
  });
  assert.equal(miss.segments[1].title, "布告.txt");
  assert.equal(miss.segments[1].body, "未找到：布告.txt");
  assert.equal(miss.segments[1].source, "");
});

test("年假和一次检索命中两份时不按点名拆段", () => {
  const holiday = "员工每年年假为五天。\n\n参考来源：员工手册.txt 第2版 第3章 休假";
  const holidaySteps = {
    handoffs: [{
      role: "检索专员",
      tool: "rag_retrieve",
      by: "模型",
      executed: true,
      via: "mcp",
      arguments: { query: "年假有几天", top_k: 5 },
    }],
  };
  assert.equal(answerSegments(holiday, holidaySteps), null);
  assert.equal(namedRetrievals(holidaySteps).length, 0);
  assert.equal(conflictSides(holiday, [{ id: "chunk-five", chapter: "第3章" }]), null);
  const once = [
    "员工每年年假为五天。",
    "",
    "参考来源：员工手册.txt 第2版 第3章",
    "",
    "员工每年年假为九天。",
    "",
    "参考来源：考勤制度.txt 第1版 第1章",
    "",
    "两边不一致。",
  ].join("\n");
  const onceSteps = {
    handoffs: [{
      role: "检索专员",
      tool: "rag_retrieve",
      by: "模型",
      executed: true,
      via: "mcp",
      arguments: { query: "年假有几天", top_k: 5 },
    }],
  };
  assert.equal(answerSegments(once, onceSteps), null);
  assert.equal(conflictSides(once).length, 2);
});

test("导航仍是知识库、文档、对比、对话、复盘、权限", () => {
  const source = readFileSync(new URL("./App.vue", import.meta.url), "utf8");
  const labels = [...source.matchAll(/<RouterLink\b[^>]*>([^<]+)<\/RouterLink>/g)].map((item) => item[1].trim());
  assert.deepEqual(labels, ["知识库", "文档", "对比", "对话", "复盘", "权限"]);
});

test("卡片按状态改标题，版本已变时不给确认和拒绝", () => {
  const source = readFileSync(new URL("./pages/ChatPage.vue", import.meta.url), "utf8");
  // 标题跟着 stale 走，不再是写死的「待确认」。
  assert.match(source, /item\.stale \? '版本已变' : '待确认'/);
  assert.match(source, /版本已变，请重新提问。/);
  // 按钮只在没失效时出现，失效时连「当前角色不能确认」也不显示。
  assert.match(source, /v-if="!item\.stale && allowed\('chat:confirm'\)"/);
  assert.match(source, /v-else-if="!item\.stale"/);
  // 失效时不再把将采用和旧版原文铺出来，只留来源。
  assert.match(source, /<p class="pending-source">来源：\{\{ item\.source \}\}<\/p>/);
});

test("确认被拒绝时仍把卡片按新状态读一次", () => {
  const source = readFileSync(new URL("./pages/ChatPage.vue", import.meta.url), "utf8");
  const settle = source.slice(source.indexOf("async function settlePending"));
  const body = settle.slice(0, settle.indexOf("\nfunction stop"));
  // 失败之后不能直接 return，要再读一次会话，卡片才会换成「版本已变」。
  assert.match(body, /catch \(exc\) \{\s*error\.value = exc\.message;\s*\}/);
  assert.equal(body.match(/getSession\(/g).length, 1);
});

test("重放只出现在真正执行过的检索和对照下面", () => {
  const source = readFileSync(new URL("./components/TraceView.vue", import.meta.url), "utf8");
  assert.match(source, /\(handoff\?\.role === "检索专员" \|\| handoff\?\.role === "对照专员"\)/);
  assert.match(source, /handoff\?\.executed === true/);
  // 结果挂在这一步下面，用步骤序号做键。
  assert.match(source, /replays\.value = \{ \.\.\.replays\.value, \[index\]: result \}/);
  assert.match(source, /v-if="canReplay\(handoff\)"/);
});

test("重放结果分三种：一致、不同、版本失效", () => {
  const source = readFileSync(new URL("./components/TraceView.vue", import.meta.url), "utf8");
  assert.match(source, /replays\[handoffIndex\]\.same \? '，和当时一致' : '，和当时不同'/);
  assert.match(source, /这一步引用的版本已失效，没有重放。/);
  assert.match(source, /没有重放：\{\{ replays\[handoffIndex\]\.error \}\}/);
});

test("复盘页把会话 id 传给这一步的重放", () => {
  const source = readFileSync(new URL("./pages/ReviewPage.vue", import.meta.url), "utf8");
  assert.match(source, /<TraceView :trace="item\.trace" :session-id="sessionId" \/>/);
});

test("检索问句只取有文本的条目，原句排在最前", () => {
  const steps = {
    queries: [
      { text: "年假有几天", role: "原句" },
      { text: "  ", role: "改写" },
      { text: "年假 天数 规定", role: "改写" },
    ],
  };
  const rows = retrievalQueries(steps);
  assert.deepEqual(rows.map((item) => item.text), ["年假有几天", "年假 天数 规定"]);
  assert.deepEqual(rows.map((item) => item.role), ["原句", "改写"]);
});

test("关闭变体时没有这一块", () => {
  assert.deepEqual(retrievalQueries(undefined), []);
  assert.deepEqual(retrievalQueries({}), []);
  assert.deepEqual(retrievalQueries({ queries: [] }), []);
  // 只有原句一条时不展示：没有变体就没有必要多一块。
  assert.equal(retrievalQueries({ queries: [{ text: "年假有几天", role: "原句" }] }).length, 1);
});

test("缺角色时按原句处理，未知角色原样显示", () => {
  const rows = retrievalQueries({ queries: [{ text: "年假有几天" }] });
  assert.equal(rows[0].role, "原句");
  assert.equal(queryRoleLabel(undefined), "原句");
  assert.equal(queryRoleLabel("改写"), "改写后");
  assert.equal(queryRoleLabel("泛化"), "退一步");
  assert.equal(queryRoleLabel("别的"), "别的");
});

test("问句块只挂在检索那一步下面", () => {
  const source = readFileSync(new URL("./components/TraceView.vue", import.meta.url), "utf8");
  assert.match(source, /if \(handoff\?\.role !== "检索专员"\) return \[\];/);
  // 只有多于一条才显示，单条不铺一块。
  assert.match(source, /v-if="queriesFor\(handoff\)\.length > 1"/);
  assert.match(source, /检索问句/);
});

test("导航里没有新增检索问句页", () => {
  const source = readFileSync(new URL("./App.vue", import.meta.url), "utf8");
  const labels = [...source.matchAll(/<RouterLink\b[^>]*>([^<]+)<\/RouterLink>/g)].map((item) => item[1].trim());
  assert.deepEqual(labels, ["知识库", "文档", "对比", "对话", "复盘", "权限"]);
});

test("失败卡片按状态改标题，两种失败能分辨", () => {
  const source = readFileSync(new URL("./pages/ChatPage.vue", import.meta.url), "utf8");
  // 标题跟着状态走，不再写死「工具不可用」。
  assert.match(source, /item\.status === '工具执行失败' \? '工具执行失败' : '工具不可用'/);
  assert.doesNotMatch(source, /<h2>工具不可用<\/h2>/);
});
