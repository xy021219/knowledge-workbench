import assert from "node:assert/strict";
import test from "node:test";

import { alignTraces, handoffDetail } from "./trace.js";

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
