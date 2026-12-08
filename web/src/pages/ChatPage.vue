<script setup>
import { computed, onMounted, ref, watch } from "vue";

import { RouterLink } from "vue-router";

import {
  createSession,
  deleteSession,
  getSession,
  listDocuments,
  setAnswerMark,
  listSessions,
  listTraces,
  updateSession,
  confirmPending,
  rejectPending,
} from "../api";
import { allowed, refreshBases, workspace } from "../kb.js";
import { alignTraces, answerSegments, conflictSides } from "../trace.js";

const sessions = ref([]);
const sessionId = ref("");
const messages = ref([]);
const traces = ref([]);
const pendingItems = ref([]);
const unavailableItems = ref([]);
const degradedItems = ref([]);
const statusLine = ref("");
const draft = ref("");
const rename = ref("");
const error = ref("");
const documents = ref([]);
const scopeKind = ref("library");
const scopeName = ref("");
const sending = ref(false);
let requestId = 0;
let viewEpoch = 0;
let abortSend = null;

const STREAM_STATUS = new Set(["正在检索", "正在核对", "未找到", "核对未通过"]);

const alignedTraces = computed(() => alignTraces(messages.value, traces.value));

function sidesOf(item) {
  if (!item || item.role !== "assistant") return [];
  return conflictSides(item.content) || [];
}

function segmentsOf(item, index) {
  if (!item || item.role !== "assistant") return null;
  return answerSegments(item.content, alignedTraces.value[index]?.steps);
}

async function loadTraces(kbId, id, epoch) {
  if (!kbId || !id) {
    traces.value = [];
    return;
  }
  try {
    const rows = await listTraces(kbId, id);
    if (epoch !== viewEpoch || workspace.kbId !== kbId || sessionId.value !== id) return;
    traces.value = rows;
  } catch {
    if (epoch === viewEpoch && workspace.kbId === kbId && sessionId.value === id) traces.value = [];
  }
}

async function loadSessions(preferId = "") {
  const current = ++requestId;
  const epoch = viewEpoch;
  const kbId = workspace.kbId;
  if (!kbId) {
    sessions.value = [];
    sessionId.value = "";
    messages.value = [];
    traces.value = [];
    pendingItems.value = [];
    unavailableItems.value = [];
    degradedItems.value = [];
    statusLine.value = "";
    return;
  }
  try {
    const listed = await listSessions(kbId);
    if (current !== requestId || epoch !== viewEpoch || workspace.kbId !== kbId) return;
    sessions.value = listed;
    const stillThere = listed.some((item) => item.id === sessionId.value);
    const preferred = listed.some((item) => item.id === preferId);
    sessionId.value = preferred ? preferId : stillThere ? sessionId.value : listed[0]?.id || "";
    if (!sessionId.value) {
      messages.value = [];
      traces.value = [];
      pendingItems.value = [];
      unavailableItems.value = [];
      degradedItems.value = [];
      statusLine.value = "";
      rename.value = "";
      error.value = "";
      return;
    }
    const detail = await getSession(kbId, sessionId.value);
    if (current !== requestId || epoch !== viewEpoch || workspace.kbId !== kbId) return;
    messages.value = detail.messages;
    pendingItems.value = detail.pending || [];
    unavailableItems.value = detail.unavailable || [];
    degradedItems.value = detail.degraded || [];
    rename.value = detail.name;
    error.value = "";
    await loadTraces(kbId, sessionId.value, epoch);
  } catch (exc) {
    if (current === requestId && epoch === viewEpoch && workspace.kbId === kbId) {
      error.value = exc.message;
    }
  }
}

async function openSession(id) {
  const current = ++requestId;
  sessionId.value = id;
  const detail = await getSession(workspace.kbId, id);
  if (current !== requestId) return;
  messages.value = detail.messages;
  pendingItems.value = detail.pending || [];
  unavailableItems.value = detail.unavailable || [];
  degradedItems.value = detail.degraded || [];
  rename.value = detail.name;
  await loadTraces(workspace.kbId, id, viewEpoch);
}

async function addSession() {
  error.value = "";
  const created = await createSession(workspace.kbId, "新对话");
  await loadSessions(created.id);
}

async function pinCurrent() {
  const current = sessions.value.find((item) => item.id === sessionId.value);
  if (!current) return;
  await updateSession(workspace.kbId, sessionId.value, { pinned: !current.pinned });
  await loadSessions();
}

async function renameCurrent() {
  if (!rename.value.trim()) return;
  await updateSession(workspace.kbId, sessionId.value, { name: rename.value.trim() });
  await loadSessions();
}

const tagNames = computed(() => {
  const names = [];
  for (const item of documents.value) {
    for (const tag of item.tags || []) {
      if (!names.includes(tag)) names.push(tag);
    }
  }
  return names;
});

const MARKS = ["引用对", "引用错", "不该答"];

async function mark(message, label) {
  error.value = "";
  try {
    const saved = await setAnswerMark(workspace.kbId, sessionId.value, message.id, label);
    message.mark = saved.label;
  } catch (exc) {
    error.value = exc.message;
  }
}

async function removeCurrent() {
  await deleteSession(workspace.kbId, sessionId.value);
  sessionId.value = "";
  await loadSessions();
}

let docRequest = 0;

async function loadDocuments() {
  const kbId = workspace.kbId;
  const current = ++docRequest;
  if (!kbId) {
    documents.value = [];
    return;
  }
  try {
    const listed = await listDocuments(kbId);
    if (current !== docRequest || workspace.kbId !== kbId) return;
    documents.value = listed;
  } catch {
    if (current === docRequest && workspace.kbId === kbId) documents.value = [];
  }
}

function scopePayload(query) {
  if (scopeKind.value === "document") {
    if (!scopeName.value) throw new Error("先选择文档");
    return { query, document: scopeName.value };
  }
  if (scopeKind.value === "tag") {
    if (!scopeName.value) throw new Error("先选择标签");
    return { query, tag: scopeName.value };
  }
  return { query };
}

async function settlePending(item, action) {
  error.value = "";
  try {
    if (action === "confirm") await confirmPending(workspace.kbId, sessionId.value, item.id);
    else await rejectPending(workspace.kbId, sessionId.value, item.id);
  } catch (exc) {
    // 版本已变时接口拒绝确认：把这句话显示出来，再把卡片按新状态重新读一次。
    error.value = exc.message;
  }
  try {
    const detail = await getSession(workspace.kbId, sessionId.value);
    messages.value = detail.messages;
    pendingItems.value = detail.pending || [];
    unavailableItems.value = detail.unavailable || [];
    degradedItems.value = detail.degraded || [];
    await loadTraces(workspace.kbId, sessionId.value, viewEpoch);
  } catch (exc) {
    error.value = exc.message;
  }
}

function stop() {
  abortSend?.abort();
}

async function send() {
  const query = draft.value.trim();
  if (!query || !sessionId.value || sending.value) return;
  error.value = "";
  let payload;
  try {
    payload = scopePayload(query);
  } catch (exc) {
    error.value = exc.message;
    return;
  }
  const sid = sessionId.value;
  const kbAtSend = workspace.kbId;
  viewEpoch += 1;
  sending.value = true;
  statusLine.value = "";
  draft.value = "";
  abortSend = new AbortController();
  messages.value = [...messages.value, { role: "user", content: query }, { role: "assistant", content: "" }];
  const index = messages.value.length - 1;
  try {
    const response = await fetch(
      `/api/knowledge-bases/${workspace.kbId}/sessions/${sid}/messages`,
      {
        method: "POST",
        credentials: "include",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: abortSend.signal,
      },
    );
    if (!response.ok) {
      let detail = "提问失败";
      try {
        const body = await response.json();
        if (typeof body.detail === "string" && body.detail) detail = body.detail;
      } catch {
        /* 保留提问失败 */
      }
      throw new Error(detail);
    }
    if (!response.body) throw new Error("提问失败");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    const apply = (block) => {
      const line = block.trim();
      if (!line.startsWith("data:")) return;
      const event = JSON.parse(line.slice(5).trim());
      if (workspace.kbId !== kbAtSend || sessionId.value !== sid) return;
      const bubble = messages.value[index];
      if (event.status && STREAM_STATUS.has(event.status)) {
        statusLine.value = event.status;
        return;
      }
      if (event.pending || event.unavailable || event.degraded || event.done) {
        statusLine.value = "";
      }
      if (event.pending || event.unavailable || event.degraded) {
        if (bubble && bubble.role === "assistant" && !bubble.id) {
          messages.value.splice(index, 1);
        }
        return;
      }
      if (!bubble) return;
      if (event.delta) {
        statusLine.value = "";
        bubble.content += event.delta;
      }
      if (event.done) bubble.content = event.answer || bubble.content;
    };
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      buffer += decoder.decode(chunk.value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      parts.forEach(apply);
    }
    if (buffer.trim()) apply(buffer);
    if (workspace.kbId === kbAtSend && sessionId.value === sid) {
      const detail = await getSession(kbAtSend, sid);
      messages.value = detail.messages;
      pendingItems.value = detail.pending || [];
      unavailableItems.value = detail.unavailable || [];
      degradedItems.value = detail.degraded || [];
      await loadTraces(kbAtSend, sid, viewEpoch);
    }
    const listed = await listSessions(workspace.kbId);
    if (listed.some((item) => item.id === sid)) sessions.value = listed;
  } catch (exc) {
    if (exc.name === "AbortError") {
      statusLine.value = "";
      const bubble = messages.value[index];
      if (bubble && bubble.role === "assistant" && !bubble.id) {
        messages.value.splice(index, 1);
      }
      if (workspace.kbId === kbAtSend && sessionId.value === sid) {
        try {
          const detail = await getSession(kbAtSend, sid);
          messages.value = detail.messages;
          pendingItems.value = detail.pending || [];
          unavailableItems.value = detail.unavailable || [];
          degradedItems.value = detail.degraded || [];
          await loadTraces(kbAtSend, sid, viewEpoch);
        } catch (reloadError) {
          error.value = reloadError.message;
        }
      }
    } else {
      error.value = exc.message;
    }
  } finally {
    sending.value = false;
    abortSend = null;
  }
}

watch(() => workspace.userId, () => {
  sessionId.value = "";
  refreshBases()
    .then(() => loadSessions())
    .catch((exc) => { error.value = exc.message; });
});

watch(scopeKind, () => {
  scopeName.value = "";
});

watch(() => workspace.kbId, (id, previous) => {
  if (id === previous) return;
  sessionId.value = "";
  sessions.value = [];
  messages.value = [];
  traces.value = [];
  pendingItems.value = [];
  unavailableItems.value = [];
  degradedItems.value = [];
  statusLine.value = "";
  scopeKind.value = "library";
  scopeName.value = "";
  loadDocuments();
  loadSessions();
});

onMounted(async () => {
  try {
    await refreshBases();
    await loadDocuments();
    await loadSessions();
  } catch (exc) {
    error.value = exc.message;
  }
});
</script>

<template>
  <header class="page-head">
    <div>
      <h1>对话</h1>
      <p class="lead">向当前库提问。完整的召回和移交在复盘页。</p>
    </div>
  </header>
  <p v-if="error" class="error">{{ error }}</p>
  <div class="chat">
    <aside class="sessions">
      <button class="solid" type="button" @click="addSession">新建会话</button>
      <button
        v-for="item in sessions"
        :key="item.id"
        type="button"
        class="session"
        :class="{ active: item.id === sessionId }"
        @click="openSession(item.id)"
      >
        <span>{{ item.pinned ? "置顶 · " : "" }}{{ item.name }}</span>
      </button>
    </aside>
    <section class="thread">
      <div class="toolbar" v-if="sessionId">
        <input v-model="rename" />
        <button type="button" @click="renameCurrent">重命名</button>
        <button type="button" @click="pinCurrent">置顶或取消</button>
        <button class="danger" type="button" @click="removeCurrent">删除</button>
      </div>
      <div class="messages">
        <p v-if="!sessionId" class="muted">先新建一个会话。</p>
        <p v-if="statusLine" class="status-line">{{ statusLine }}</p>
        <article v-for="item in unavailableItems" :key="item.id" class="unavailable-card">
          <h2>{{ item.status === '工具执行失败' ? '工具执行失败' : '工具不可用' }}</h2>
          <p>{{ item.notice }}</p>
        </article>
        <article v-for="item in degradedItems" :key="item.id" class="degrade-card">
          <h2>{{ item.notice }}</h2>
          <p v-for="(fragment, index) in item.fragments" :key="index">
            {{ fragment.text }}
            <span class="degrade-source">来源：{{ fragment.source }}</span>
          </p>
        </article>
        <article
          v-for="item in pendingItems"
          :key="item.id"
          class="pending-card"
          :class="{ stale: item.stale }"
        >
          <h2>{{ item.stale ? '版本已变' : '待确认' }}</h2>
          <p v-if="item.stale" class="stale-notice">版本已变，请重新提问。</p>
          <template v-else>
            <h3>将采用</h3>
            <p>{{ item.adopt }}</p>
            <h3>旧版原来是</h3>
            <p>{{ item.previous }}</p>
          </template>
          <p class="pending-source">来源：{{ item.source }}</p>
          <div v-if="!item.stale && allowed('chat:confirm')" class="pending-actions">
            <button class="solid" type="button" @click="settlePending(item, 'confirm')">确认</button>
            <button type="button" @click="settlePending(item, 'reject')">拒绝</button>
          </div>
          <p v-else-if="!item.stale" class="muted">当前角色不能确认</p>
        </article>
        <article
          v-for="(item, index) in messages"
          :key="index"
          class="message"
          :class="[item.role, { conflicted: sidesOf(item).length, segmented: segmentsOf(item, index) }]"
        >
          <div v-if="segmentsOf(item, index)" class="segments">
            <template v-for="(segment, segmentIndex) in segmentsOf(item, index).segments" :key="segmentIndex">
              <p v-if="segmentIndex > 0 && segmentsOf(item, index).conflict" class="segment-marker">两边不一致。</p>
              <article class="segment">
                <h3>{{ segment.title }}</h3>
                <p>{{ segment.body }}</p>
                <p v-if="segment.source" class="segment-source">参考来源：{{ segment.source }}</p>
              </article>
            </template>
            <p v-if="segmentsOf(item, index).truncated" class="segment-note">这次只查了前几段</p>
          </div>
          <div v-else-if="sidesOf(item).length" class="conflict">
            <template v-for="(side, sideIndex) in sidesOf(item)" :key="sideIndex">
              <p v-if="sideIndex > 0" class="conflict-marker">两边不一致。</p>
              <article class="conflict-side">
                <p>{{ side.body }}</p>
                <p class="conflict-source">参考来源：{{ side.source }}</p>
              </article>
            </template>
          </div>
          <div v-else>{{ item.content }}</div>
          <div v-if="item.role === 'assistant' && item.id && (allowed('chat:mark') || allowed('page:review') || allowed('review:view'))" class="marks">
            <template v-if="allowed('chat:mark')">
              <button
                v-for="label in MARKS"
                :key="label"
                type="button"
                :class="{ active: item.mark === label }"
                @click="mark(item, label)"
              >{{ label }}</button>
            </template>
            <RouterLink v-if="allowed('page:review') || allowed('review:view')" class="review-link" :to="{ path: '/review', query: { session: sessionId } }">查看复盘</RouterLink>
          </div>
        </article>
      </div>
      <form class="composer" @submit.prevent="send">
        <div class="toolbar">
          <label>
            范围
            <select v-model="scopeKind">
              <option value="library">整个库</option>
              <option value="document">这一份文档</option>
              <option value="tag">这个标签</option>
            </select>
          </label>
          <select v-if="scopeKind === 'document'" v-model="scopeName">
            <option value="">选择文档</option>
            <option v-for="item in documents" :key="item.filename" :value="item.filename">{{ item.filename }}</option>
          </select>
          <select v-if="scopeKind === 'tag'" v-model="scopeName">
            <option value="">选择标签</option>
            <option v-for="tag in tagNames" :key="tag" :value="tag">{{ tag }}</option>
          </select>
        </div>
        <textarea v-model="draft" placeholder="向当前知识库提问" />
        <div class="send-row">
          <button v-if="sending" type="button" @click="stop">停止</button>
          <button type="submit" :disabled="sending || !sessionId || !allowed('chat:ask')">发送</button>
        </div>
      </form>
    </section>
  </div>
</template>
