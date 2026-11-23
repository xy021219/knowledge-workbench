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
  updateSession,
} from "../api";
import { allowed, refreshBases, workspace } from "../kb.js";

const sessions = ref([]);
const sessionId = ref("");
const messages = ref([]);
const draft = ref("");
const rename = ref("");
const error = ref("");
const documents = ref([]);
const scopeKind = ref("library");
const scopeName = ref("");
const sending = ref(false);
let requestId = 0;
let viewEpoch = 0;

async function loadSessions(preferId = "") {
  const current = ++requestId;
  const epoch = viewEpoch;
  const kbId = workspace.kbId;
  if (!kbId) {
    sessions.value = [];
    sessionId.value = "";
    messages.value = [];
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
      rename.value = "";
      error.value = "";
      return;
    }
    const detail = await getSession(kbId, sessionId.value);
    if (current !== requestId || epoch !== viewEpoch || workspace.kbId !== kbId) return;
    messages.value = detail.messages;
    rename.value = detail.name;
    error.value = "";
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
  rename.value = detail.name;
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
  draft.value = "";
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
      if (!bubble) return;
      if (event.delta) bubble.content += event.delta;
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
    }
    const listed = await listSessions(workspace.kbId);
    if (listed.some((item) => item.id === sid)) sessions.value = listed;
  } catch (exc) {
    error.value = exc.message;
  } finally {
    sending.value = false;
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
        <article
          v-for="(item, index) in messages"
          :key="index"
          class="message"
          :class="item.role"
        >
          <div>{{ item.content }}</div>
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
        <button type="submit" :disabled="sending || !sessionId || !allowed('chat:ask')">发送</button>
      </form>
    </section>
  </div>
</template>
