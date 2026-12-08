<script setup>
import { computed, onMounted, ref, watch } from "vue";
import { useRoute } from "vue-router";

import { getSession, listSessions, listTraces } from "../api";
import TraceView from "../components/TraceView.vue";
import { alignTraces } from "../trace.js";
import { refreshBases, workspace } from "../kb.js";

const route = useRoute();
const sessions = ref([]);
const sessionId = ref("");
const messages = ref([]);
const traces = ref([]);
const error = ref("");
let requestId = 0;

const reviews = computed(() => {
  const aligned = alignTraces(messages.value, traces.value);
  return messages.value.flatMap((item, index) => {
    const trace = aligned[index];
    if (!trace) return [];
    if (item.role === "assistant") {
      const previous = messages.value[index - 1];
      const question = previous?.role === "user" ? previous.content : item.content;
      return [{ question, trace, key: trace.id || index }];
    }
    if (item.role === "user" && messages.value[index + 1]?.role !== "assistant") {
      return [{ question: item.content, trace, key: trace.id || index }];
    }
    return [];
  });
});

async function loadSessions(preferId = "") {
  const kbId = workspace.kbId;
  const current = ++requestId;
  if (!kbId) {
    sessions.value = [];
    sessionId.value = "";
    messages.value = [];
    traces.value = [];
    return;
  }
  let listed;
  try {
    listed = await listSessions(kbId);
  } catch (exc) {
    if (current === requestId && workspace.kbId === kbId) error.value = exc.message;
    return;
  }
  if (current !== requestId || workspace.kbId !== kbId) return;
  sessions.value = listed;
  error.value = "";
  const wanted = preferId || sessionId.value;
  const next = listed.some((item) => item.id === wanted) ? wanted : listed[0]?.id || "";
  if (!next) {
    sessionId.value = "";
    messages.value = [];
    traces.value = [];
    return;
  }
  await openSession(next);
}

async function openSession(id) {
  const kbId = workspace.kbId;
  const current = ++requestId;
  sessionId.value = id;
  try {
    const detail = await getSession(kbId, id);
    const traceRows = await listTraces(kbId, id);
    if (current !== requestId || workspace.kbId !== kbId) return;
    messages.value = detail.messages;
    traces.value = traceRows;
    error.value = "";
  } catch (exc) {
    if (current === requestId && workspace.kbId === kbId) error.value = exc.message;
  }
}

async function refresh() {
  error.value = "";
  try {
    await refreshBases();
    const preferred = typeof route.query.session === "string" ? route.query.session : "";
    await loadSessions(preferred);
  } catch (exc) {
    error.value = exc.message;
  }
}

watch(() => workspace.kbId, () => {
  sessionId.value = "";
  sessions.value = [];
  messages.value = [];
  traces.value = [];
  loadSessions();
});
watch(() => workspace.userId, () => refresh());
watch(() => route.query.session, (id) => {
  if (typeof id === "string" && id && id !== sessionId.value) {
    openSession(id).catch((exc) => { error.value = exc.message; });
  }
});
onMounted(refresh);
</script>

<template>
  <header class="page-head">
    <div>
      <h1>复盘</h1>
      <p class="lead">一次提问的召回、精排、丢掉的块和移交。对话页不再展开这些。</p>
    </div>
  </header>
  <p v-if="error" class="error">{{ error }}</p>
  <div class="chat">
    <aside class="sessions">
      <p v-if="sessions.length === 0" class="muted">还没有可以复盘的会话</p>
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
      <p v-if="sessionId && reviews.length === 0" class="muted">这个会话还没有复盘</p>
      <article v-for="item in reviews" :key="item.key" class="review">
        <h2>{{ item.question }}</h2>
        <TraceView :trace="item.trace" :session-id="sessionId" />
      </article>
    </section>
  </div>
</template>
