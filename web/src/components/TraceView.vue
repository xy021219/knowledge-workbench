<script setup>
import { computed, ref } from "vue";

import {
  handoffArgumentLines,
  handoffDetail,
  handoffNote,
  handoffTitle,
  markCell,
  queryRoleLabel,
  retrievalQueries,
  retryReadout,
  reviewStatements,
  usageLine,
} from "../trace.js";
import { replayStep } from "../api.js";
import { workspace } from "../kb.js";

const props = defineProps({
  trace: { type: Object, required: true },
  sessionId: { type: String, default: "" },
});

const selected = ref(null);
const handoffs = computed(() => props.trace.steps?.handoffs || []);
const status = computed(() => props.trace.steps?.status || "");
const readout = computed(() => retryReadout(props.trace.steps));
const statements = computed(() => reviewStatements(props.trace.steps));
const lexical = computed(() => props.trace.steps?.recall?.lexical || []);
const reranked = computed(() => props.trace.steps?.reranked || []);
const dropped = computed(() => props.trace.steps?.dropped || []);
const queries = computed(() => retrievalQueries(props.trace.steps));
const usage = computed(() => usageLine(props.trace.steps));

function queriesFor(handoff) {
  /** 问句只挂在检索那一步下面，其它步骤不重复显示。 */
  if (handoff?.role !== "检索专员") return [];
  return queries.value;
}

// 重放结果只挂在这一步下面。键是步骤序号，值是这个接口返回的内容。
const replays = ref({});
const replaying = ref({});

function canReplay(handoff) {
  return (
    (handoff?.role === "检索专员" || handoff?.role === "对照专员")
    && handoff?.executed === true
  );
}

async function replay(handoff, index) {
  if (!canReplay(handoff) || replaying.value[index]) return;
  replaying.value = { ...replaying.value, [index]: true };
  try {
    const result = await replayStep(workspace.kbId, props.sessionId, props.trace.id, index);
    replays.value = { ...replays.value, [index]: result };
  } catch (exc) {
    replays.value = { ...replays.value, [index]: { error: exc.message } };
  } finally {
    replaying.value = { ...replaying.value, [index]: false };
  }
}

function pick(statement) {
  selected.value = statement?.id ? statement : null;
}

function isPicked(hit) {
  return Boolean(selected.value?.id && hit?.id === selected.value.id);
}

function hitParts(hit) {
  if (!isPicked(hit) || !selected.value?.table) return [{ text: hit.content || "", mark: false }];
  return markCell(hit.content, selected.value.text);
}

function showPage(hit) {
  return isPicked(hit) && hit?.page !== undefined && hit?.page !== null && hit?.page !== "";
}
</script>

<template>
  <div class="trace-block">
    <p v-if="status" class="trace-status">{{ status }}</p>
    <p v-if="usage" class="usage-line">{{ usage }}</p>
    <p v-if="readout.failure" class="unmatched">对不上：{{ readout.failure }}</p>
    <p v-if="readout.sources.length" class="retry-source">{{ readout.sources.join("、") }}</p>
    <div v-if="statements.length || readout.failure" class="statements">
      <button
        v-for="(statement, statementIndex) in statements"
        :key="`${statement.id}-${statementIndex}`"
        type="button"
        class="statement"
        :class="{ picked: selected?.id === statement.id && selected?.text === statement.text }"
        @click="pick(statement)"
      >{{ statement.text }}</button>
      <button
        v-if="readout.failure"
        type="button"
        class="statement"
        @click="pick(null)"
      >{{ readout.failure }}</button>
    </div>
    <h3>移交</h3>
    <ul>
      <li v-for="(handoff, handoffIndex) in handoffs" :key="`${handoff.role}-${handoffIndex}`">
        <details :class="{ 'not-run': handoff.executed === false }">
          <summary>{{ handoffTitle(handoff) }}</summary>
          <p v-if="handoffDetail(handoff.handed)" class="detail">{{ handoffDetail(handoff.handed) }}</p>
          <p
            v-for="(line, lineIndex) in handoffArgumentLines(handoff.arguments)"
            :key="`${handoffIndex}-${lineIndex}`"
            class="detail"
          >{{ line }}</p>
        </details>
        <p v-if="handoffNote(handoff)" class="step-note">{{ handoffNote(handoff) }}</p>
        <div v-if="queriesFor(handoff).length > 1" class="queries">
          <p class="queries-title">检索问句</p>
          <p
            v-for="item in queriesFor(handoff)"
            :key="item.index"
            class="query-line"
            :class="{ original: item.role === '原句' }"
          >
            <span class="query-role">{{ queryRoleLabel(item.role) }}</span>
            {{ item.text }}
          </p>
        </div>
        <div v-if="canReplay(handoff)" class="replay">
          <button
            type="button"
            :disabled="replaying[handoffIndex]"
            @click="replay(handoff, handoffIndex)"
          >重放这一步</button>
          <div v-if="replays[handoffIndex]" class="replay-result">
            <p v-if="replays[handoffIndex].error" class="replay-error">
              没有重放：{{ replays[handoffIndex].error }}
            </p>
            <p v-else-if="replays[handoffIndex].stale?.length" class="replay-stale">
              这一步引用的版本已失效，没有重放。
            </p>
            <template v-else>
              <p class="replay-head">
                重放结果{{ replays[handoffIndex].same ? '，和当时一致' : '，和当时不同' }}
              </p>
              <p
                v-for="(item, itemIndex) in replays[handoffIndex].replayed"
                :key="itemIndex"
                class="replay-line"
              >{{ item }}</p>
              <p v-if="!replays[handoffIndex].replayed.length" class="muted">这次没有命中</p>
            </template>
          </div>
        </div>
      </li>
    </ul>
    <p v-if="handoffs.length === 0" class="muted">没有移交</p>
    <h3>词法召回</h3>
    <ul>
      <li v-for="hit in lexical" :key="hit.id" :class="{ picked: isPicked(hit) }">
        <template v-for="(part, partIndex) in hitParts(hit)" :key="partIndex">
          <mark v-if="part.mark" class="cell-mark">{{ part.text }}</mark>
          <span v-else>{{ part.text }}</span>
        </template>
        <span v-if="showPage(hit)" class="hit-page">第{{ hit.page }}页</span>
      </li>
    </ul>
    <p v-if="lexical.length === 0" class="muted">词法没有召回</p>
    <h3>精排</h3>
    <ul>
      <li v-for="(hit, hitIndex) in reranked" :key="hit.id || hitIndex" :class="{ picked: isPicked(hit) }">
        <template v-for="(part, partIndex) in hitParts(hit)" :key="partIndex">
          <mark v-if="part.mark" class="cell-mark">{{ part.text }}</mark>
          <span v-else>{{ part.text }}</span>
        </template>
        <span v-if="showPage(hit)" class="hit-page">第{{ hit.page }}页</span>
      </li>
    </ul>
    <p v-if="reranked.length === 0" class="muted">没有精排结果</p>
    <h3>被阈值丢掉</h3>
    <ul>
      <li v-for="hit in dropped" :key="`${hit.id}-dropped`">{{ hit.content }}</li>
    </ul>
    <p v-if="dropped.length === 0" class="muted">没有被丢掉的块</p>
  </div>
</template>
