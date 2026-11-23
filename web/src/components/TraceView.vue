<script setup>
import { computed } from "vue";

import { handoffDetail } from "../trace.js";

const props = defineProps({
  trace: { type: Object, required: true },
});

const handoffs = computed(() => props.trace.steps?.handoffs || []);
const lexical = computed(() => props.trace.steps?.recall?.lexical || []);
const reranked = computed(() => props.trace.steps?.reranked || []);
const dropped = computed(() => props.trace.steps?.dropped || []);
</script>

<template>
  <div class="trace-block">
    <h3>移交</h3>
    <ul>
      <li v-for="(handoff, handoffIndex) in handoffs" :key="`${handoff.role}-${handoffIndex}`">
        <details>
          <summary>{{ handoff.role }} · {{ handoff.tool }}</summary>
          <p class="detail">{{ handoffDetail(handoff.handed) }}</p>
        </details>
      </li>
    </ul>
    <p v-if="handoffs.length === 0" class="muted">没有移交</p>
    <h3>词法召回</h3>
    <ul>
      <li v-for="hit in lexical" :key="hit.id">{{ hit.content }}</li>
    </ul>
    <p v-if="lexical.length === 0" class="muted">词法没有召回</p>
    <h3>精排</h3>
    <ul>
      <li v-for="(hit, hitIndex) in reranked" :key="hit.id || hitIndex">{{ hit.content }}</li>
    </ul>
    <p v-if="reranked.length === 0" class="muted">没有精排结果</p>
    <h3>被阈值丢掉</h3>
    <ul>
      <li v-for="hit in dropped" :key="`${hit.id}-dropped`">{{ hit.content }}</li>
    </ul>
    <p v-if="dropped.length === 0" class="muted">没有被丢掉的块</p>
  </div>
</template>
