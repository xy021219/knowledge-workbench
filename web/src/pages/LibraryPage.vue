<script setup>
import { onMounted, ref, watch } from "vue";

import { createKnowledgeBase } from "../api";
import { allowedGlobal, currentBase, refreshBases, workspace } from "../kb.js";

const name = ref("");
const error = ref("");

async function refresh() {
  error.value = "";
  try {
    await refreshBases();
  } catch (exc) {
    error.value = exc.message;
  }
}

async function createBase() {
  error.value = "";
  try {
    const created = await createKnowledgeBase(name.value);
    name.value = "";
    await refreshBases();
    workspace.kbId = created.id;
  } catch (exc) {
    error.value = exc.message;
  }
}

function choose(id) {
  workspace.kbId = id;
}

watch(() => workspace.userId, () => refresh());
onMounted(refresh);
</script>

<template>
  <header class="page-head">
    <div>
      <h1>知识库</h1>
      <p class="lead">选择要使用的库，或新建一个。文档、对比和对话都跟着当前库走。</p>
    </div>
  </header>
  <p v-if="error" class="error">{{ error }}</p>
  <section class="panel">
    <h2>已有的库</h2>
    <div v-if="workspace.bases.length" class="card-grid">
      <button
        v-for="item in workspace.bases"
        :key="item.id"
        type="button"
        class="pick"
        :class="{ active: item.id === workspace.kbId }"
        @click="choose(item.id)"
      >
        <strong>{{ item.name }}</strong>
        <span class="badge">{{ item.role }}</span>
      </button>
    </div>
    <p v-else class="muted">还没有知识库，在下面创建一个。</p>
    <p v-if="currentBase()" class="muted">当前是「{{ currentBase().name }}」。</p>
  </section>
  <section v-if="allowedGlobal('kb:create')" class="panel">
    <h2>新建</h2>
    <form class="toolbar" @submit.prevent="createBase">
      <input v-model="name" placeholder="新知识库名称" />
      <button type="submit">创建</button>
    </form>
  </section>
</template>
