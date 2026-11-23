<script setup>
import { computed, onMounted, ref, watch } from "vue";

import {
  getComparison,
  listComparisons,
  listDocuments,
  listVersions,
  previewComparison,
  saveComparison,
} from "../api";
import { allowed, currentBase, refreshBases, workspace } from "../kb.js";

const documents = ref([]);
const compareFile = ref("");
const versions = ref([]);
const leftVersion = ref("");
const rightVersion = ref("");
const points = ref(null);
const comparisons = ref([]);
const error = ref("");
const shownKb = ref("");
let requestId = 0;

const canSave = computed(() => allowed("compare:save"));

async function loadDocuments() {
  const kbId = workspace.kbId;
  const current = ++requestId;
  if (!kbId) {
    documents.value = [];
    comparisons.value = [];
    shownKb.value = "";
    return;
  }
  const [docs, saved] = await Promise.all([
    listDocuments(kbId).catch((exc) => exc),
    listComparisons(kbId).catch((exc) => exc),
  ]);
  if (current !== requestId || workspace.kbId !== kbId) return;
  documents.value = Array.isArray(docs) ? docs : [];
  comparisons.value = Array.isArray(saved) ? saved : [];
  shownKb.value = kbId;
  const failure = [docs, saved].find((item) => item instanceof Error);
  error.value = failure ? failure.message : "";
}

async function refresh() {
  error.value = "";
  try {
    await refreshBases();
    await loadDocuments();
  } catch (exc) {
    error.value = exc.message;
  }
}

async function loadVersions() {
  leftVersion.value = "";
  rightVersion.value = "";
  points.value = null;
  if (!compareFile.value || !workspace.kbId) {
    versions.value = [];
    return;
  }
  try {
    versions.value = await listVersions(workspace.kbId, compareFile.value);
  } catch (exc) {
    error.value = exc.message;
  }
}

function compareBody() {
  return {
    left_filename: compareFile.value,
    left_version: Number(leftVersion.value),
    right_filename: compareFile.value,
    right_version: Number(rightVersion.value),
  };
}

async function runCompare() {
  error.value = "";
  if (!compareFile.value || !leftVersion.value || !rightVersion.value) {
    error.value = "先选择文档和两个版本";
    return;
  }
  const kbId = shownKb.value;
  if (!kbId || kbId !== workspace.kbId) return;
  try {
    const result = await previewComparison(kbId, compareBody());
    if (workspace.kbId !== kbId) return;
    points.value = result.points;
  } catch (exc) {
    error.value = exc.message;
  }
}

async function saveCurrentCompare() {
  error.value = "";
  if (!compareFile.value || !leftVersion.value || !rightVersion.value) {
    error.value = "先选择文档和两个版本";
    return;
  }
  const kbId = shownKb.value;
  if (!kbId || kbId !== workspace.kbId) return;
  try {
    const saved = await saveComparison(kbId, compareBody());
    if (workspace.kbId !== kbId) return;
    points.value = saved.points;
    comparisons.value = await listComparisons(kbId);
  } catch (exc) {
    error.value = exc.message;
  }
}

async function openComparison(id) {
  error.value = "";
  try {
    const saved = await getComparison(workspace.kbId, id);
    points.value = saved.points;
    compareFile.value = saved.filename;
    leftVersion.value = String(saved.old_version);
    rightVersion.value = String(saved.new_version);
    try {
      versions.value = await listVersions(workspace.kbId, saved.filename);
    } catch {
      versions.value = [];
    }
  } catch (exc) {
    error.value = exc.message;
  }
}

watch(() => workspace.kbId, () => {
  compareFile.value = "";
  leftVersion.value = "";
  rightVersion.value = "";
  versions.value = [];
  points.value = null;
  documents.value = [];
  comparisons.value = [];
  shownKb.value = "";
  loadDocuments();
});
watch(() => workspace.userId, () => refresh());
onMounted(refresh);
</script>

<template>
  <header class="page-head">
    <div>
      <h1>对比</h1>
      <p class="lead">看同一份文档两个已入库版本的差别。保存下来的对比不会被提问搜到。</p>
    </div>
  </header>
  <p v-if="error" class="error">{{ error }}</p>
  <section class="panel">
    <div class="toolbar">
      <select v-model="compareFile" @change="loadVersions">
        <option value="">选择文档</option>
        <option v-for="item in documents" :key="item.filename" :value="item.filename">{{ item.filename }}</option>
      </select>
      <select v-model="leftVersion">
        <option value="">版本</option>
        <option v-for="item in versions" :key="`left-${item.version_no}`" :value="String(item.version_no)">第{{ item.version_no }}版</option>
      </select>
      <select v-model="rightVersion">
        <option value="">版本</option>
        <option v-for="item in versions" :key="`right-${item.version_no}`" :value="String(item.version_no)">第{{ item.version_no }}版</option>
      </select>
      <button class="solid" type="button" @click="runCompare">对比</button>
      <button v-if="canSave" type="button" @click="saveCurrentCompare">保存</button>
      <span v-else-if="currentBase()" class="note">当前角色不能保存对比</span>
    </div>
    <p v-if="points && points.length === 0" class="muted">这两版没有不同的章节</p>
    <article v-for="(item, index) in points || []" :key="index" class="compare-point">
      <p>旧 {{ item.old_chapter }} {{ item.old_section }}</p>
      <p>{{ item.old_text }}</p>
      <p>新 {{ item.new_chapter }} {{ item.new_section }}</p>
      <p>{{ item.new_text }}</p>
    </article>
  </section>
  <section class="panel">
    <h2>已保存</h2>
    <p v-if="comparisons.length === 0" class="muted">还没有保存的对比</p>
    <div class="toolbar">
      <button
        v-for="item in comparisons"
        :key="item.id"
        type="button"
        @click="openComparison(item.id)"
      >
        {{ item.filename }} 第{{ item.old_version }}版和第{{ item.new_version }}版
      </button>
    </div>
  </section>
</template>
