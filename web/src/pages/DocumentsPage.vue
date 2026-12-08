<script setup>
import { computed, onMounted, onUnmounted, ref, watch } from "vue";

import {
  addDocumentTag,
  deleteDocument,
  listDocuments,
  listJobs,
  removeDocumentTag,
  retryJob,
  retryJobs,
  uploadDocument,
} from "../api";
import { allowed, currentBase, refreshBases, workspace } from "../kb.js";

const documents = ref([]);
const drafts = ref({});
const jobs = ref([]);
const error = ref("");
const notice = ref("");
const shownKb = ref("");
let requestId = 0;
let timer = 0;
const STATUS_LABELS = {
  queued: "排队",
  running: "处理中",
  ready: "成功",
  failed: "失败",
};

const canUpload = computed(() => allowed("doc:upload"));
const canDelete = computed(() => allowed("doc:delete"));
const canTag = computed(() => allowed("doc:tag"));
const canRetry = computed(() => allowed("doc:retry"));

function statusLabel(status) {
  return STATUS_LABELS[status] || status;
}

async function loadKb() {
  const kbId = workspace.kbId;
  const current = ++requestId;
  if (!kbId) {
    documents.value = [];
    jobs.value = [];
    shownKb.value = "";
    return;
  }
  try {
    const [docs, jobRows] = await Promise.all([listDocuments(kbId), listJobs(kbId)]);
    if (current !== requestId || workspace.kbId !== kbId) return;
    documents.value = docs;
    jobs.value = jobRows;
    shownKb.value = kbId;
    error.value = "";
  } catch (exc) {
    if (current === requestId && workspace.kbId === kbId) error.value = exc.message;
  }
}

async function refresh() {
  error.value = "";
  try {
    await refreshBases();
    await loadKb();
  } catch (exc) {
    error.value = exc.message;
  }
}

async function upload(event) {
  const file = event.target.files?.[0];
  event.target.value = "";
  if (!file || !workspace.kbId) return;
  error.value = "";
  notice.value = "";
  try {
    const result = await uploadDocument(workspace.kbId, file);
    notice.value = `${result.filename} 已排队 ${result.job_id}`;
    await loadKb();
  } catch (exc) {
    error.value = exc.message;
  }
}

async function remove(filename) {
  const kbId = shownKb.value;
  if (!kbId) return;
  error.value = "";
  try {
    await deleteDocument(kbId, filename);
    if (workspace.kbId === kbId) await loadKb();
  } catch (exc) {
    error.value = exc.message;
  }
}

async function addTag(filename) {
  const kbId = shownKb.value;
  const tag = (drafts.value[filename] || "").trim();
  if (!tag || !kbId) return;
  error.value = "";
  try {
    await addDocumentTag(kbId, filename, tag);
    drafts.value[filename] = "";
    if (workspace.kbId === kbId) await loadKb();
  } catch (exc) {
    error.value = exc.message;
  }
}

async function removeTag(filename, tag) {
  const kbId = shownKb.value;
  if (!kbId) return;
  error.value = "";
  try {
    await removeDocumentTag(kbId, filename, tag);
    if (workspace.kbId === kbId) await loadKb();
  } catch (exc) {
    error.value = exc.message;
  }
}

async function retry() {
  error.value = "";
  try {
    const result = await retryJobs(workspace.kbId);
    notice.value = `已重新排队 ${result.count} 个失败任务`;
    await loadKb();
  } catch (exc) {
    error.value = exc.message;
  }
}

async function retryOne(jobId) {
  error.value = "";
  try {
    await retryJob(workspace.kbId, jobId);
    notice.value = "已重新排队这一条";
    await loadKb();
  } catch (exc) {
    error.value = exc.message;
  }
}

watch(() => workspace.kbId, () => {
  documents.value = [];
  jobs.value = [];
  shownKb.value = "";
  loadKb();
});
watch(() => workspace.userId, () => refresh());

onMounted(async () => {
  await refresh();
  timer = window.setInterval(() => {
    loadKb().catch(() => {});
  }, 2000);
});

onUnmounted(() => window.clearInterval(timer));
</script>

<template>
  <header class="page-head">
    <div>
      <h1>文档</h1>
      <p class="lead">上传、打标签、查看入库。同名再上传是新版本。</p>
    </div>
    <div class="toolbar">
      <label v-if="canUpload" class="file">
        上传 PDF / DOCX / TXT / Markdown
        <input type="file" accept=".pdf,.docx,.txt,.md,.markdown" @change="upload" />
      </label>
      <button v-if="canRetry" type="button" @click="retry">重试失败任务</button>
      <span v-else-if="currentBase() && !canUpload" class="note">当前角色不能上传</span>
    </div>
  </header>
  <p v-if="error" class="error">{{ error }}</p>
  <p v-if="notice" class="muted">{{ notice }}</p>

  <section class="panel">
    <h2>文档</h2>
    <table>
      <thead>
        <tr><th>文件</th><th>版本</th><th>状态</th><th>标签</th><th></th></tr>
      </thead>
      <tbody>
        <tr v-for="item in documents" :key="item.filename">
          <td>{{ item.filename }}</td>
          <td>{{ item.version_no }}</td>
          <td><span class="status" :class="item.status">{{ statusLabel(item.status) }}</span><span v-if="item.error"> {{ item.error }}</span></td>
          <td>
            <div class="tag-list">
              <span v-for="tag in item.tags" :key="tag" class="tag">
                <span>{{ tag }}</span>
                <button v-if="canTag" type="button" @click="removeTag(item.filename, tag)">去掉</button>
              </span>
              <template v-if="canTag">
                <input v-model="drafts[item.filename]" placeholder="标签" @keyup.enter="addTag(item.filename)" />
                <button type="button" @click="addTag(item.filename)">加上</button>
              </template>
            </div>
          </td>
          <td><button v-if="canDelete" class="danger" type="button" @click="remove(item.filename)">删除</button></td>
        </tr>
        <tr v-if="documents.length === 0"><td colspan="5" class="muted">还没有文档</td></tr>
      </tbody>
    </table>
  </section>

  <section class="panel">
    <h2>入库任务</h2>
    <table>
      <thead>
        <tr><th>文件</th><th>状态</th><th>错误</th><th>任务</th></tr>
      </thead>
      <tbody>
        <tr v-for="item in jobs" :key="item.id">
          <td>{{ item.filename }}</td>
          <td><span class="status" :class="item.status">{{ statusLabel(item.status) }}</span></td>
          <td>
            {{ item.error }}
            <button v-if="canRetry && item.status === 'failed'" type="button" @click="retryOne(item.id)">重试</button>
          </td>
          <td class="mono">{{ item.id }}</td>
        </tr>
        <tr v-if="jobs.length === 0"><td colspan="4" class="muted">没有任务</td></tr>
      </tbody>
    </table>
  </section>
</template>
