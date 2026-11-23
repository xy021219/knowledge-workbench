<script setup>
import { computed, onMounted, watch } from "vue";
import { RouterLink, RouterView, useRoute, useRouter } from "vue-router";

import { logout } from "./api";
import { allowed, allowedGlobal, currentBase, refreshBases, workspace } from "./kb.js";

const route = useRoute();
const router = useRouter();
const openPaths = ["/login", "/register", "/reset"];
const auth = computed(() => openPaths.includes(route.path));
const canPermissions = computed(() => allowedGlobal("account:create") || allowed("role:manage"));
const canDocuments = computed(() => allowed("page:documents") || allowed("doc:view"));
const canCompare = computed(() => allowed("page:compare") || allowed("compare:view"));
const canChat = computed(() => allowed("page:chat") || allowed("chat:ask"));
const canReview = computed(() => allowed("page:review") || allowed("review:view"));

async function signOut() {
  await logout();
  workspace.userId = "";
  workspace.accountName = "";
  workspace.global = [];
  workspace.bases = [];
  router.push("/login");
}

function rememberLibrary(kbId) {
  if (auth.value || !kbId || route.query.kb === kbId) return;
  router.replace({ path: route.path, query: { ...route.query, kb: kbId } });
}

async function load() {
  if (auth.value || !workspace.userId) return;
  const asked = typeof route.query.kb === "string" ? route.query.kb : "";
  if (asked) workspace.kbId = asked;
  try {
    await refreshBases();
  } catch {
    /* 路由会把未登录的人送回登录页 */
  }
  rememberLibrary(workspace.kbId);
}

onMounted(load);
watch(() => workspace.userId, load);
watch(() => route.path, load);
watch(() => workspace.kbId, rememberLibrary);
watch(() => route.query.kb, (kb) => {
  if (typeof kb === "string" && kb && kb !== workspace.kbId) {
    workspace.kbId = kb;
    refreshBases().catch(() => {});
  }
});
</script>

<template>
  <div v-if="auth" class="auth-shell">
    <RouterView />
  </div>
  <template v-else>
    <header class="top">
      <strong class="brand">知识库问答</strong>
      <nav>
        <RouterLink to="/library">知识库</RouterLink>
        <RouterLink v-if="canDocuments" to="/documents">文档</RouterLink>
        <RouterLink v-if="canCompare" to="/compare">对比</RouterLink>
        <RouterLink v-if="canChat" to="/chat">对话</RouterLink>
        <RouterLink v-if="canReview" to="/review">复盘</RouterLink>
        <RouterLink v-if="canPermissions" to="/permissions">权限</RouterLink>
      </nav>
      <label class="kb-switch">
        当前库
        <select v-model="workspace.kbId">
          <option
            v-if="workspace.kbId && !workspace.bases.some((item) => item.id === workspace.kbId)"
            :value="workspace.kbId"
          >当前地址的库</option>
          <option v-for="item in workspace.bases" :key="item.id" :value="item.id">{{ item.name }}</option>
        </select>
      </label>
      <span class="who">
        <span class="account">{{ workspace.accountName }}</span>
        <button class="ghost" type="button" @click="signOut">退出</button>
      </span>
    </header>
    <main>
      <RouterView />
    </main>
  </template>
</template>
