<script setup>
import { computed, onMounted, ref, watch } from "vue";

import {
  createAccount,
  createRole,
  grantMember,
  listMembers,
  listRoles,
  listUsers,
  permissionCatalog,
  updateRole,
  updateUserPermissions,
} from "../api";
import { allowed, allowedGlobal, currentBase, refreshBases, workspace } from "../kb.js";

const catalog = ref({ library: [], global: [] });
const roles = ref([]);
const members = ref([]);
const accounts = ref([]);
const selectedId = ref("");
const draft = ref([]);
const roleName = ref("");
const memberName = ref("");
const memberRole = ref("");
const accountName = ref("");
const accountPassword = ref("");
const error = ref("");
let requestId = 0;

const canManage = computed(() => allowed("role:manage"));
const canAccounts = computed(() => allowedGlobal("account:create"));
const selected = computed(() => roles.value.find((item) => item.id === selectedId.value) || null);

function syncDraft() {
  draft.value = [...(selected.value?.permissions || [])];
}

function toggle(code) {
  if (selected.value?.protected) return;
  if (draft.value.includes(code)) draft.value = draft.value.filter((item) => item !== code);
  else draft.value = [...draft.value, code];
}

async function load() {
  const kbId = workspace.kbId;
  const current = ++requestId;
  if (!kbId) {
    roles.value = [];
    members.value = [];
    return;
  }
  try {
    await refreshBases();
    if (!catalog.value.library.length) catalog.value = await permissionCatalog();
    const jobs = [];
    if (allowed("role:manage")) {
      jobs.push(listMembers(kbId), listRoles(kbId));
    } else {
      jobs.push(Promise.resolve([]), Promise.resolve([]));
    }
    if (allowedGlobal("account:create")) jobs.push(listUsers());
    else jobs.push(Promise.resolve([]));
    const [memberRows, roleRows, userRows] = await Promise.all(jobs);
    if (current !== requestId || workspace.kbId !== kbId) return;
    members.value = memberRows;
    roles.value = roleRows;
    accounts.value = userRows;
    if (!roles.value.some((item) => item.id === selectedId.value)) {
      selectedId.value = roles.value[0]?.id || "";
    }
    syncDraft();
    if (!roles.value.some((item) => item.name === memberRole.value)) {
      memberRole.value = roles.value.find((item) => item.name === "只读")?.name || roles.value[0]?.name || "";
    }
    error.value = "";
  } catch (exc) {
    if (current === requestId && workspace.kbId === kbId) error.value = exc.message;
  }
}

async function saveRole() {
  if (!selected.value || selected.value.protected) return;
  error.value = "";
  try {
    await updateRole(workspace.kbId, selected.value.id, draft.value);
    await load();
  } catch (exc) {
    error.value = exc.message;
  }
}

async function addRole() {
  error.value = "";
  try {
    const created = await createRole(workspace.kbId, roleName.value);
    roleName.value = "";
    selectedId.value = created.id;
    await load();
  } catch (exc) {
    error.value = exc.message;
  }
}

async function addMember() {
  error.value = "";
  try {
    await grantMember(workspace.kbId, memberName.value, memberRole.value);
    memberName.value = "";
    await load();
  } catch (exc) {
    error.value = exc.message;
  }
}

async function addAccount() {
  error.value = "";
  try {
    await createAccount(accountName.value, accountPassword.value);
    accountName.value = "";
    accountPassword.value = "";
    await load();
  } catch (exc) {
    error.value = exc.message;
  }
}

function toggleGlobal(account, code) {
  if (account.name === "local") return;
  const held = account.permissions || [];
  account.permissions = held.includes(code)
    ? held.filter((item) => item !== code)
    : [...held, code];
}

async function saveGlobal(account) {
  error.value = "";
  try {
    const saved = await updateUserPermissions(account.name, account.permissions || []);
    account.permissions = saved.permissions;
  } catch (exc) {
    error.value = exc.message;
  }
}

watch(selectedId, syncDraft);
watch(() => workspace.kbId, load);
watch(() => workspace.userId, load);
onMounted(load);
</script>

<template>
  <header class="page-head">
    <div>
      <h1>权限</h1>
      <p class="lead">每个知识库有自己的角色。勾选记在角色上，人放进角色。</p>
    </div>
  </header>
  <p v-if="error" class="error">{{ error }}</p>
  <p v-if="!currentBase() && !error" class="muted">先选择知识库。</p>

  <section v-if="canManage" class="panel">
    <h2>角色</h2>
    <div class="row">
      <button
        v-for="role in roles"
        :key="role.id"
        class="role-tab"
        type="button"
        :class="{ active: role.id === selectedId }"
        @click="selectedId = role.id"
      >{{ role.name }}</button>
    </div>
    <form class="toolbar" @submit.prevent="addRole">
      <input v-model="roleName" placeholder="新角色名称" />
      <button type="submit">添加角色</button>
    </form>
    <p v-if="selected?.protected" class="note">管理员的权限保持全部勾选。</p>
    <div class="perm-groups">
      <fieldset v-for="group in catalog.library" :key="group.label">
        <legend>{{ group.label }}</legend>
        <label v-for="item in group.items" :key="item.code" class="check">
          <input
            type="checkbox"
            :checked="draft.includes(item.code)"
            :disabled="selected?.protected"
            @change="toggle(item.code)"
          />
          {{ item.label }}
        </label>
      </fieldset>
    </div>
    <button v-if="selected && !selected.protected" type="button" @click="saveRole">保存这个角色</button>
  </section>

  <section v-if="canManage" class="panel">
    <h2>人员</h2>
    <form v-if="canManage" class="toolbar" @submit.prevent="addMember">
      <input v-model="memberName" placeholder="成员名称" />
      <select v-model="memberRole">
        <option v-for="role in roles" :key="role.id" :value="role.name">{{ role.name }}</option>
      </select>
      <button type="submit">放入角色</button>
    </form>
    <table>
      <thead>
        <tr><th>名称</th><th>角色</th></tr>
      </thead>
      <tbody>
        <tr v-for="item in members" :key="item.user_id">
          <td>{{ item.name }}</td>
          <td><span class="badge">{{ item.role }}</span></td>
        </tr>
        <tr v-if="members.length === 0"><td colspan="2" class="muted">还没有成员</td></tr>
      </tbody>
    </table>
  </section>

  <section v-if="canAccounts" class="panel">
    <h2>账号</h2>
    <form class="toolbar" @submit.prevent="addAccount">
      <input v-model="accountName" placeholder="新账号" />
      <input v-model="accountPassword" type="password" placeholder="密码，至少 8 位" />
      <button type="submit">建立账号</button>
    </form>
    <div v-for="account in accounts" :key="account.id" class="account-row">
      <strong>{{ account.name }}</strong>
      <label v-for="item in catalog.global" :key="item.code" class="check">
        <input
          type="checkbox"
          :checked="(account.permissions || []).includes(item.code)"
          :disabled="account.name === 'local'"
          @change="toggleGlobal(account, item.code)"
        />
        {{ item.label }}
      </label>
      <button v-if="account.name !== 'local'" type="button" @click="saveGlobal(account)">保存</button>
      <span v-else class="muted">local 始终保留这两项</span>
    </div>
  </section>
</template>
