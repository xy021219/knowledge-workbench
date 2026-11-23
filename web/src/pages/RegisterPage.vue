<script setup>
import { ref } from "vue";
import { RouterLink, useRouter } from "vue-router";

import { register } from "../api";
import { workspace } from "../kb.js";

const router = useRouter();
const name = ref("");
const password = ref("");
const error = ref("");

async function submit() {
  error.value = "";
  try {
    const me = await register(name.value, password.value);
    workspace.userId = me.id;
    workspace.accountName = me.name;
    router.push("/library");
  } catch (err) {
    error.value = err.message || "注册失败";
  }
}
</script>

<template>
  <div class="auth-card">
    <p class="eyebrow">知识库问答</p>
    <form class="login" @submit.prevent="submit">
      <h1>注册</h1>
      <p class="lead">新账号还不能创建知识库，需要已有管理员授予。密码至少 8 位。</p>
      <label>
        账号
        <input v-model="name" autocomplete="username" />
      </label>
      <label>
        密码
        <input v-model="password" type="password" autocomplete="new-password" />
      </label>
      <button type="submit">注册</button>
      <p class="links"><RouterLink to="/login">返回登录</RouterLink></p>
      <p v-if="error" class="warn">{{ error }}</p>
    </form>
  </div>
</template>
