<script setup>
import { ref } from "vue";
import { RouterLink, useRouter } from "vue-router";

import { login } from "../api";
import { workspace } from "../kb.js";

const router = useRouter();
const name = ref("");
const password = ref("");
const error = ref("");

async function submit() {
  error.value = "";
  try {
    const me = await login(name.value, password.value);
    workspace.userId = me.id;
    workspace.accountName = me.name;
    router.push("/library");
  } catch (err) {
    error.value = err.message || "登录失败";
  }
}
</script>

<template>
  <div class="auth-card">
    <p class="eyebrow">知识库问答</p>
    <form class="login" @submit.prevent="submit">
      <h1>登录</h1>
      <p class="lead">进入之后按库查看文档、对比和对话。</p>
      <label>
        账号
        <input v-model="name" autocomplete="username" />
      </label>
      <label>
        密码
        <input v-model="password" type="password" autocomplete="current-password" />
      </label>
      <button type="submit">登录</button>
      <p class="links">
        <RouterLink to="/register">注册</RouterLink>
        <RouterLink to="/reset">找回密码</RouterLink>
      </p>
      <p v-if="error" class="warn">{{ error }}</p>
    </form>
  </div>
</template>
