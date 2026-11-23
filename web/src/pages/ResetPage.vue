<script setup>
import { ref } from "vue";
import { RouterLink, useRoute, useRouter } from "vue-router";

import { forgotPassword, resetPassword } from "../api";
import { workspace } from "../kb.js";

const route = useRoute();
const router = useRouter();
const name = ref("");
const password = ref("");
const token = ref(typeof route.query.token === "string" ? route.query.token : "");
const error = ref("");

const resetLink = () => {
  if (!token.value) return "";
  return `${window.location.origin}/reset?token=${encodeURIComponent(token.value)}`;
};

async function requestLink() {
  error.value = "";
  token.value = "";
  try {
    const body = await forgotPassword(name.value);
    token.value = body.reset_token || "";
  } catch (err) {
    error.value = err.message || "找回失败";
  }
}

async function submitNewPassword() {
  error.value = "";
  try {
    const me = await resetPassword(token.value, password.value);
    workspace.userId = me.id;
    workspace.accountName = me.name;
    router.push("/library");
  } catch (err) {
    error.value = err.message || "重置失败";
  }
}
</script>

<template>
  <div class="auth-card">
    <p class="eyebrow">知识库问答</p>
    <form class="login" @submit.prevent="token ? submitNewPassword() : requestLink()">
      <h1>找回密码</h1>
      <p class="lead">本机不发邮件。生成后，重置链接就显示在这页。</p>
      <label v-if="!token">
        账号
        <input v-model="name" autocomplete="username" />
      </label>
      <button v-if="!token" type="submit">生成重置链接</button>
      <template v-if="token">
        <p>重置链接：</p>
        <p class="token">{{ resetLink() }}</p>
        <label>
          新密码
          <input v-model="password" type="password" autocomplete="new-password" />
        </label>
        <button type="submit">设置新密码</button>
      </template>
      <p class="links"><RouterLink to="/login">返回登录</RouterLink></p>
      <p v-if="error" class="warn">{{ error }}</p>
    </form>
  </div>
</template>
