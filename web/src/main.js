import { createApp } from "vue";
import { createRouter, createWebHistory } from "vue-router";

import { currentUser } from "./api";
import App from "./App.vue";
import ChatPage from "./pages/ChatPage.vue";
import ComparePage from "./pages/ComparePage.vue";
import DocumentsPage from "./pages/DocumentsPage.vue";
import LibraryPage from "./pages/LibraryPage.vue";
import LoginPage from "./pages/LoginPage.vue";
import PermissionsPage from "./pages/PermissionsPage.vue";
import RegisterPage from "./pages/RegisterPage.vue";
import ResetPage from "./pages/ResetPage.vue";
import ReviewPage from "./pages/ReviewPage.vue";
import { workspace } from "./kb.js";
import "./style.css";

const openPaths = ["/login", "/register", "/reset"];

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: "/login", component: LoginPage },
    { path: "/register", component: RegisterPage },
    { path: "/reset", component: ResetPage },
    { path: "/", redirect: "/library" },
    { path: "/library", component: LibraryPage },
    { path: "/documents", component: DocumentsPage },
    { path: "/compare", component: ComparePage },
    { path: "/chat", component: ChatPage },
    { path: "/review", component: ReviewPage },
    { path: "/permissions", component: PermissionsPage },
  ],
});

router.beforeEach(async (to) => {
  if (openPaths.includes(to.path)) return true;
  try {
    const me = await currentUser();
    workspace.userId = me.id;
    workspace.accountName = me.name;
    workspace.global = me.permissions || [];
    return true;
  } catch {
    return "/login";
  }
});

createApp(App).use(router).mount("#app");
