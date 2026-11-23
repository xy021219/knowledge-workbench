import { reactive, watch } from "vue";

import { listKnowledgeBases } from "./api";

export const workspace = reactive({
  kbId: localStorage.getItem("kbId") || "",
  userId: "",
  accountName: "",
  global: [],
  bases: [],
  users: [],
});

export function allowed(code) {
  return (currentBase()?.permissions || []).includes(code);
}

export function allowedGlobal(code) {
  return (workspace.global || []).includes(code);
}

export async function refreshBases() {
  workspace.bases = await listKnowledgeBases();
  const asked = new URLSearchParams(location.search).get("kb") || "";
  if (asked && !workspace.bases.some((item) => item.id === asked)) {
    workspace.kbId = asked;
    return;
  }
  if (!workspace.bases.some((item) => item.id === workspace.kbId)) {
    workspace.kbId = workspace.bases[0]?.id || "";
  }
}

export function currentBase() {
  return workspace.bases.find((item) => item.id === workspace.kbId) || null;
}

watch(
  () => workspace.kbId,
  (kbId) => localStorage.setItem("kbId", kbId || ""),
);

