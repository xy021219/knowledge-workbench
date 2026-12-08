export async function request(path, options = {}) {
  const response = await fetch(path, { ...options, credentials: "include" });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail || detail;
    } catch {
      /* 保留状态文本 */
    }
    throw new Error(typeof detail === "string" ? detail : "请求失败");
  }
  if (response.status === 204) return null;
  const type = response.headers.get("content-type") || "";
  if (type.includes("application/json")) return response.json();
  return response;
}

export function login(name, password) {
  return request("/api/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, password }),
  });
}

export function logout() {
  return request("/api/logout", { method: "POST" });
}

export function register(name, password) {
  return request("/api/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, password }),
  });
}

export function forgotPassword(name) {
  return request("/api/forgot-password", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
}

export function resetPassword(token, password) {
  return request("/api/reset-password", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token, password }),
  });
}

export function currentUser() {
  return request("/api/me");
}

export function listUsers() {
  return request("/api/users");
}

export function listMembers(kbId) {
  return request(`/api/knowledge-bases/${kbId}/members`);
}

export function grantMember(kbId, name, role) {
  return request(`/api/knowledge-bases/${kbId}/members`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, role }),
  });
}

export function permissionCatalog() {
  return request("/api/permissions");
}

export function listRoles(kbId) {
  return request(`/api/knowledge-bases/${kbId}/roles`);
}

export function createRole(kbId, name) {
  return request(`/api/knowledge-bases/${kbId}/roles`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
}

export function updateRole(kbId, roleId, permissions) {
  return request(`/api/knowledge-bases/${kbId}/roles/${roleId}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ permissions }),
  });
}

export function createAccount(name, password) {
  return request("/api/accounts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, password }),
  });
}

export function updateUserPermissions(name, permissions) {
  return request("/api/user-permissions", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, permissions }),
  });
}

export function listKnowledgeBases() {
  return request("/api/knowledge-bases");
}

export function createKnowledgeBase(name) {
  return request("/api/knowledge-bases", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
}

export function listDocuments(kbId) {
  return request(`/api/knowledge-bases/${kbId}/documents`);
}

export function listJobs(kbId) {
  return request(`/api/knowledge-bases/${kbId}/jobs`);
}

export function uploadDocument(kbId, file) {
  const body = new FormData();
  body.append("file", file);
  return request(`/api/knowledge-bases/${kbId}/documents`, { method: "POST", body });
}

export function deleteDocument(kbId, filename) {
  return request(`/api/knowledge-bases/${kbId}/documents/${encodeURIComponent(filename)}`, {
    method: "DELETE",
  });
}

export function addDocumentTag(kbId, filename, name) {
  return request(`/api/knowledge-bases/${kbId}/documents/${encodeURIComponent(filename)}/tags`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
}

export function listVersions(kbId, filename) {
  return request(`/api/knowledge-bases/${kbId}/documents/${encodeURIComponent(filename)}/versions`);
}

export function previewComparison(kbId, body) {
  return request(`/api/knowledge-bases/${kbId}/comparisons/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function saveComparison(kbId, body) {
  return request(`/api/knowledge-bases/${kbId}/comparisons`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function listComparisons(kbId) {
  return request(`/api/knowledge-bases/${kbId}/comparisons`);
}

export function confirmPending(kbId, sessionId, traceId) {
  return request(
    `/api/knowledge-bases/${kbId}/sessions/${sessionId}/traces/${traceId}/confirm`,
    { method: "POST" },
  );
}

export function rejectPending(kbId, sessionId, traceId) {
  return request(
    `/api/knowledge-bases/${kbId}/sessions/${sessionId}/traces/${traceId}/reject`,
    { method: "POST" },
  );
}

export function setAnswerMark(kbId, sessionId, messageId, label) {
  return request(
    `/api/knowledge-bases/${kbId}/sessions/${sessionId}/messages/${messageId}/mark`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label }),
    },
  );
}

export function getComparison(kbId, comparisonId) {
  return request(`/api/knowledge-bases/${kbId}/comparisons/${comparisonId}`);
}

export function removeDocumentTag(kbId, filename, name) {
  return request(
    `/api/knowledge-bases/${kbId}/documents/${encodeURIComponent(filename)}/tags/${encodeURIComponent(name)}`,
    { method: "DELETE" },
  );
}

export function retryJobs(kbId) {
  return request(`/api/knowledge-bases/${kbId}/jobs/retry`, { method: "POST" });
}

export function retryJob(kbId, jobId) {
  return request(`/api/knowledge-bases/${kbId}/jobs/${jobId}/retry`, { method: "POST" });
}

export function listSessions(kbId) {
  return request(`/api/knowledge-bases/${kbId}/sessions`);
}

export function createSession(kbId, name) {
  return request(`/api/knowledge-bases/${kbId}/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
}

export function getSession(kbId, sessionId) {
  return request(`/api/knowledge-bases/${kbId}/sessions/${sessionId}`);
}

export function updateSession(kbId, sessionId, patch) {
  return request(`/api/knowledge-bases/${kbId}/sessions/${sessionId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export function deleteSession(kbId, sessionId) {
  return request(`/api/knowledge-bases/${kbId}/sessions/${sessionId}`, { method: "DELETE" });
}

export function listTraces(kbId, sessionId) {
  return request(`/api/knowledge-bases/${kbId}/sessions/${sessionId}/traces`);
}

export function replayStep(kbId, sessionId, traceId, index) {
  return request(`/api/knowledge-bases/${kbId}/sessions/${sessionId}/traces/${traceId}/replay/${index}`, {
    method: "POST",
  });
}
