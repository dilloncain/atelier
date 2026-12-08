// Fetch wrapper. Every state-changing request carries the X-Atelier header,
// which the server requires (it blocks cross-site request forgery).

export class ApiError extends Error {
  constructor(message, status, data) { super(message); this.status = status; this.data = data || {}; this.code = this.data.code; }
}

async function request(method, path, body, extraHeaders = {}) {
  const headers = { ...extraHeaders };
  let payload;
  if (method !== "GET") {
    headers["X-Atelier"] = "1";
    if (body instanceof Blob || body instanceof ArrayBuffer) payload = body;
    else { headers["Content-Type"] = "application/json"; payload = JSON.stringify(body ?? {}); }
  }
  let res;
  try { res = await fetch(path, { method, headers, body: payload }); }
  catch (e) { throw new ApiError("Atelier isn't responding — is it still running?", 0); }
  const ctype = res.headers.get("Content-Type") || "";
  const data = ctype.includes("json") ? await res.json().catch(() => ({})) : null;
  if (!res.ok) {
    // An older Atelier still running behind newer pages (files replaced while it ran) knows fewer routes.
    if (res.status === 404 && data && (data.code === "restart_needed" || /^No API route/.test(data.error || "")))
      throw new ApiError("Atelier's files were updated while it was running. Restart it: run Stop Atelier, then Atelier.", 404, { ...data, code: "restart_needed" });
    throw new ApiError((data && data.error) || `Request failed (${res.status})`, res.status, data);
  }
  return data;
}

export const api = {
  get: (p) => request("GET", p),
  post: (p, b) => request("POST", p, b),
  upload: (p, blob) => request("POST", p, blob, { "Content-Type": blob.type || "application/octet-stream" }),
};

export const qs = (o) => new URLSearchParams(Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== "")).toString();
