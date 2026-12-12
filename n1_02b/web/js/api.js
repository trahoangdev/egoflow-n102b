/* Thin HTTP JSON API client for N1-02B Studio. */

import { localMode, localRequest } from "./local-session.js";
import { appState } from "./state.js";

export class ApiClientError extends Error {
  constructor(status, code, message, payload = {}) {
    super(message || code || `HTTP ${status}`);
    this.status = status;
    this.code = code || "http_error";
    this.payload = payload;
    this.current_revision = payload.current_revision ?? null;
  }
}

async function request(method, path, body = undefined, { signal = undefined } = {}) {
  if (localMode) {
    const result = await localRequest(method, path, body, signal);
    if (result.status !== 200) throw new ApiClientError(result.status, result.body.error, result.body.message, result.body);
    return result.body;
  }
  const headers = {
    "X-Actor": appState.actor || "operator",
    "X-Role": appState.role || "labeler",
  };
  const init = { method, headers, signal };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const resp = await fetch(path, init);
  const text = await resp.text();
  let parsed = {};
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch (_e) {
      parsed = { message: text };
    }
  }
  if (!resp.ok) {
    throw new ApiClientError(
      resp.status,
      parsed.error || `http_${resp.status}`,
      parsed.message || resp.statusText,
      parsed,
    );
  }
  return parsed;
}

export const api = {
  getTaxonomy: () => request("GET", "/api/taxonomy"),
  listScenes: (params = {}) => {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    }
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request("GET", `/api/scenes${suffix}`);
  },
  ingestSample: (force = false) => request("POST", "/api/ingest/sample", { force }),
  ingestNuScenes: (payload) => request("POST", "/api/ingest/nuscenes", payload),
  importPrelabels: (sceneToken, payload) =>
    sceneToken
      ? request("POST", `/api/scenes/${encodeURIComponent(sceneToken)}/prelabels`, payload)
      : request("POST", "/api/prelabels", payload),
  importDetections: (sceneToken, payload) =>
    sceneToken
      ? request("POST", `/api/scenes/${encodeURIComponent(sceneToken)}/detections`, payload)
      : request("POST", "/api/detections", payload),
  reimportExport: (sceneToken, payload) =>
    sceneToken
      ? request("POST", `/api/scenes/${encodeURIComponent(sceneToken)}/reimport`, payload)
      : request("POST", "/api/reimport", payload),
  getScene: (token) => request("GET", `/api/scenes/${encodeURIComponent(token)}`),
  getSegments: (token) => request("GET", `/api/scenes/${encodeURIComponent(token)}/segments`),
  batchReviewSegments: (token, payload) =>
    request("POST", `/api/scenes/${encodeURIComponent(token)}/segments/batch-review`, payload),
  updateSceneSettings: (token, payload) =>
    request("PATCH", `/api/scenes/${encodeURIComponent(token)}`, payload),
  transitionWorkflow: (token, payload) =>
    request("POST", `/api/scenes/${encodeURIComponent(token)}/workflow`, payload),
  getFrame: (token, frameIndex, { stride = 1, signal = undefined } = {}) =>
    request(
      "GET",
      `/api/scenes/${encodeURIComponent(token)}/frames/${frameIndex}?stride=${stride}`,
      undefined,
      { signal },
    ),
  upsertBox: (token, payload) =>
    request("POST", `/api/scenes/${encodeURIComponent(token)}/boxes`, payload),
  deleteBox: (token, frameIndex, trackId, baseRevision) =>
    request(
      "DELETE",
      `/api/scenes/${encodeURIComponent(token)}/boxes/${frameIndex}/${encodeURIComponent(trackId)}?base_revision=${baseRevision}`,
    ),
  applyTrackOp: (token, payload) =>
    request("POST", `/api/scenes/${encodeURIComponent(token)}/tracks/op`, payload),
  undo: (token, baseRevision) =>
    request("POST", `/api/scenes/${encodeURIComponent(token)}/undo`, { base_revision: baseRevision }),
  runQc: (token, checkPoints = false) =>
    request("GET", `/api/scenes/${encodeURIComponent(token)}/qc?check_points=${checkPoints ? 1 : 0}`),
  reviewWarning: (token, payload) =>
    request("POST", `/api/scenes/${encodeURIComponent(token)}/qc/review`, payload),
  listIssues: (token) => request("GET", `/api/scenes/${encodeURIComponent(token)}/issues`),
  createIssue: (token, payload) =>
    request("POST", `/api/scenes/${encodeURIComponent(token)}/issues`, payload),
  updateIssue: (token, issueId, payload) =>
    request("PATCH", `/api/scenes/${encodeURIComponent(token)}/issues/${issueId}`, payload),
  listEvents: (token, limit = 100) =>
    request("GET", `/api/scenes/${encodeURIComponent(token)}/events?limit=${limit}`),
  exportScene: (token, fmt = "standard") =>
    request("GET", `/api/scenes/${encodeURIComponent(token)}/export?format=${encodeURIComponent(fmt)}`),
  releaseScene: (token, payload) =>
    request("POST", `/api/scenes/${encodeURIComponent(token)}/release`, payload),
};
