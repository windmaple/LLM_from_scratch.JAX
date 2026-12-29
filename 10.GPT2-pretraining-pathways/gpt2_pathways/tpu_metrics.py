"""Background Cloud Monitoring collector for logging Pathways TPU metrics to W&B.

Because Pathways runs the JAX Python controller on a CPU head node rather than
directly on TPU VMs, wandb's local libtpu collector cannot see the remote TPU
slices. This module queries Google Cloud Monitoring for the GKE cluster's
accelerator metrics (duty cycle, TensorCore utilization, and HBM usage) and
exposes the latest snapshot for logging alongside training steps in W&B.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import threading
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

_METADATA_URL = "http://metadata.google.internal/computeMetadata/v1"
_METADATA_HEADERS = {"Metadata-Flavor": "Google"}


def _read_gce_metadata(path: str) -> str:
  try:
    req = urllib.request.Request(
        f"{_METADATA_URL}/{path}", headers=_METADATA_HEADERS
    )
    with urllib.request.urlopen(req, timeout=2) as resp:
      return resp.read().decode("utf-8").strip()
  except Exception:
    return ""


class CloudTPUMetricsCollector:
  """Periodically polls Cloud Monitoring for GKE TPU accelerator metrics."""

  def __init__(
      self,
      *,
      project_id: str = "",
      cluster_name: str = "",
      poll_interval_secs: int = 60,
  ):
    self.project_id = project_id or os.environ.get("GCP_PROJECT_ID", "") or _read_gce_metadata("project/project-id")
    self.cluster_name = cluster_name or os.environ.get("GKE_CLUSTER_NAME", "") or _read_gce_metadata("instance/attributes/cluster-name")
    self.poll_interval_secs = max(15, poll_interval_secs)
    self._lock = threading.Lock()
    self._latest: dict[str, float] = {}
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None
    self._creds = None
    self._auth_req = None

    if self.project_id and self.cluster_name:
      try:
        import google.auth
        from google.auth.transport.requests import Request

        self._creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/monitoring.read"]
        )
        self._auth_req = Request()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info(
            "Started Cloud Monitoring TPU metrics collector for project=%s"
            " cluster=%s (poll=%ds)",
            self.project_id,
            self.cluster_name,
            self.poll_interval_secs,
        )
      except Exception as exc:
        logger.warning("Could not start TPU metrics collector: %s", exc)
    else:
      logger.info(
          "Skipping Cloud Monitoring TPU metrics collector (project=%r,"
          " cluster=%r).",
          self.project_id,
          self.cluster_name,
      )

  def _get_token(self) -> str:
    assert self._creds is not None and self._auth_req is not None
    if not self._creds.valid:
      self._creds.refresh(self._auth_req)
    return str(self._creds.token)

  def _query_metric(self, token: str, metric_type: str, start: str, end: str) -> list[float]:
    flt = (
        f'metric.type="{metric_type}" AND'
        f' resource.labels.cluster_name="{self.cluster_name}"'
    )
    qs = urllib.parse.urlencode(
        {"filter": flt, "interval.startTime": start, "interval.endTime": end}
    )
    url = (
        f"https://monitoring.googleapis.com/v3/projects/{self.project_id}"
        f"/timeSeries?{qs}"
    )
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=10) as resp:
      data = json.loads(resp.read().decode("utf-8"))
    vals: list[float] = []
    for series in data.get("timeSeries", []):
      pts = series.get("points", [])
      if pts:
        v = pts[0]["value"]
        num = v.get("doubleValue", v.get("int64Value"))
        if num is not None:
          vals.append(float(num))
    return vals

  def _poll_once(self) -> None:
    token = self._get_token()
    now = datetime.datetime.now(datetime.timezone.utc)
    start = (now - datetime.timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    end = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    snapshot: dict[str, float] = {}

    duty = self._query_metric(
        token, "kubernetes.io/container/accelerator/duty_cycle", start, end
    )
    if duty:
      snapshot["tpu/duty_cycle_pct"] = sum(duty) / len(duty)
      snapshot["tpu/duty_cycle_min_pct"] = min(duty)

    tc = self._query_metric(
        token,
        "kubernetes.io/container/accelerator/tensorcore_utilization",
        start,
        end,
    )
    if tc:
      snapshot["tpu/tensorcore_utilization_pct"] = sum(tc) / len(tc)
      snapshot["tpu/tensorcore_utilization_min_pct"] = min(tc)
      snapshot["tpu/tensorcore_utilization_max_pct"] = max(tc)

    mem_used = self._query_metric(
        token, "kubernetes.io/container/accelerator/memory_used", start, end
    )
    mem_total = self._query_metric(
        token, "kubernetes.io/container/accelerator/memory_total", start, end
    )
    if mem_used:
      used_gib = [v / (1024**3) for v in mem_used]
      snapshot["tpu/hbm_used_gib"] = sum(used_gib) / len(used_gib)
      snapshot["tpu/hbm_used_max_gib"] = max(used_gib)
    if mem_total:
      total_gib = sum(mem_total) / len(mem_total) / (1024**3)
      snapshot["tpu/hbm_total_gib"] = total_gib
      if mem_used and total_gib > 0:
        snapshot["tpu/hbm_utilization_pct"] = (
            100.0 * snapshot["tpu/hbm_used_gib"] / total_gib
        )

    if snapshot:
      with self._lock:
        self._latest = snapshot

  def _loop(self) -> None:
    while not self._stop.is_set():
      try:
        self._poll_once()
      except Exception as exc:
        logger.debug("TPU metrics poll failed: %s", exc)
      self._stop.wait(self.poll_interval_secs)

  def latest(self) -> dict[str, float]:
    with self._lock:
      return dict(self._latest)

  def close(self) -> None:
    self._stop.set()
    if self._thread is not None:
      self._thread.join(timeout=3.0)
