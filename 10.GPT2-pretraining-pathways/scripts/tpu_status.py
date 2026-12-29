#!/usr/bin/env python3
"""Prints live TPU utilization, HBM usage, and training logs for gpt2-pathways."""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import urllib.parse
import urllib.request

PROJECT_ID = os.environ.get("PROJECT_ID", "weiwe-jax-gemma-demos")
CLUSTER = os.environ.get("CLUSTER", "gpt2-pathways")


def _active_worker_pods() -> list[str]:
  try:
    out = subprocess.check_output(
        [
            "kubectl",
            "get",
            "pods",
            "-l",
            "jobset.sigs.k8s.io/replicatedjob-name=pathways-worker",
            "--field-selector=status.phase=Running",
            "-o",
            "jsonpath={.items[*].metadata.name}",
        ],
        text=True,
    ).strip()
    return [p for p in out.split() if p]
  except Exception:
    return []


def query_monitoring_metrics() -> None:
  token = subprocess.check_output(
      ["gcloud", "auth", "print-access-token"], text=True
  ).strip()
  now = datetime.datetime.now(datetime.timezone.utc)
  start = (now - datetime.timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
  end = now.strftime("%Y-%m-%dT%H:%M:%SZ")
  active_pods = set(_active_worker_pods())

  metrics = [
      (
          "TPU duty cycle",
          f'metric.type="kubernetes.io/container/accelerator/duty_cycle" AND resource.labels.cluster_name="{CLUSTER}"',
          "%",
      ),
      (
          "TensorCore utilization",
          f'metric.type="kubernetes.io/container/accelerator/tensorcore_utilization" AND resource.labels.cluster_name="{CLUSTER}"',
          "%",
      ),
      (
          "HBM memory used",
          f'metric.type="kubernetes.io/container/accelerator/memory_used" AND resource.labels.cluster_name="{CLUSTER}"',
          "GiB",
      ),
      (
          "HBM memory total",
          f'metric.type="kubernetes.io/container/accelerator/memory_total" AND resource.labels.cluster_name="{CLUSTER}"',
          "GiB",
      ),
  ]

  print(f"=== Cloud Monitoring TPU metrics ({CLUSTER}) ===")
  for label, flt, unit in metrics:
    qs = urllib.parse.urlencode(
        {"filter": flt, "interval.startTime": start, "interval.endTime": end}
    )
    url = f"https://monitoring.googleapis.com/v3/projects/{PROJECT_ID}/timeSeries?{qs}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
      data = json.loads(urllib.request.urlopen(req, timeout=15).read().decode())
      vals = []
      for s in data.get("timeSeries", []):
        pod_name = s.get("resource", {}).get("labels", {}).get("pod_name", "")
        if active_pods and pod_name not in active_pods:
          continue
        pts = s.get("points", [])
        if pts:
          v = pts[0]["value"]
          num = v.get("doubleValue", v.get("int64Value"))
          if num is not None:
            vals.append(float(num))
      if not vals:
        print(f"  {label:<24}: no recent data")
      elif unit == "GiB":
        vals_gb = [v / (1024**3) for v in vals]
        print(
            f"  {label:<24}: avg={sum(vals_gb)/len(vals_gb):.2f} GiB"
            f" (min={min(vals_gb):.2f}, max={max(vals_gb):.2f}) across"
            f" {len(vals)} chips"
        )
      else:
        print(
            f"  {label:<24}: avg={sum(vals)/len(vals):.1f}%"
            f" (min={min(vals):.1f}%, max={max(vals):.1f}%) across"
            f" {len(vals)} chips"
        )
    except Exception as exc:
      print(f"  {label:<24}: error ({exc})")


def show_latest_training_logs() -> None:
  print("\n=== Active Pathways pods ===")
  subprocess.run(["kubectl", "get", "jobsets,pods", "-o", "wide"], check=False)
  pod = subprocess.check_output(
      [
          "kubectl",
          "get",
          "pods",
          "-l",
          "jobset.sigs.k8s.io/replicatedjob-name=pathways-head",
          "-o",
          "jsonpath={.items[0].metadata.name}",
      ],
      text=True,
  ).strip()
  if pod:
    print(f"\n=== Latest training logs ({pod}) ===")
    subprocess.run(
        ["kubectl", "logs", pod, "-c", "user-workload", "--tail=10"],
        check=False,
    )


if __name__ == "__main__":
  query_monitoring_metrics()
  show_latest_training_logs()
