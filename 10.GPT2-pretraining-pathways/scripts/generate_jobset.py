#!/usr/bin/env python3
"""Generates Pathways on Cloud JobSet YAML manifests for GPT-2 on 2x v5e-8.

Follows the official Pathways on Cloud GKE specification:
  - TPU slices: 2x ct5lp-hightpu-8t (single-host 8-chip v5e, topology 2x4)
    -> RM instance_type=tpuv5e1t:2x4, instance_count=2, 1 pod/slice, 8 TPUs/pod
  - Head pod (cpu-np): pathways-rm + pathways-proxy (native initContainers with
    restartPolicy: Always) + user-workload (JAX single-controller client)
  - Optional interactive/headless mode for remote connections via port-forward.
"""

from __future__ import annotations

import argparse
import json
import shlex
from typing import Any

try:
  import yaml  # type: ignore
except ImportError:
  yaml = None


def _dump_yaml(obj: Any, indent: int = 0) -> str:
  """Dumps a dict/list/scalar tree to clean YAML (stdlib fallback if no PyYAML)."""
  if yaml is not None:
    return yaml.safe_dump(obj, sort_keys=False)

  def _scalar(v: Any) -> str:
    if v is None:
      return "null"
    if isinstance(v, bool):
      return "true" if v else "false"
    if isinstance(v, (int, float)):
      return str(v)
    s = str(v)
    if (
        s == ""
        or s.lower() in {"true", "false", "null", "yes", "no", "on", "off"}
        or any(c in s for c in ":#{}[]&*!|>'\"%@`\n")
        or s[0] in "-? "
        or s[-1] == " "
        or s.replace(".", "", 1).isdigit()
    ):
      return json.dumps(s)
    return s

  lines: list[str] = []
  pad = "  " * indent
  if isinstance(obj, dict):
    if not obj:
      return "{}"
    for k, v in obj.items():
      if isinstance(v, dict):
        if not v:
          lines.append(f"{pad}{k}: {{}}")
        else:
          lines.append(f"{pad}{k}:")
          lines.append(_dump_yaml(v, indent + 1))
      elif isinstance(v, list):
        if not v:
          lines.append(f"{pad}{k}: []")
        else:
          lines.append(f"{pad}{k}:")
          lines.append(_dump_yaml(v, indent + 1))
      else:
        lines.append(f"{pad}{k}: {_scalar(v)}")
  elif isinstance(obj, list):
    for item in obj:
      if isinstance(item, dict) and item:
        sub = _dump_yaml(item, indent + 1).splitlines()
        first = sub[0][len(pad) + 2 :]
        lines.append(f"{pad}- {first}")
        lines.extend(sub[1:])
      elif isinstance(item, list) and item:
        lines.append(f"{pad}-")
        lines.append(_dump_yaml(item, indent + 1))
      else:
        lines.append(f"{pad}- {_scalar(item)}")
  else:
    lines.append(f"{pad}{_scalar(obj)}")
  return "\n".join(lines) + ("\n" if indent == 0 else "")

TPU_TYPE_SPECS: dict[str, dict[str, Any]] = {
    "ct5lp-hightpu-8t": {
        "rm_prefix": "tpuv5e1t",
        "gke_accel": "tpu-v5-lite-podslice",
        "chips_per_vm": 8,
    },
    "ct5lp-hightpu-4t": {
        "rm_prefix": "tpuv5e",
        "gke_accel": "tpu-v5-lite-podslice",
        "chips_per_vm": 4,
    },
    "ct6e-standard-4t": {
        "rm_prefix": "tpuv6e",
        "gke_accel": "tpu-v6e-slice",
        "chips_per_vm": 4,
    },
    "ct6e-standard-8t": {
        "rm_prefix": "tpuv6e1t",
        "gke_accel": "tpu-v6e-slice",
        "chips_per_vm": 8,
    },
}


def _chips_in_topology(topology: str) -> int:
  total = 1
  for part in topology.lower().split("x"):
    total *= int(part)
  return total


def build_jobset_dict(
    *,
    name: str,
    namespace: str,
    gcs_scratch: str,
    pathways_tag: str,
    tpu_machine_type: str,
    topology: str,
    num_slices: int,
    head_nodepool: str,
    trainer_image: str,
    train_args: list[str],
    interactive: bool = False,
    wandb_api_key: str = "",
    max_restarts: int = 3,
) -> dict[str, Any]:
  if len(name) > 22:
    raise ValueError(
        f"JobSet name {name!r} exceeds 22 characters (Pathways/GKE DNS limit)."
    )
  if tpu_machine_type not in TPU_TYPE_SPECS:
    raise ValueError(
        f"Unsupported tpu_machine_type {tpu_machine_type!r}. Choose from:"
        f" {sorted(TPU_TYPE_SPECS)}"
    )

  spec = TPU_TYPE_SPECS[tpu_machine_type]
  total_slice_chips = _chips_in_topology(topology)
  chips_per_vm = int(spec["chips_per_vm"])
  if total_slice_chips % chips_per_vm != 0:
    raise ValueError(
        f"Topology {topology!r} ({total_slice_chips} chips) is not divisible by"
        f" {chips_per_vm} chips/VM for {tpu_machine_type}."
    )
  vms_per_slice = total_slice_chips // chips_per_vm
  instance_type = f"{spec['rm_prefix']}:{topology}"

  rm_image = f"us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/server:{pathways_tag}"
  proxy_image = (
      f"us-docker.pkg.dev/cloud-tpu-v2-images/cloud-pathways/proxy_server:{pathways_tag}"
  )

  rm_container: dict[str, Any] = {
      "name": "pathways-rm",
      "image": rm_image,
      "imagePullPolicy": "Always",
      "args": [
          "--server_port=29001",
          f"--gcs_scratch_location={gcs_scratch}",
          "--node_type=resource_manager",
          f"--instance_count={num_slices}",
          f"--instance_type={instance_type}",
          "--enable_gcs_olm=false",
      ],
      "env": [
          {
              "name": "REPLICATED_JOB_NAME",
              "valueFrom": {
                  "fieldRef": {
                      "fieldPath": "metadata.annotations['jobset.sigs.k8s.io/replicatedjob-name']"
                  }
              },
          },
          {
              "name": "JOBSET_NAME",
              "valueFrom": {
                  "fieldRef": {
                      "fieldPath": "metadata.annotations['jobset.sigs.k8s.io/jobset-name']"
                  }
              },
          },
          {
              "name": "HOST_ADDRESS",
              "valueFrom": {
                  "fieldRef": {
                      "fieldPath": "metadata.labels['jobset.sigs.k8s.io/coordinator']"
                  }
              },
          },
          {"name": "TPU_SKIP_MDS_QUERY", "value": "true"},
      ],
      "ports": [
          {"containerPort": 29001, "protocol": "TCP"},
          {"containerPort": 29002, "protocol": "TCP"},
      ],
      "readinessProbe": {
          "tcpSocket": {"port": 29001},
          "periodSeconds": 1,
      },
      "resources": {
          "requests": {"cpu": "4", "memory": "16G"},
          "limits": {"cpu": "8", "memory": "32G"},
      },
  }

  proxy_container: dict[str, Any] = {
      "name": "pathways-proxy",
      "image": proxy_image,
      "imagePullPolicy": "Always",
      "args": [
          "--server_port=29000",
          "--resource_manager_address=$(PATHWAYS_HEAD):29001",
          f"--gcs_scratch_location={gcs_scratch}",
      ],
      "env": [
          {
              "name": "PATHWAYS_HEAD",
              "valueFrom": {
                  "fieldRef": {
                      "fieldPath": "metadata.labels['jobset.sigs.k8s.io/coordinator']"
                  }
              },
          },
          {
              "name": "IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS",
              "value": "true",
          },
      ],
      "ports": [
          {"containerPort": 29000, "protocol": "TCP"},
      ],
      "readinessProbe": {
          "tcpSocket": {"port": 29000},
          "periodSeconds": 1,
      },
      "resources": {
          "requests": {"cpu": "8", "memory": "32G"},
          "limits": {"cpu": "16", "memory": "100G"},
      },
  }

  head_pod_spec: dict[str, Any] = {
      "nodeSelector": {
          "cloud.google.com/gke-nodepool": head_nodepool,
      },
      "restartPolicy": "Never",
      "volumes": [
          {
              "name": "dshm",
              "emptyDir": {"medium": "Memory", "sizeLimit": "32Gi"},
          },
          {
              "name": "local-data",
              "hostPath": {"path": "/var/tmp/gpt2-data", "type": "DirectoryOrCreate"},
          },
      ],
  }

  if interactive:
    head_pod_spec["containers"] = [rm_container, proxy_container]
  else:
    rm_container["restartPolicy"] = "Always"
    proxy_container["restartPolicy"] = "Always"
    user_env: list[dict[str, Any]] = [
        {"name": "JAX_PLATFORMS", "value": "proxy"},
        {"name": "JAX_BACKEND_TARGET", "value": "grpc://localhost:29000"},
        {"name": "IFRT_PROXY_USE_INSECURE_GRPC_CREDENTIALS", "value": "true"},
        {"name": "ENABLE_PATHWAYS_PERSISTENCE", "value": "1"},
        {"name": "XCLOUD_ENVIRONMENT", "value": "GCP"},
        {"name": "GCP_PROJECT_ID", "value": "weiwe-jax-gemma-demos"},
        {"name": "GKE_CLUSTER_NAME", "value": "gpt2-pathways"},
    ]
    if wandb_api_key:
      user_env.append({"name": "WANDB_API_KEY", "value": wandb_api_key})
    else:
      user_env.append(
          {
              "name": "WANDB_API_KEY",
              "valueFrom": {
                  "secretKeyRef": {
                      "name": "wandb-creds",
                      "key": "WANDB_API_KEY",
                      "optional": True,
                  }
              },
          }
      )

    user_container: dict[str, Any] = {
        "name": "user-workload",
        "image": trainer_image,
        "imagePullPolicy": "Always",
        "args": train_args,
        "env": user_env,
        "resources": {
            "requests": {"cpu": "16", "memory": "32G"},
            "limits": {"cpu": "32", "memory": "96G"},
        },
        "volumeMounts": [
            {"name": "dshm", "mountPath": "/dev/shm"},
            {"name": "local-data", "mountPath": "/tmp/openwebtext"},
        ],
    }
    head_pod_spec["initContainers"] = [rm_container, proxy_container]
    head_pod_spec["containers"] = [user_container]

  worker_container: dict[str, Any] = {
      "name": "pathways-worker",
      "image": rm_image,
      "imagePullPolicy": "Always",
      "args": [
          "--resource_manager_address=$(PATHWAYS_HEAD):29001",
          "--server_port=29005",
          f"--gcs_scratch_location={gcs_scratch}",
          "--enable_gcs_olm=false",
      ],
      "env": [
          {"name": "TPU_MIN_LOG_LEVEL", "value": "0"},
          {"name": "TF_CPP_MIN_LOG_LEVEL", "value": "0"},
          {"name": "XCLOUD_ENVIRONMENT", "value": "GCP"},
          {"name": "MEGASCALE_GRPC_ENABLE_XOR_TRACER", "value": "false"},
          {
              "name": "MEGASCALE_NUM_SLICES",
              "valueFrom": {
                  "fieldRef": {
                      "fieldPath": "metadata.labels['jobset.sigs.k8s.io/replicatedjob-replicas']"
                  }
              },
          },
          {
              "name": "JOBSET_NAME",
              "valueFrom": {
                  "fieldRef": {
                      "fieldPath": "metadata.annotations['jobset.sigs.k8s.io/jobset-name']"
                  }
              },
          },
          {
              "name": "REPLICATED_JOB_NAME",
              "valueFrom": {
                  "fieldRef": {
                      "fieldPath": "metadata.annotations['jobset.sigs.k8s.io/replicatedjob-name']"
                  }
              },
          },
          {
              "name": "MEGASCALE_SLICE_ID",
              "valueFrom": {
                  "fieldRef": {
                      "fieldPath": "metadata.labels['jobset.sigs.k8s.io/job-index']"
                  }
              },
          },
          {
              "name": "PATHWAYS_HEAD",
              "valueFrom": {
                  "fieldRef": {
                      "fieldPath": "metadata.labels['jobset.sigs.k8s.io/coordinator']"
                  }
              },
          },
          {
              "name": "MEGASCALE_COORDINATOR_ADDRESS",
              "valueFrom": {
                  "fieldRef": {
                      "fieldPath": "metadata.labels['jobset.sigs.k8s.io/coordinator']"
                  }
              },
          },
      ],
      "ports": [
          {"containerPort": 29005, "protocol": "TCP"},
          {"containerPort": 29006, "protocol": "TCP"},
          {"containerPort": 8471, "protocol": "TCP"},
          {"containerPort": 8080, "protocol": "TCP"},
      ],
      "resources": {
          "limits": {"google.com/tpu": str(chips_per_vm)},
      },
      "volumeMounts": [
          {"name": "shared-tmp", "mountPath": "/tmp"},
      ],
  }

  jobset: dict[str, Any] = {
      "apiVersion": "jobset.x-k8s.io/v1alpha2",
      "kind": "JobSet",
      "metadata": {
          "name": name,
          "namespace": namespace,
      },
      "spec": {
          "coordinator": {"replicatedJob": "pathways-head"},
          "failurePolicy": {"maxRestarts": 0 if interactive else max_restarts},
          "network": {
              "enableDNSHostnames": True,
              "publishNotReadyAddresses": True,
          },
          "startupPolicy": {"startupPolicyOrder": "InOrder"},
          "replicatedJobs": [
              {
                  "name": "pathways-head",
                  "replicas": 1,
                  "template": {
                      "metadata": {
                          "annotations": {
                              "alpha.jobset.sigs.k8s.io/exclusive-topology": "kubernetes.io/hostname"
                          }
                      },
                      "spec": {
                          "backoffLimit": 0,
                          "completionMode": "Indexed",
                          "completions": 1,
                          "parallelism": 1,
                          "template": {
                              "metadata": {
                                  "annotations": {
                                      "alpha.jobset.sigs.k8s.io/exclusive-topology": "kubernetes.io/hostname"
                                  }
                              },
                              "spec": head_pod_spec,
                          },
                      },
                  },
              },
              {
                  "name": "pathways-worker",
                  "replicas": num_slices,
                  "template": {
                      "metadata": {},
                      "spec": {
                          "backoffLimit": vms_per_slice * 1000,
                          "completionMode": "Indexed",
                          "completions": vms_per_slice,
                          "parallelism": vms_per_slice,
                          "template": {
                              "metadata": {
                                  "annotations": {
                                      "alpha.jobset.sigs.k8s.io/exclusive-topology": "cloud.google.com/gke-nodepool"
                                  }
                              },
                              "spec": {
                                  "containers": [worker_container],
                                  "nodeSelector": {
                                      "cloud.google.com/gke-tpu-accelerator": spec["gke_accel"],
                                      "cloud.google.com/gke-tpu-topology": topology,
                                  },
                                  "restartPolicy": "OnFailure",
                                  "volumes": [
                                      {
                                          "name": "shared-tmp",
                                          "hostPath": {
                                              "path": "/tmp",
                                              "type": "DirectoryOrCreate",
                                          },
                                      }
                                  ],
                              },
                          },
                      },
                  },
              },
          ],
      },
  }

  if not interactive:
    jobset["spec"]["successPolicy"] = {
        "operator": "All",
        "targetReplicatedJobs": ["pathways-head"],
    }

  return jobset


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Generate Pathways on Cloud JobSet YAML for GPT-2 training"
  )
  parser.add_argument("--name", required=True, help="JobSet name (<=22 chars)")
  parser.add_argument("--namespace", default="default")
  parser.add_argument(
      "--gcs-scratch",
      default="gs://maxtext-weiwe/gpt2-pathways/pathways-scratch",
  )
  parser.add_argument("--pathways-tag", default="jax-0.12.1")
  parser.add_argument("--tpu-machine-type", default="ct5lp-hightpu-8t")
  parser.add_argument("--topology", default="2x4")
  parser.add_argument("--num-slices", type=int, default=2)
  parser.add_argument("--head-nodepool", default="cpu-np")
  parser.add_argument(
      "--trainer-image",
      default="us-docker.pkg.dev/weiwe-jax-gemma-demos/gpt2-pathways/trainer:jax-0.12.1",
  )
  parser.add_argument("--interactive", action="store_true")
  parser.add_argument("--max-restarts", type=int, default=3)
  parser.add_argument("--wandb-api-key", default="")
  parser.add_argument(
      "--train-args",
      default="",
      help="Space-separated CLI args passed to gpt2_pathways.train",
  )
  parser.add_argument("--output", required=True, help="Output YAML path")
  args = parser.parse_args()

  doc = build_jobset_dict(
      name=args.name,
      namespace=args.namespace,
      gcs_scratch=args.gcs_scratch,
      pathways_tag=args.pathways_tag,
      tpu_machine_type=args.tpu_machine_type,
      topology=args.topology,
      num_slices=args.num_slices,
      head_nodepool=args.head_nodepool,
      trainer_image=args.trainer_image,
      train_args=shlex.split(args.train_args) if args.train_args else [],
      interactive=args.interactive,
      wandb_api_key=args.wandb_api_key,
      max_restarts=args.max_restarts,
  )
  with open(args.output, "w", encoding="utf-8") as f:
    f.write(_dump_yaml(doc))
  print(f"Wrote Pathways JobSet manifest: {args.output}")


if __name__ == "__main__":
  main()
