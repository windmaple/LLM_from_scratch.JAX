#!/usr/bin/env bash
# Provisions a GKE cluster configured for Pathways on Cloud with 2x v5e-8 hosts
# (2 slices of ct5lp-hightpu-8t, topology 2x4 -> 16 TPU v5e chips total) and a
# dedicated n2-standard-64 CPU head node pool (cpu-np).
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-weiwe-jax-gemma-demos}"
ZONE="${ZONE:-us-south1-a}"
# Comma-separated fallback zones tried automatically if AUTO_FALLBACK_ZONES=true
# and the primary ZONE hits v5e capacity exhaustion.
FALLBACK_ZONES="${FALLBACK_ZONES:-us-south1-a,us-west1-c,us-west4-a,us-central1-a,us-east1-c,us-east5-a,europe-west4-b}"
AUTO_FALLBACK_ZONES="${AUTO_FALLBACK_ZONES:-false}"
CLUSTER="${CLUSTER:-gpt2-pathways}"
DEFAULT_POOL_MACHINE_TYPE="${DEFAULT_POOL_MACHINE_TYPE:-e2-standard-4}"
PW_CPU_MACHINE_TYPE="${PW_CPU_MACHINE_TYPE:-n2-standard-64}"
PW_CPU_DISK_SIZE="${PW_CPU_DISK_SIZE:-200}"
TPU_MACHINE_TYPE="${TPU_MACHINE_TYPE:-ct5lp-hightpu-8t}"
TOPOLOGY="${TOPOLOGY:-2x4}"
NUM_SLICES="${NUM_SLICES:-2}"
WORKERS_PER_SLICE="${WORKERS_PER_SLICE:-1}"
USE_SPOT="${USE_SPOT:-false}"
JOBSET_VERSION="${JOBSET_VERSION:-v0.12.0}"

SPOT_FLAG=()
if [[ "${USE_SPOT}" == "true" ]]; then
  SPOT_FLAG=(--spot)
fi

echo "=== Pathways GKE cluster configuration ==="
echo "  Project          : ${PROJECT_ID}"
echo "  Zone             : ${ZONE}"
echo "  Cluster          : ${CLUSTER}"
echo "  CPU head pool    : cpu-np (1x ${PW_CPU_MACHINE_TYPE}, ${PW_CPU_DISK_SIZE}GB disk)"
echo "  TPU slices       : ${NUM_SLICES}x (${WORKERS_PER_SLICE} node/slice of ${TPU_MACHINE_TYPE}, topology=${TOPOLOGY}, spot=${USE_SPOT})"
echo "  JobSet version   : ${JOBSET_VERSION}"
echo "=========================================="

# 1. Create GKE cluster (skip if it already exists)
if gcloud container clusters describe "${CLUSTER}" --zone="${ZONE}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  echo "[1/5] Cluster '${CLUSTER}' already exists; skipping creation."
else
  echo "[1/5] Creating GKE cluster '${CLUSTER}'..."
  gcloud container clusters create "${CLUSTER}" \
    --project="${PROJECT_ID}" \
    --zone="${ZONE}" \
    --machine-type="${DEFAULT_POOL_MACHINE_TYPE}" \
    --num-nodes=1 \
    --scopes=storage-full,gke-default,cloud-platform \
    --quiet
fi

# 2. Create CPU head node pool (cpu-np) for Pathways RM, proxy, and JAX controller
if gcloud container node-pools describe cpu-np --cluster="${CLUSTER}" --zone="${ZONE}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  echo "[2/5] Node pool 'cpu-np' already exists; skipping."
else
  echo "[2/5] Creating CPU head node pool 'cpu-np' (${PW_CPU_MACHINE_TYPE})..."
  gcloud container node-pools create cpu-np \
    --project="${PROJECT_ID}" \
    --zone="${ZONE}" \
    --cluster="${CLUSTER}" \
    --machine-type="${PW_CPU_MACHINE_TYPE}" \
    --disk-size="${PW_CPU_DISK_SIZE}" \
    --num-nodes=1 \
    --scopes=storage-full,gke-default,cloud-platform \
    --workload-metadata=GCE_METADATA \
    --quiet
fi

# 3. Create TPU slice node pools (2x v5e-8 hosts -> 2 single-host 2x4 slices)
echo "[3/5] Creating ${NUM_SLICES} TPU slice node pools (${TPU_MACHINE_TYPE}, topology=${TOPOLOGY})..."
TPU_TOPOLOGY_FLAGS=()
if [[ "${WORKERS_PER_SLICE}" -gt 1 ]]; then
  TPU_TOPOLOGY_FLAGS=(--placement-type=COMPACT --tpu-topology="${TOPOLOGY}")
fi
for i in $(seq 1 "${NUM_SLICES}"); do
  POOL_NAME="tpu-np-${i}"
  if gcloud container node-pools describe "${POOL_NAME}" --cluster="${CLUSTER}" --zone="${ZONE}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
    echo "  Node pool '${POOL_NAME}' already exists; skipping."
  else
    echo "  Creating node pool '${POOL_NAME}'..."
    gcloud container node-pools create "${POOL_NAME}" \
      --project="${PROJECT_ID}" \
      --zone="${ZONE}" \
      --cluster="${CLUSTER}" \
      --machine-type="${TPU_MACHINE_TYPE}" \
      --num-nodes="${WORKERS_PER_SLICE}" \
      --scopes=storage-full,gke-default,cloud-platform \
      --workload-metadata=GCE_METADATA \
      "${TPU_TOPOLOGY_FLAGS[@]}" \
      "${SPOT_FLAG[@]}" \
      --quiet
  fi
done

# 4. Fetch kubectl credentials
echo "[4/5] Configuring kubectl credentials..."
gcloud container clusters get-credentials "${CLUSTER}" \
  --zone="${ZONE}" \
  --project="${PROJECT_ID}"
kubectl config set-context --current --namespace=default

# 5. Install JobSet API for Pathways orchestration
echo "[5/5] Installing JobSet API (${JOBSET_VERSION})..."
kubectl apply --server-side -f "https://github.com/kubernetes-sigs/jobset/releases/download/${JOBSET_VERSION}/manifests.yaml"
kubectl rollout status deployment/jobset-controller-manager -n jobset-system --timeout=180s

echo ""
echo "Cluster nodes:"
kubectl get nodes -L cloud.google.com/gke-nodepool,cloud.google.com/gke-tpu-accelerator,cloud.google.com/gke-tpu-topology
echo ""
echo "JobSet controller pods:"
kubectl get pods -n jobset-system
echo ""
echo "Setup complete."
