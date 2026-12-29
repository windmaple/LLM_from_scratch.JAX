#!/usr/bin/env bash
# Submits a Pathways JobSet manifest (gpt2-large, gpt2-xl, or custom YAML) and
# streams logs from the single-controller user-workload container.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

TARGET="${1:-gpt2-large}"
case "${TARGET}" in
  gpt2|gpt2-base)
    MANIFEST="${PROJECT_DIR}/k8s/gpt2-base-jobset.yaml"
    JOBSET_NAME="gpt2-base"
    ;;
  gpt2-medium)
    MANIFEST="${PROJECT_DIR}/k8s/gpt2-medium-jobset.yaml"
    JOBSET_NAME="gpt2-medium"
    ;;
  gpt2-large)
    MANIFEST="${PROJECT_DIR}/k8s/gpt2-large-jobset.yaml"
    JOBSET_NAME="gpt2-large"
    ;;
  gpt2-xl)
    MANIFEST="${PROJECT_DIR}/k8s/gpt2-xl-jobset.yaml"
    JOBSET_NAME="gpt2-xl"
    ;;
  interactive)
    MANIFEST="${PROJECT_DIR}/k8s/interactive-jobset.yaml"
    JOBSET_NAME="gpt2-interactive"
    ;;
  *)
    MANIFEST="${TARGET}"
    JOBSET_NAME="$(awk '/^metadata:/{in_m=1;next} in_m && /^  name:/{gsub(/"/, "", $2); print $2; exit}' "${MANIFEST}")"
    ;;
esac

if [[ -n "${WANDB_API_KEY:-}" ]]; then
  echo "Syncing WANDB_API_KEY to Kubernetes secret 'wandb-creds'..."
  kubectl create secret generic wandb-creds \
    --from-literal=WANDB_API_KEY="${WANDB_API_KEY}" \
    --dry-run=client -o yaml | kubectl apply -f - >/dev/null
fi

echo "Recreating Pathways JobSet '${JOBSET_NAME}' from ${MANIFEST}..."
kubectl delete jobset "${JOBSET_NAME}" --ignore-not-found=true
# Wait for previous pods to terminate so TPU slices are completely free.
kubectl wait --for=delete pod -l "jobset.sigs.k8s.io/jobset-name=${JOBSET_NAME}" --timeout=180s 2>/dev/null || true

kubectl apply -f "${MANIFEST}"
echo "Waiting for pathways-head pod to be scheduled..."
for _ in $(seq 1 60); do
  HEAD_POD="$(kubectl get pods -l "jobset.sigs.k8s.io/jobset-name=${JOBSET_NAME},jobset.sigs.k8s.io/replicatedjob-name=pathways-head" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)"
  if [[ -n "${HEAD_POD}" ]]; then
    break
  fi
  sleep 2
done

echo "Head pod: ${HEAD_POD}"
kubectl get pods -l "jobset.sigs.k8s.io/jobset-name=${JOBSET_NAME}"

if [[ "${TARGET}" == "interactive" ]]; then
  echo "Waiting for interactive Pathways head pod to become Ready..."
  kubectl wait --for=condition=Ready "pod/${HEAD_POD}" --timeout=300s
  echo "Interactive Pathways cluster ready! Forward port 29000 with:"
  echo "  kubectl port-forward ${HEAD_POD} 29000:29000"
  exit 0
fi

echo "Waiting for pathways-rm, pathways-proxy, and user-workload to start..."
for _ in $(seq 1 180); do
  PHASE="$(kubectl get pod "${HEAD_POD}" -o jsonpath='{.status.containerStatuses[?(@.name=="user-workload")].state}' 2>/dev/null || true)"
  if [[ "${PHASE}" == *"running"* || "${PHASE}" == *"terminated"* ]]; then
    break
  fi
  sleep 3
done

echo "Streaming logs from ${HEAD_POD} (container: user-workload)..."
kubectl logs -f "${HEAD_POD}" -c user-workload

# Report container exit status accurately
EXIT_CODE="$(kubectl get pod "${HEAD_POD}" -o jsonpath='{.status.containerStatuses[?(@.name=="user-workload")].state.terminated.exitCode}' 2>/dev/null || echo 0)"
if [[ -n "${EXIT_CODE}" && "${EXIT_CODE}" != "0" ]]; then
  echo "ERROR: user-workload exited with code ${EXIT_CODE}"
  exit "${EXIT_CODE}"
fi
