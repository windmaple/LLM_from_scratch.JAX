#!/usr/bin/env bash
# Deletes the GKE cluster and all associated TPU/CPU node pools.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-weiwe-jax-gemma-demos}"
ZONE="${ZONE:-us-south1-a}"
CLUSTER="${CLUSTER:-gpt2-pathways}"

echo "Deleting GKE cluster '${CLUSTER}' in ${ZONE} (project: ${PROJECT_ID})..."
gcloud container clusters delete "${CLUSTER}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --quiet
echo "Cluster deleted."
