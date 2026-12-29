#!/usr/bin/env bash
# Builds, tests (via pytest in container), and pushes the GPT-2 Pathways
# trainer image to Artifact Registry using Cloud Build (native linux/amd64).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROJECT_ID="${PROJECT_ID:-weiwe-jax-gemma-demos}"
AR_LOCATION="${AR_LOCATION:-us}"
AR_REPO="${AR_REPO:-gpt2-pathways}"
IMAGE_NAME="${IMAGE_NAME:-trainer}"
IMAGE_TAG="${IMAGE_TAG:-jax-0.12.1}"
IMAGE_URI="${AR_LOCATION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/${IMAGE_NAME}:${IMAGE_TAG}"

echo "Building and testing ${IMAGE_URI} via Cloud Build..."
gcloud builds submit "${PROJECT_DIR}" \
  --project="${PROJECT_ID}" \
  --config="${PROJECT_DIR}/cloudbuild.yaml" \
  --substitutions="_IMAGE_URI=${IMAGE_URI}"

echo "Successfully built, tested, and pushed: ${IMAGE_URI}"
