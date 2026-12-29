#!/usr/bin/env bash
# Stages the windmaple/OpenWebText-gpt2 dataset (train.bin & val.bin) into GCS
# by running a one-shot Kubernetes Job on the cluster's cpu-np node so that
# the ~18 GB dataset transfers entirely within GCP datacenter networking.
set -euo pipefail

GCS_DATA_PREFIX="${GCS_DATA_PREFIX:-gs://maxtext-weiwe/gpt2-pathways/data}"
IMAGE_URI="${IMAGE_URI:-us-docker.pkg.dev/weiwe-jax-gemma-demos/gpt2-pathways/trainer:jax-0.12.1}"
JOB_NAME="stage-openwebtext"

if [[ -z "${KAGGLE_USERNAME:-}" || -z "${KAGGLE_KEY:-}" ]]; then
  echo "ERROR: Please export KAGGLE_USERNAME and KAGGLE_KEY before running."
  exit 1
fi

if gcloud storage ls "${GCS_DATA_PREFIX}/train.bin" >/dev/null 2>&1 && \
   gcloud storage ls "${GCS_DATA_PREFIX}/val.bin" >/dev/null 2>&1; then
  echo "OpenWebText train.bin and val.bin already staged at ${GCS_DATA_PREFIX}."
  exit 0
fi

echo "Creating temporary Kubernetes secret for Kaggle credentials..."
kubectl delete secret kaggle-creds --ignore-not-found=true >/dev/null
kubectl create secret generic kaggle-creds \
  --from-literal=KAGGLE_USERNAME="${KAGGLE_USERNAME}" \
  --from-literal=KAGGLE_KEY="${KAGGLE_KEY}" >/dev/null

kubectl delete job "${JOB_NAME}" --ignore-not-found=true >/dev/null
kubectl wait --for=delete pod -l "job-name=${JOB_NAME}" --timeout=60s 2>/dev/null || true

echo "Launching data staging Job on cpu-np -> ${GCS_DATA_PREFIX}..."
cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: ${JOB_NAME}
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      nodeSelector:
        cloud.google.com/gke-nodepool: cpu-np
      containers:
      - name: stage-data
        image: ${IMAGE_URI}
        imagePullPolicy: Always
        command:
        - /bin/bash
        - -c
        - |
          set -euo pipefail
          mkdir -p /data
          cd /data
          if [ ! -f train.bin ] || [ ! -f val.bin ]; then
            echo "Downloading windmaple/OpenWebText-gpt2 from Kaggle..."
            curl -fSL --progress-bar \
              -u "\${KAGGLE_USERNAME}:\${KAGGLE_KEY}" \
              "https://www.kaggle.com/api/v1/datasets/download/windmaple/OpenWebText-gpt2" \
              -o /data/openwebtext.zip
            echo "Unzipping /data/openwebtext.zip..."
            unzip -o /data/openwebtext.zip -d /data
            rm -f /data/openwebtext.zip
          fi
          ls -lh /data/train.bin /data/val.bin
          python3 - <<'PY'
          import os
          from google.cloud import storage

          prefix = os.environ["GCS_DATA_PREFIX"].rstrip("/")
          without_scheme = prefix[len("gs://"):]
          bucket_name, base_path = without_scheme.split("/", 1)
          client = storage.Client()
          bucket = client.bucket(bucket_name)
          for fname in ("val.bin", "train.bin"):
            src = os.path.join("/data", fname)
            dst = f"{base_path}/{fname}"
            print(f"Uploading {src} -> gs://{bucket_name}/{dst} ...", flush=True)
            blob = bucket.blob(dst)
            blob.chunk_size = 64 * 1024 * 1024
            blob.upload_from_filename(src, timeout=1800)
            print(f"Uploaded {fname}.", flush=True)
          PY
          echo "OpenWebText staging complete!"
        envFrom:
        - secretRef:
            name: kaggle-creds
        env:
        - name: GCS_DATA_PREFIX
          value: "${GCS_DATA_PREFIX}"
        resources:
          requests:
            cpu: "8"
            memory: "16G"
          limits:
            cpu: "16"
            memory: "32G"
        volumeMounts:
        - name: local-data
          mountPath: /data
      volumes:
      - name: local-data
        hostPath:
          path: /var/tmp/gpt2-data
          type: DirectoryOrCreate
EOF

echo "Waiting for staging pod to start..."
for _ in $(seq 1 60); do
  POD_NAME="$(kubectl get pods -l "job-name=${JOB_NAME}" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)"
  PHASE="$(kubectl get pod "${POD_NAME}" -o jsonpath='{.status.phase}' 2>/dev/null || true)"
  if [[ -n "${POD_NAME}" && "${PHASE}" != "Pending" && -n "${PHASE}" ]]; then
    break
  fi
  sleep 2
done
echo "Streaming logs from ${POD_NAME}..."
kubectl logs -f "${POD_NAME}"

# Wait briefly for Job controller to record terminal status after pod exit
SUCCEEDED="0"
for _ in $(seq 1 30); do
  SUCCEEDED="$(kubectl get job "${JOB_NAME}" -o jsonpath='{.status.succeeded}' 2>/dev/null || true)"
  FAILED="$(kubectl get job "${JOB_NAME}" -o jsonpath='{.status.failed}' 2>/dev/null || true)"
  if [[ "${SUCCEEDED}" == "1" || "${FAILED}" == "1" ]]; then
    break
  fi
  sleep 1
done
kubectl delete job "${JOB_NAME}" --ignore-not-found=true >/dev/null
kubectl delete secret kaggle-creds --ignore-not-found=true >/dev/null
if [[ "${SUCCEEDED}" != "1" ]]; then
  echo "ERROR: Data staging job failed (succeeded=${SUCCEEDED:-0}, failed=${FAILED:-0})."
  exit 1
fi
echo "OpenWebText dataset is staged at ${GCS_DATA_PREFIX} (and cached on cpu-np at /var/tmp/gpt2-data)."
