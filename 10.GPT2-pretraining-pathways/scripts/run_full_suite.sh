#!/usr/bin/env bash
# Launches a server-side Kubernetes Job on GKE that runs all 4 GPT-2 variants
# (gpt2-base -> gpt2-medium -> gpt2-large -> gpt2-xl) sequentially to completion,
# immune to local machine disconnects.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE_URI="${IMAGE_URI:-us-docker.pkg.dev/weiwe-jax-gemma-demos/gpt2-pathways/trainer:jax-0.12.1}"

if [[ -n "${WANDB_API_KEY:-}" ]]; then
  echo "Syncing WANDB_API_KEY to Kubernetes secret 'wandb-creds'..."
  kubectl create secret generic wandb-creds \
    --from-literal=WANDB_API_KEY="${WANDB_API_KEY}" \
    --dry-run=client -o yaml | kubectl apply -f - >/dev/null
fi

echo "Applying namespace-scoped RBAC for gpt2-suite-orchestrator..."
cat <<'EOF' | kubectl apply -f -
apiVersion: v1
kind: ServiceAccount
metadata:
  name: gpt2-orchestrator
  namespace: default
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: gpt2-orchestrator-role
  namespace: default
rules:
  - apiGroups: ["jobset.x-k8s.io"]
    resources: ["jobsets"]
    verbs: ["get", "list", "watch", "create", "delete", "patch", "update"]
  - apiGroups: [""]
    resources: ["pods"]
    verbs: ["get", "list", "watch"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: gpt2-orchestrator-binding
  namespace: default
subjects:
  - kind: ServiceAccount
    name: gpt2-orchestrator
    namespace: default
roleRef:
  kind: Role
  name: gpt2-orchestrator-role
  apiGroup: rbac.authorization.k8s.io
EOF

echo "Uploading all 4 JobSet manifests into ConfigMap 'gpt2-suite-manifests'..."
kubectl create configmap gpt2-suite-manifests \
  --from-file=gpt2-base.yaml="${PROJECT_DIR}/k8s/gpt2-base-jobset.yaml" \
  --from-file=gpt2-medium.yaml="${PROJECT_DIR}/k8s/gpt2-medium-jobset.yaml" \
  --from-file=gpt2-large.yaml="${PROJECT_DIR}/k8s/gpt2-large-jobset.yaml" \
  --from-file=gpt2-xl.yaml="${PROJECT_DIR}/k8s/gpt2-xl-jobset.yaml" \
  --dry-run=client -o yaml | kubectl apply -f -

echo "Cleaning up any previous orchestrator Job..."
kubectl delete job gpt2-suite-orchestrator --ignore-not-found=true >/dev/null
kubectl wait --for=delete pod -l job-name=gpt2-suite-orchestrator --timeout=60s 2>/dev/null || true

echo "Launching server-side gpt2-suite-orchestrator Job on default-pool..."
cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: gpt2-suite-orchestrator
  namespace: default
spec:
  backoffLimit: 0
  template:
    spec:
      serviceAccountName: gpt2-orchestrator
      restartPolicy: Never
      nodeSelector:
        cloud.google.com/gke-nodepool: default-pool
      containers:
        - name: orchestrator
          image: ${IMAGE_URI}
          imagePullPolicy: Always
          command:
            - python3
            - -u
            - -c
            - |
              import json, ssl, time, urllib.error, urllib.request, yaml

              API = "https://kubernetes.default.svc"
              TOKEN = open("/var/run/secrets/kubernetes.io/serviceaccount/token").read().strip()
              CTX = ssl.create_default_context(cafile="/var/run/secrets/kubernetes.io/serviceaccount/ca.crt")

              def k8s_req(method, path, body=None):
                data = json.dumps(body).encode() if body is not None else None
                headers = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/json"}
                if data is not None:
                  headers["Content-Type"] = "application/json"
                req = urllib.request.Request(f"{API}{path}", data=data, headers=headers, method=method)
                with urllib.request.urlopen(req, context=CTX, timeout=30) as resp:
                  return json.loads(resp.read().decode())

              def delete_jobset_and_wait(name):
                try:
                  k8s_req("DELETE", f"/apis/jobset.x-k8s.io/v1alpha2/namespaces/default/jobsets/{name}")
                  print(f"[orchestrator] Requested delete of JobSet/{name}", flush=True)
                except urllib.error.HTTPError as e:
                  if e.code != 404:
                    raise
                for _ in range(90):
                  pods = k8s_req("GET", f"/api/v1/namespaces/default/pods?labelSelector=jobset.sigs.k8s.io/jobset-name%3D{name}")
                  if not pods.get("items"):
                    return
                  time.sleep(3)

              def run_jobset(manifest_path):
                doc = yaml.safe_load(open(manifest_path))
                name = doc["metadata"]["name"]
                print(f"[orchestrator] === Starting JobSet '{name}' ({manifest_path}) ===", flush=True)
                delete_jobset_and_wait(name)
                k8s_req("POST", "/apis/jobset.x-k8s.io/v1alpha2/namespaces/default/jobsets", doc)
                print(f"[orchestrator] Created JobSet/{name}; monitoring until terminal state...", flush=True)
                last_log = 0.0
                while True:
                  time.sleep(15)
                  js = k8s_req("GET", f"/apis/jobset.x-k8s.io/v1alpha2/namespaces/default/jobsets/{name}")
                  status = js.get("status", {})
                  conds = {c["type"]: c["status"] for c in status.get("conditions", [])}
                  now = time.time()
                  if now - last_log >= 300:
                    print(f"[orchestrator] JobSet/{name} status: conditions={conds} restarts={status.get('restarts', 0)}", flush=True)
                    last_log = now
                  if conds.get("Completed") == "True":
                    print(f"[orchestrator] JobSet/{name} COMPLETED successfully!", flush=True)
                    delete_jobset_and_wait(name)
                    return
                  if conds.get("Failed") == "True":
                    raise RuntimeError(f"JobSet/{name} FAILED: {status}")

              for manifest in [
                  "/manifests/gpt2-base.yaml",
                  "/manifests/gpt2-medium.yaml",
                  "/manifests/gpt2-large.yaml",
                  "/manifests/gpt2-xl.yaml",
              ]:
                run_jobset(manifest)
              print("[orchestrator] === ALL 4 GPT-2 FULL TRAINING RUNS COMPLETED ===", flush=True)
          resources:
            requests:
              cpu: "250m"
              memory: "256Mi"
            limits:
              cpu: "1"
              memory: "512Mi"
          volumeMounts:
            - name: manifests
              mountPath: /manifests
              readOnly: true
      volumes:
        - name: manifests
          configMap:
            name: gpt2-suite-manifests
EOF

echo "Orchestrator Job submitted. Check status with:"
echo "  kubectl logs -f job/gpt2-suite-orchestrator"
echo "  kubectl get jobsets,pods"
