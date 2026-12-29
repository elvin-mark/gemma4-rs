# Kubernetes Deployment (`k8s/`)

Kustomize manifests for deploying `gemma4 serve` (OpenAI / `llama-server`-compatible HTTP+SSE server) on Kubernetes across **CPU**, **NVIDIA CUDA**, and **Vulkan GPU** nodes.

## Layout

```text
k8s/
├── base/
│   ├── kustomization.yaml   # Common labels & base resources
│   ├── configmap.yaml       # GEMMA4_* environment variables
│   ├── pvc.yaml             # PersistentVolumeClaim mounted at /models
│   ├── deployment.yaml      # Deployment with /health startup, readiness, & liveness probes
│   └── service.yaml         # ClusterIP Service exposing port 8080
└── overlays/
    ├── cpu/                 # Uses gemma4-rs:cpu with GEMMA4_DEVICE=cpu
    ├── cuda/                # Uses gemma4-rs:cuda with nvidia.com/gpu: 1
    └── vulkan/              # Uses gemma4-rs:latest with /dev/dri mounted
```

## Build & Push Images

Build the matching target from the repository root [Dockerfile](../Dockerfile) and push it to your container registry (updating `images:` in the overlay `kustomization.yaml` if needed):

```bash
# CPU-only image
docker build --target cpu -t gemma4-rs:cpu .

# NVIDIA CUDA (NVRTC) image
docker build --target cuda -t gemma4-rs:cuda .

# Vulkan + CPU image (default target)
docker build -t gemma4-rs:latest .
```

## Deploy

Apply the overlay matching your cluster nodes:

```bash
# CPU-only deployment
kubectl apply -k k8s/overlays/cpu

# NVIDIA CUDA GPU deployment (requires NVIDIA Device Plugin / GPU Operator)
kubectl apply -k k8s/overlays/cuda

# Vulkan GPU deployment (AMD / Intel GPUs via /dev/dri)
kubectl apply -k k8s/overlays/vulkan
```

## Verify & Test

```bash
# Watch startup (first start may download the model into the /models PVC)
kubectl rollout status deployment/gemma4

# Forward port 8080 locally
kubectl port-forward svc/gemma4 8080:8080

# Health check & chat completion
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma4",
    "messages": [{"role": "user", "content": "Hello from Kubernetes!"}]
  }'
```

## Customization

- **Model & KV cache settings**: Edit [base/configmap.yaml](base/configmap.yaml) (or patch `gemma4-config` in your overlay):
  - `GEMMA4_MODEL`: Built-in alias (`e2b`, `e4b`, `26b-a4b`, `embeddinggemma2`), HuggingFace spec (`hf://org/repo:Q4_K_M`), or a local path inside `/models`.
  - `GEMMA4_KV_TYPE`: `f16` *(default)*, `q8_0` (lower RAM/VRAM for long contexts), or `f32` (CPU only).
  - `GEMMA4_THREADS`: Set to match your container's CPU `limits.cpu` when running on CPU so the worker pool doesn't oversubscribe cgroup quotas.
  - `GEMMA4_MMPROJ` / `GEMMA4_MTP`: Optional companion multimodal projector or MTP speculative drafter paths.
- **Gated HuggingFace models**: Create an optional secret named `gemma4-hf-token` with key `token` (already wired as `optional: true` in [base/deployment.yaml](base/deployment.yaml)):
  ```bash
  kubectl create secret generic gemma4-hf-token --from-literal=token="$HF_TOKEN"
  ```
- **Model storage size**: Adjust `spec.resources.requests.storage` in [base/pvc.yaml](base/pvc.yaml) (default `20Gi`; increase to `30Gi+` for `26B-A4B`).
- **Vulkan GPU scheduling**: If your cluster uses the Intel (`gpu.intel.com/i915`) or AMD (`amd.com/gpu`) Kubernetes device plugin, replace the `/dev/dri` `hostPath` volume in [overlays/vulkan/patch.yaml](overlays/vulkan/patch.yaml) with the corresponding extended resource request.
