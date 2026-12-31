## Linked Issue

<!-- Link the tracking issue or RFC plan (required unless trivial docs/chore). -->
Closes #

## Summary

<!-- Briefly explain what changed and why. Use a Conventional Commit PR title (e.g., feat(ml): ..., fix(k8s): ...). -->

## Affected Components

- [ ] `backend/` (Spring Boot / Java 21)
- [ ] `frontend/` (React / TypeScript / Vite / Nginx)
- [ ] `ml-service/` (PyTorch LSTM / training)
- [ ] `ai-service/` (Qwen2.5 LLM insights)
- [ ] `k8s/` / `docker-compose.yml` / `deploy.*`
- [ ] `.github/` (CI, PR guardrails, release chain)

## Test Evidence

<!-- Paste test commands run and key results (unit tests with mocked external APIs, lint, K8s validation, build). -->
- [ ] Python lint, typing, and unit tests (`ruff`, `mypy`, `pytest`)
- [ ] Backend unit tests (`cd backend && ./mvnw -B test`)
- [ ] Frontend lint & build (`cd frontend && npm run lint && npm run build`)
- [ ] Kubernetes manifest & YAML validation (`yamllint`, rendered `kubeconform`)
- [ ] Container build check (if any `Dockerfile` or dependency file changed)

## Migration, Config & Deployment Notes

<!-- Document any env var changes (`.env.example`), `weather-app-secrets` updates, DB schema changes, K8s `__TOKEN__` additions, or model artifact version/SHA-256 updates. Write "None" if not applicable. -->

## Pre-Merge Hygiene Checklist

- [ ] Linked issue (`Closes #<issue>`) is included above (or justified for standalone maintenance)
- [ ] **No secrets**: verified no `.env`, API keys, credentials, or `k8s/*secret*.yaml` are committed
- [ ] **No accidental weights/binaries**: verified no `.h5`, `.pt`, `.pth`, `.onnx`, `.parquet`, `.ckpt`, `.safetensors`, or `.db` blobs are committed to Git history
- [ ] PR title follows Conventional Commits (`feat:`, `fix:`, `feat!:`, `chore:`, `ci:`, `docs:`, etc.) for clean squash-merge release automation
