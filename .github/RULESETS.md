# Repository Governance, Branch Rulesets & Release Operations

This guide documents the GitHub repository settings that pair with the `.github/` workflows in `Arjob-Das/Scalable-Weather-Forecast-WebApp`.

---

## 1. Branch Ruleset for `main`

Configure under **Settings -> Rules -> Rulesets -> New branch ruleset** (or apply via GitHub CLI once `gh auth login` is configured):

- **Ruleset name**: `Protect main`
- **Enforcement status**: `Active`
- **Target branches**: Default branch (`main`)
- **Rules**:
  - [x] **Restrict deletions**
  - [x] **Block force pushes**
  - [x] **Require a pull request before merging**
    - Required approvals: `0` while solo-maintaining (`1` once a second maintainer joins — GitHub forbids self-approval)
    - [ ] Require review from Code Owners (`.github/CODEOWNERS`) — keep unchecked while solo-maintaining to avoid self-approval deadlock; enable alongside `1` required approval for multi-contributor teams
    - [x] Dismiss stale pull request approvals when new commits are pushed
  - [x] **Require status checks to pass**
    - [x] Require branches to be up to date before merging
    - Required checks:
      - `CI Required Gate` (from `.github/workflows/ci.yml`)
      - `Path & Artifact Policy Guardrails` (from `.github/workflows/pr-review.yml`)
  - [x] **Require linear history** (pair with **Squash merging** so `main` stays Conventional-Commit-clean for Release Please)

### Optional `gh api` Payload

```bash
gh api \
  --method POST \
  -H "Accept: application/vnd.github+json" \
  /repos/Arjob-Das/Scalable-Weather-Forecast-WebApp/rulesets \
  --input - <<'JSON'
{
  "name": "Protect main",
  "target": "branch",
  "enforcement": "active",
  "conditions": {
    "ref_name": {
      "include": ["~DEFAULT_BRANCH"],
      "exclude": []
    }
  },
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" },
    { "type": "required_linear_history" },
    {
      "type": "pull_request",
      "parameters": {
        "required_approving_review_count": 0,
        "dismiss_stale_reviews_on_push": true,
        "require_code_owner_review": false,
        "require_last_push_approval": false,
        "required_review_thread_resolution": true
      }
    },
    {
      "type": "required_status_checks",
      "parameters": {
        "strict_required_status_checks_policy": true,
        "required_status_checks": [
          { "context": "CI Required Gate" },
          { "context": "Path & Artifact Policy Guardrails" }
        ]
      }
    }
  ]
}
JSON
```

---

## 2. General Repository Settings & Secrets

1. **Features** (*Settings -> General -> Features*):
   - Enable **Issues** (structured via `.github/ISSUE_TEMPLATE/*.yml`, blank issues disabled).
   - Enable **Discussions** (Q&A routed here from `ISSUE_TEMPLATE/config.yml`).
2. **Pull Requests** (*Settings -> General -> Pull Requests*):
   - Enable **Allow squash merging** (default commit title: *Pull request title*).
   - Enable **Automatically delete head branches**.
3. **Code Security & Analysis** (*Settings -> Code security*):
   - Enable **Dependabot alerts**, **Dependabot security updates**, and **Dependabot version updates** (`.github/dependabot.yml`).
   - Enable **Secret scanning** and **Push protection**.
4. **Actions & Tokens** (*Settings -> Secrets and variables -> Actions*):
   - **GHCR publishing**: Uses OIDC + short-lived `GITHUB_TOKEN` (no long-lived registry passwords required).
   - **Release Please CI trigger** *(optional)*: If you want `CI` to run automatically on the bot-opened Release PR, prefer a **GitHub App installation token** (whose actor ends with `[bot]`, avoiding duplicate `release` event triggers) with `contents: write` + `pull-requests: write` stored as secret `RELEASE_PLEASE_TOKEN`.
   - **Advisory AI PR review** *(optional)*: Disabled by default so local IDE/Ollama/Codex reviews stay primary. To enable in GitHub Actions, set repo variable `ENABLE_AI_PR_REVIEW=true` and secret `OPENAI_API_KEY` (optionally `AI_REVIEW_BASE_URL` and `AI_REVIEW_MODEL`).
   - **Project board routing** *(optional)*: Set repo variable `PROJECT_URL` and secret `PROJECTS_TOKEN` to auto-add new issues to a GitHub Project v2 board.

---

## 3. Model Artifact & Environment Promotion Hygiene

1. **Never commit weights to `main`**: `.pth`, `.pt`, `.h5`, `.onnx`, `.parquet`, `.ckpt`, `.safetensors`, and `.db` blobs are blocked in PRs by `pr-review.yml`.
2. **Attach versioned checkpoints to Releases**:
   - Note: Because `ml-service/pretrained/*` is gitignored, CI-built GHCR `ml-service` images contain only `.gitkeep` in `/app/pretrained_baked/`. When running GHCR images in Kubernetes, download and verify the versioned release assets into the `/app/pretrained` volume (or seed the hostPath/PVC) before rollout.
   ```bash
   # After running `python ml-service/train_local.py`:
   sha256sum ml-service/pretrained/global_weather_model.pth \
             ml-service/pretrained/model_config.json \
             ml-service/pretrained/scaler_params.json \
             ml-service/pretrained/training_cities.json
   # Update ml-service/model-artifacts.manifest.json with the SHA-256 digests, then upload assets:
   gh release upload v0.2.0 ml-service/pretrained/* --clobber
   ```
3. **Promote immutable tags, never `latest`**:
   - Release Please publishes `ghcr.io/arjob-das/scalable-weather-forecast-webapp/<service>:vX.Y.Z` and `:sha-<short>` with SBOM and OIDC build provenance attestation.
   - Promote from staging to production by bumping the explicit tag in deployment manifests via PR.

---

## 4. Verification Checklist (Post-Push)

- [ ] **Issue forms**: Open one test issue from each YAML template (`Bug Report`, `Feature / Architecture Plan`, `Model / Data / Training Issue`) and confirm blank issues are disabled, labels (`type:bug`, `type:feature`, `area:ml`, `triage`, `needs-plan-review`) are applied, and `issue-triage.yml` adds component `area:*` labels.
- [ ] **PR gate**: Open a draft PR with an intentional lint/test failure (or a dummy `.pth` file) and confirm `CI Required Gate` / `Path & Artifact Policy Guardrails` blocks merge into `main`.
- [ ] **Release chain**: Squash-merge a `feat:` PR to `main` and confirm `release-please.yml` opens a Release PR updating `CHANGELOG.md` and `frontend/package.json` without manual tag edits; merging that Release PR creates the `v*` tag, GitHub Release, and immutable GHCR images.
