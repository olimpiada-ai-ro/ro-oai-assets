# MLCompete assets

Public, versioned assets used by [MLCompete](https://platform.olimpiada-ai.ro), including the canonical Google Colab starter notebooks.

## Problem workspace notebook

`notebooks/mlcompete/problem-workspace.ipynb` is the single source of truth for the one-click **Work in Google Colab** flow on MLCompete problem pages. The platform downloads this public notebook, replaces its one-time workspace-code placeholder in memory, and creates a new private copy in the user's Google Drive. Google handles its own authentication. MLCompete requests only the narrow `drive.file` permission and cannot browse unrelated Drive files.

The committed notebook must remain safe to open directly. If it has not been personalized by MLCompete, its first code cell asks for a short-lived workspace code without echoing it and connects to the production API. Personalized copies receive both a one-time launch ticket and the validated API origin of the platform environment that created them. Runtime credentials remain in memory and must never be written to notebook outputs, Drive, environment variables, or files.

After this repository is public, the canonical Colab URL is:

```text
https://colab.research.google.com/github/olimpiada-ai-ro/ro-oai-assets/blob/main/notebooks/mlcompete/problem-workspace.ipynb
```

The raw URL used by the MLCompete frontend is:

```text
https://raw.githubusercontent.com/olimpiada-ai-ro/ro-oai-assets/main/notebooks/mlcompete/problem-workspace.ipynb
```

### Problem baselines

Two more cells are tagged so the platform can tailor a notebook to a problem with a baseline (`metadata.mlcompete.schemaVersion` 2):

- `mlcompete-solution` writes `{WORKSPACE}/solution.py`. When the problem has a baseline, MLCompete replaces this cell's body with the baseline, which must define `main(dataset_path, output_path)` and write a `submission.<ext>` file next to `solution.py`.
- `mlcompete-submit` stays commented out by default. For a baseline problem outside a running competition, MLCompete makes it submit, so **Runtime → Run all** produces a first score.

The cell in between runs `solution.py` and picks up the newest `submission.*` file it wrote.

## Academia AI

`notebooks/academia/{slug}-{ro,en}.ipynb` contains the public Google Colab copies of the teaching notebooks on [Academia AI](https://ai-academia.ro/ro/laborator#colab). Run them in order on a CPU. Examples use synthetic data and stay separate from the MLCompete workspace. No launch tickets, Drive mounts, Academy sessions or submissions are needed.

The Academy repository maintains the original downloads. Publish only reviewed, output-free files from `apps/web/public/notebooks`. Each pair shares identical Python cells and has `metadata.academia` with schema version 1, slug and locale. Run the validator, push the reviewed assets, then pin the resulting commit in the Academy notebook registry. Never copy the private course catalog, exercise tests, credentials or student files here.

## Validation

Run the repository validator before publishing notebook changes:

```bash
python3 scripts/validate_notebooks.py
```

It checks notebook structure, MLCompete metadata, the single injection placeholder, expected API routes and authentication header, absence of outputs and obvious committed secrets, and Python syntax. CI runs the same command for every pull request and push to `main`.

When adding another notebook integration, give it explicit schema metadata and extend the validator before connecting it to production.

## Platform deployment checklist

The assets repository must be publicly readable before enabling one-click launch. The platform frontend verifies the canonical notebook's exact SHA-256 before personalizing it, so every notebook change must be paired with an updated pinned digest in `ro-oai-frontend/lib/google-colab-launch.ts`.

The frontend also needs a dedicated Google OAuth **Web application** client:

1. Enable the Google Drive API in its Google Cloud project.
2. Configure the OAuth consent screen with only `https://www.googleapis.com/auth/drive.file`.
3. Add `https://platform.olimpiada-ai.ro` as an Authorized JavaScript origin, plus the exact local origin used for development.
4. Set the frontend build variable `NEXT_PUBLIC_GOOGLE_DRIVE_CLIENT_ID` to the public client ID. No Google client secret is used or stored.

The platform creates a new private notebook per launch. It does not list Drive files, request a refresh token, mount Drive, or create sharing permissions. Managed school accounts that block Drive authorization can use the public notebook and a temporary human-readable workspace code instead.
