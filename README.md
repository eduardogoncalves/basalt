# Basalt with image and video generation: CI branch

This fork of [jesdga95/basalt](https://github.com/jesdga95/basalt) keeps three kinds of branches:

| Branch | What it is |
| ------ | ---------- |
| `main` | Exact mirror of upstream `main`. Only fast-forwarded by the workflow, never committed to directly. |
| `sd-image-video` | The patch: image and video generation via stable-diffusion.cpp's `sd-server`, on top of an upstream release. Develop here. Python only. |
| `ci` (default branch) | Only this README, the GitHub Actions workflow and its scripts. It is the default branch because scheduled workflows run from the default branch, and keeping it apart from `main` lets `main` stay identical to upstream. |

## Workflow: `Sync, patch and release (Windows x64 CUDA 13)`

[`.github/workflows/windows-cuda-release.yml`](.github/workflows/windows-cuda-release.yml) runs daily at 06:00 UTC, on demand (Actions tab, "Run workflow") and when a push to `ci` changes `.github`:

1. **sync-main**: fast-forwards `main` to upstream. Needs the `SYNC_TOKEN` secret (below); without it the step only warns.
2. **prepare**: rebases the commits of `sd-image-video` onto the latest official release (`vX.Y.Z`) that has a Windows archive. If they no longer apply, the run stops and the summary lists the conflicting files: rebase `sd-image-video` by hand and run again. A patch that touches the C++/CUDA sources is refused, because the official programs would not have it.
3. **test**: the server's tests on the rebased source.
4. **windows-sd**: `sd-server.exe` (unslothai/stable-diffusion.cpp at `SD_COMMIT`, with its ggml patches and those of `.github/patches`) with CUDA for the RTX 5060 Ti only (sm_120), with WebM and WebP output. This is the only program compiled. The result is cached, so it is rebuilt only when `SD_COMMIT`, a patch or the build options change (GitHub drops a cache unused for 7 days).
5. **release**: publishes a release with the version and tag of the official one, with
   - `basalt-<tag>-windows-x64.zip`: the official `basalt*.exe`, the patched server, `bin/sd-server.exe` and its licenses
   - `sd-patches-<tag>.mbox`: the exact patch series applied

If neither the official release, `sd-image-video` nor `SD_COMMIT` changed since the last release, the run ends after `prepare`. If only the patch changed, the assets of the existing release are replaced. Use "force" to rebuild anyway.

To take a newer sd-server, change `SD_COMMIT` in the workflow. `.github/patches/*.patch` are applied to it (`git apply`): `sd-server-preview-frames.patch` puts all of a video's frames in a step's preview, side by side, for the console. After changing only a patch, run with "force".

## Using a release

1. Unpack `basalt-<tag>-windows-x64.zip` and run `uv sync` in its folder.
2. Copy `cublas64_13.dll` and `cublasLt64_13.dll` into `bin`, unless a CUDA 13 toolkit is on `PATH`. They are in the CUDA 13.5 DLLs zip of a llama.cpp release, and in [NVIDIA's cuBLAS archive](https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-13.10.0.20-archive.zip).
3. Write a config with a `media` block (`docs/configuration/media.md` in the archive) and start `bin\basalt.exe serve --config basalt_config.json`.

## One-time setup

1. **Push the branches** `ci` and `sd-image-video`, then Settings > General > Default branch: `ci`.
2. **Enable Actions**: Actions tab, "I understand my workflows, go ahead and enable them".
3. **`SYNC_TOKEN` secret** (to keep `main` synced): create a [fine-grained token](https://github.com/settings/personal-access-tokens/new) for this repository only, with *Actions*, *Contents* and *Workflows* set to *Read and write*, and save it under Settings > Secrets and variables > Actions as `SYNC_TOKEN`. The built-in `GITHUB_TOKEN` cannot push upstream commits that change `.github/workflows`, so it cannot sync `main`. The sync also uses it to disable the upstream workflows in this fork.
4. Run the workflow once from the Actions tab.
