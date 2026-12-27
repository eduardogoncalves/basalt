# Installs the parts of a CUDA release that compile and link sd-server, from NVIDIA's redistributable archives: the
# same tree the installer lays down, without its other several GB. Each archive is checked against NVIDIA's SHA-256.
param([Parameter(Mandatory)][string]$Release)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$base = "https://developer.download.nvidia.com/compute/cuda/redist"
$packages = Invoke-RestMethod "$base/redistrib_$Release.json"
$cuda = "C:\CUDA\$Release"
New-Item -ItemType Directory -Force $cuda | Out-Null

foreach ($name in "cuda_crt", "cuda_cudart", "cuda_nvcc", "cuda_nvrtc", "cuda_nvtx", "cuda_nvml_dev", "cuda_profiler_api",
                  "libnvvm", "cccl", "libcublas") {
    $package = $packages.$name.'windows-x86_64'
    if (-not $package) { throw "CUDA $Release has no windows-x86_64 $name" }
    $zip = Join-Path $env:RUNNER_TEMP "$name.zip"
    Invoke-WebRequest "$base/$($package.relative_path)" -OutFile $zip
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $package.sha256) { throw "$name does not have NVIDIA's SHA-256" }
    # an archive holds one top-level folder; its contents merge into the toolkit
    $unpacked = Join-Path $env:RUNNER_TEMP "cuda-$name"
    Expand-Archive $zip $unpacked
    Get-ChildItem "$unpacked\*\*" | Copy-Item -Destination $cuda -Recurse -Force
    Remove-Item -Recurse -Force $zip, $unpacked
}

& "$cuda\bin\nvcc.exe" --version
if ($LASTEXITCODE -ne 0) { throw "nvcc does not run" }
"CUDA_PATH=$cuda" | Out-File $env:GITHUB_ENV -Append -Encoding utf8
"$cuda\bin" | Out-File $env:GITHUB_PATH -Append -Encoding utf8
