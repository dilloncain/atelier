# Atelier first-time setup.
# Points Atelier at an existing ComfyUI, or downloads the official ComfyUI
# Windows portable build (it includes its own Python and PyTorch).
# ASCII only: Windows PowerShell 5 reads scripts without a BOM as ANSI.

# Native tools (curl, tar, nvidia-smi) report through exit codes; cmdlets that must not fail use -ErrorAction Stop.
$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $PSScriptRoot
$Data = Join-Path $Root "data"
New-Item -ItemType Directory -Force -Path $Data -ErrorAction Stop | Out-Null

# Clear the "downloaded from the internet" mark from Atelier's own files so Smart App
# Control and SmartScreen stop blocking the launchers. Only touches this folder.
Get-ChildItem -Path $Root -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notlike "*ComfyUI_windows_portable*" } |
    Unblock-File -ErrorAction SilentlyContinue

function Write-Title($text) { Write-Host ""; Write-Host $text -ForegroundColor Yellow }
function Write-Ok($text) { Write-Host "  OK  $text" -ForegroundColor Green }
function Write-Warn2($text) { Write-Host "  !   $text" -ForegroundColor DarkYellow }

function Save-Settings([hashtable]$values) {
    $file = Join-Path $Data "settings.json"
    $obj = @{}
    if (Test-Path $file) {
        try {
            $existing = Get-Content $file -Raw | ConvertFrom-Json
            foreach ($p in $existing.PSObject.Properties) { $obj[$p.Name] = $p.Value }
        } catch { }
    }
    foreach ($k in $values.Keys) { $obj[$k] = $values[$k] }
    $json = $obj | ConvertTo-Json -Depth 5
    [IO.File]::WriteAllText($file, $json, (New-Object Text.UTF8Encoding $false))
}

function Save-Python([string]$exe) {
    [IO.File]::WriteAllText((Join-Path $Data "python.txt"), $exe, (New-Object Text.UTF8Encoding $false))
}

function Test-Python([string]$exe) {
    if (-not $exe -or -not (Test-Path $exe)) { return $false }
    try {
        $v = & $exe -c "import sys; print(sys.version_info >= (3, 10))" 2>$null
        return ($v -eq "True")
    } catch { return $false }
}

function Find-ComfyPython([string]$comfyDir) {
    foreach ($rel in @("venv\Scripts\python.exe", ".venv\Scripts\python.exe", "..\python_embeded\python.exe")) {
        $p = Join-Path $comfyDir $rel
        if (Test-Path $p) { return (Resolve-Path $p).Path }
    }
    return $null
}

function Resolve-ComfyDir([string]$picked) {
    # Accepts a folder or any file path inside/around ComfyUI (main.py, run_nvidia_gpu.bat, python.exe...).
    if (-not $picked) { return $null }
    $picked = $picked.Trim().Trim('"').Trim("'")
    if (-not (Test-Path $picked)) { return $null }
    $start = (Get-Item $picked)
    if (-not $start.PSIsContainer) { $start = $start.Directory }
    $dir = $start.FullName
    for ($i = 0; $i -lt 6 -and $dir; $i++) {
        foreach ($c in @($dir, (Join-Path $dir "ComfyUI"), (Join-Path $dir "ComfyUI_windows_portable\ComfyUI"))) {
            if ((Test-Path (Join-Path $c "main.py")) -and (Test-Path (Join-Path $c "comfy"))) { return (Resolve-Path $c).Path }
        }
        $dir = Split-Path $dir -Parent
    }
    return $null
}

function Find-ComfyInstalls {
    Write-Host "  Searching your drives for ComfyUI (up to a minute)..."
    $found = New-Object System.Collections.Generic.List[string]
    $check = {
        param($d)
        foreach ($c in @($d, (Join-Path $d "ComfyUI"))) {
            if ((Test-Path (Join-Path $c "main.py")) -and (Test-Path (Join-Path $c "comfy")) -and (Test-Path (Join-Path $c "folder_paths.py"))) {
                $r = (Resolve-Path $c).Path
                if (-not $found.Contains($r)) { $found.Add($r) }
            }
        }
    }
    $homeDir = $env:USERPROFILE
    foreach ($d in @("$homeDir\Documents\ComfyUI", "$homeDir\ComfyUI", "C:\AI\ComfyUI", "C:\ComfyUI",
                     (Join-Path (Split-Path $Root -Parent) "ComfyUI"), (Join-Path (Split-Path $Root -Parent) "ComfyUI_windows_portable"))) {
        if (Test-Path $d) { & $check $d }
    }
    $skip = 'Windows|Program Files|ProgramData|\$Recycle\.Bin|System Volume Information|AppData|node_modules|site-packages|\.git' 
    $drives = Get-PSDrive -PSProvider FileSystem | Where-Object { $_.Root -match '^[A-Z]:\\$' -and $_.Used -gt 0 }
    foreach ($drv in $drives) {
        Get-ChildItem -Path $drv.Root -Directory -Recurse -Depth 3 -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -like "ComfyUI*" -and $_.FullName -notmatch $skip } |
            ForEach-Object { & $check $_.FullName }
    }
    return $found
}

function Use-Existing {
    Write-Title "Find your ComfyUI"
    $list = @(Find-ComfyInstalls)
    if ($list.Count -gt 0) {
        Write-Host "  Found:"
        for ($i = 0; $i -lt $list.Count; $i++) {
            $py = Find-ComfyPython $list[$i]
            $note = if ($py) { "" } else { "  (no Python found next to it)" }
            Write-Host ("   {0}  {1}{2}" -f ($i + 1), $list[$i], $note)
        }
        Write-Host "   0  None of these - let me choose or paste the path"
        $pick = Read-Host "  Choose a number"
        $n = 0
        if ([int]::TryParse($pick, [ref]$n) -and $n -ge 1 -and $n -le $list.Count) {
            Set-Comfy $list[$n - 1]
            return
        }
    } else {
        Write-Host "  No ComfyUI found automatically."
    }
    Write-Title "Choose your ComfyUI folder"
    Write-Host "  Pick the folder that contains ComfyUI's main.py (for the portable build, the"
    Write-Host "  ComfyUI_windows_portable folder works too). A folder picker is opening..."
    $picked = $null
    try {
        Add-Type -AssemblyName System.Windows.Forms
        $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
        $dlg.Description = "Select your ComfyUI folder (the one with main.py)"
        $dlg.ShowNewFolderButton = $false
        if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $picked = $dlg.SelectedPath }
    } catch { }
    if (-not $picked) { $picked = Read-Host "  Or paste its path (a folder or any file inside it, e.g. main.py)" }
    $dir = Resolve-ComfyDir $picked.Trim('"', ' ')
    if (-not $dir) { Write-Warn2 "No main.py found there. Run setup again and pick the ComfyUI folder."; return }
    Set-Comfy $dir
}

function Set-Comfy([string]$dir) {
    Write-Ok "ComfyUI found at $dir"
    $py = Find-ComfyPython $dir
    $settings = @{ comfy_dir = $dir }
    if (-not $py) {
        Write-Warn2 "Couldn't find ComfyUI's own Python (venv or python_embeded)."
        $typed = Read-Host "  Path to the python.exe you start ComfyUI with (Enter to skip)"
        if ($typed) { $py = $typed.Trim('"', ' '); $settings["comfy_python"] = $py }
    }
    Save-Settings $settings
    if ($py -and (Test-Python $py)) { Save-Python $py; Write-Ok "Atelier will run with $py" }
    else { Write-Warn2 "Atelier will look for Python 3.10+ on your PC (py or python) when it starts." }
}

function Get-GpuKind {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        try {
            $line = (& nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
            if ($line) {
                $parts = $line.Split(",")
                $cap = [double]::Parse($parts[1].Trim(), [Globalization.CultureInfo]::InvariantCulture)
                Write-Ok "GPU: $($parts[0].Trim())"
                if ($cap -lt 7.5) { return "nvidia_cu126" } else { return "nvidia" }
            }
        } catch { }
        return "nvidia"
    }
    $names = (Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }) -join "; "
    Write-Host "  GPU: $names"
    if ($names -match "AMD|Radeon") { return "amd" }
    if ($names -match "Intel\(R\) Arc") { return "intel" }
    return $null
}

function Expand-7z([string]$archive, [string]$dest) {
    # Windows 11's tar (libarchive) reads .7z; otherwise use 7-Zip if it's installed.
    & tar.exe -xf $archive -C $dest 2>$null
    if ($LASTEXITCODE -eq 0) { return $true }
    $seven = @("$env:ProgramFiles\7-Zip\7z.exe", "${env:ProgramFiles(x86)}\7-Zip\7z.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $seven -and (Get-Command winget -ErrorAction SilentlyContinue)) {
        Write-Host "  Installing 7-Zip with winget to unpack the download..."
        & winget install -e --id 7zip.7zip --silent --accept-package-agreements --accept-source-agreements | Out-Null
        $seven = @("$env:ProgramFiles\7-Zip\7z.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
    }
    if ($seven) { & $seven x $archive "-o$dest" -y | Out-Null; return ($LASTEXITCODE -eq 0) }
    return $false
}

function Install-KritaNodes([string]$comfyDir, [string]$py) {
    $nodes = @(
        @{ repo = "Acly/comfyui-tooling-nodes"; name = "comfyui-tooling-nodes" },
        @{ repo = "Acly/comfyui-inpaint-nodes"; name = "comfyui-inpaint-nodes" },
        @{ repo = "cubiq/ComfyUI_IPAdapter_plus"; name = "ComfyUI_IPAdapter_plus" },
        @{ repo = "Fannovel16/comfyui_controlnet_aux"; name = "comfyui_controlnet_aux" }
    )
    $custom = Join-Path $comfyDir "custom_nodes"
    foreach ($n in $nodes) {
        $target = Join-Path $custom $n.name
        if (Test-Path $target) { Write-Ok "$($n.name) already installed"; continue }
        Write-Host "  Downloading $($n.name)..."
        $zip = Join-Path $env:TEMP "$($n.name).zip"
        $tmp = Join-Path $env:TEMP "atelier-node-$($n.name)"
        & curl.exe -sSL -o $zip "https://github.com/$($n.repo)/archive/HEAD.zip"
        if ($LASTEXITCODE -ne 0) { Write-Warn2 "Download failed for $($n.name)"; continue }
        if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
        Expand-Archive -Path $zip -DestinationPath $tmp -Force -ErrorAction Stop
        $inner = Get-ChildItem $tmp -Directory | Select-Object -First 1
        Move-Item $inner.FullName $target -ErrorAction Stop
        Remove-Item $zip, $tmp -Recurse -Force -ErrorAction SilentlyContinue
        $req = Join-Path $target "requirements.txt"
        if (Test-Path $req) { & $py -s -m pip install -q -r $req }
        Write-Ok "$($n.name) installed"
    }
}

function Install-Portable {
    Write-Title "Install ComfyUI (official Windows portable build)"
    $kind = Get-GpuKind
    if (-not $kind) {
        Write-Warn2 "No supported GPU found (NVIDIA, AMD Radeon or Intel Arc). ComfyUI would run on the CPU, which is very slow."
        if ((Read-Host "  Install the NVIDIA build anyway? (y/N)") -notmatch "^[yY]") { return }
        $kind = "nvidia"
    }
    $dest = Join-Path $Root "ComfyUI_windows_portable"
    if (Test-Path (Join-Path $dest "ComfyUI\main.py")) {
        Write-Ok "ComfyUI is already installed in $dest"
    } else {
        $rel = Invoke-RestMethod "https://api.github.com/repos/Comfy-Org/ComfyUI/releases/latest" -Headers @{ "User-Agent" = "Atelier-setup" } -ErrorAction Stop
        $asset = $rel.assets | Where-Object { $_.name -eq "ComfyUI_windows_portable_$kind.7z" } | Select-Object -First 1
        if (-not $asset) { Write-Warn2 "Couldn't find the $kind build in ComfyUI $($rel.tag_name)."; return }
        $gb = [math]::Round($asset.size / 1GB, 1)
        $free = (Get-PSDrive ($Root.Substring(0, 1))).Free / 1GB
        Write-Host "  ComfyUI $($rel.tag_name), $($asset.name) ($gb GB download, about $([math]::Round($gb * 2.5)) GB unpacked)"
        if ($free -lt ($gb * 3 + 10)) { Write-Warn2 "Only $([math]::Round($free)) GB free on this drive - models need a lot of space too." }
        $archive = Join-Path $Root $asset.name
        Write-Host "  Downloading... (this can take a while)"
        & curl.exe -L --fail --retry 3 -C - -o $archive $asset.browser_download_url
        if ($LASTEXITCODE -ne 0) { Write-Warn2 "Download failed. Run setup again to resume."; return }
        Write-Host "  Unpacking..."
        if (-not (Expand-7z $archive $Root)) {
            Write-Warn2 "Couldn't unpack $($asset.name). Install 7-Zip (7-zip.org), then run setup again."
            return
        }
        Remove-Item $archive -Force
        Write-Ok "ComfyUI installed in $dest"
    }
    $comfy = Join-Path $dest "ComfyUI"
    $py = Join-Path $dest "python_embeded\python.exe"
    Save-Settings @{ comfy_dir = $comfy }
    Save-Python $py
    if ((Read-Host "  Also install the extra nodes the Krita AI Diffusion plugin needs? (y/N)") -match "^[yY]") {
        Install-KritaNodes $comfy $py
    }
}

Write-Host "Atelier setup" -ForegroundColor Yellow
Write-Host "  1  I already have ComfyUI - find it (or choose its folder)"
Write-Host "  2  Install ComfyUI for me (official portable build, about 2 GB)"
Write-Host "  3  Skip for now (you can set the folder later in Atelier > Settings)"
$choice = Read-Host "Choose 1, 2 or 3"
try {
    switch ($choice) {
        "1" { Use-Existing }
        "2" { Install-Portable }
        default { Write-Host "  Skipped." }
    }
} catch {
    Write-Warn2 "Setup stopped: $($_.Exception.Message)"
    exit 1
}

Write-Host ""
Write-Host "Tip: already have models in Automatic1111, Forge, Stability Matrix, SwarmUI or Fooocus?"
Write-Host "     In Atelier, open Library > Use models from other apps to use them without copying."
if ((Read-Host "`nStart Atelier now? (Y/n)") -notmatch "^[nN]") {
    Start-Process -FilePath (Join-Path $Root "Atelier.bat") -WorkingDirectory $Root
}
