# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from .analyzer import sha256_file


MTP_ROOT_RE = re.compile(r"^(este computador|this pc|meu computador|computador|my computer)[\\/]", re.IGNORECASE)
MTP_WAYPOINT_RE = re.compile(
    r"(internal storage|armazenamento interno|phone storage)[\\/]android[\\/]data[\\/]dji\.go\.v5[\\/]files[\\/]waypoint",
    re.IGNORECASE,
)


def looks_like_windows_mtp_path(raw_path: str | None) -> bool:
    text = str(raw_path or "").strip()
    if not text:
        return False
    normalized = text.replace("\\", "/").lstrip("/")
    real_path = text.startswith("/") or re.match(r"^[a-zA-Z]:[\\/]", text) is not None
    return bool(MTP_ROOT_RE.search(normalized)) or (bool(MTP_WAYPOINT_RE.search(normalized)) and not real_path)


def windows_path_to_wsl_path(raw_path: str) -> str | None:
    match = re.match(r"^([a-zA-Z]):[\\/](.*)$", raw_path.strip())
    if not match:
        return None
    drive = match.group(1).lower()
    rest = match.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return slug[:96] or "android_mtp"


def _powershell_exe() -> str | None:
    for candidate in (
        "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
        shutil.which("powershell.exe"),
        shutil.which("pwsh.exe"),
    ):
        if candidate and Path(candidate).exists():
            return str(candidate)
    return None


class MtpBridgeError(RuntimeError):
    pass


class WindowsMtpWaypointBridge:
    """Bridge Android MTP shell folders into a real staging directory.

    Windows exposes "Este Computador\\Phone\\Internal storage" through Shell.Application,
    not as a normal filesystem path. The existing transactional installer still needs
    a real directory, so this bridge copies the DJI Fly waypoint folder to a controlled
    Windows staging path, lets the normal installer operate there, then copies only the
    changed mission files back through Shell.Application.
    """

    def __init__(self, runtime_dir: Path) -> None:
        self.runtime_dir = Path(runtime_dir)

    @property
    def available(self) -> bool:
        return _powershell_exe() is not None

    def discover_waypoint_locations(self, query: str | None = None) -> dict[str, Any]:
        shell = _powershell_exe()
        if not shell:
            return {
                "ok": False,
                "windows_available": False,
                "candidates": [],
                "error": "Windows PowerShell is not available from this WSL process.",
            }
        completed = _run_powershell(shell, _discover_script(), {}, timeout=60)
        if completed.returncode != 0:
            return {
                "ok": False,
                "windows_available": True,
                "candidates": [],
                "error": (completed.stderr or completed.stdout or "Windows waypoint discovery failed.").strip(),
            }
        data = _last_json(completed.stdout)
        candidates = _postprocess_discovery_candidates(data.get("candidates") or [])
        if query:
            needle = str(query).casefold()
            candidates = [
                item for item in candidates
                if needle in " ".join(str(item.get(key) or "") for key in ("label", "path", "windows_path", "description", "source")).casefold()
            ]
        data["candidates"] = candidates
        data["ok"] = True
        return data

    def import_waypoint(self, mtp_path: str, *, purpose: str = "working") -> dict[str, Any]:
        if not looks_like_windows_mtp_path(mtp_path):
            raise MtpBridgeError("Path is not a Windows Android MTP waypoint path.")
        shell = _powershell_exe()
        if not shell:
            raise MtpBridgeError("Windows PowerShell is not available from this WSL process.")
        slug = _safe_slug(mtp_path)
        ps = _import_script()
        completed = _run_powershell(
            shell,
            ps,
            {
                "MtpPath": mtp_path,
                "Slug": slug,
                "Purpose": purpose,
            },
            timeout=180,
        )
        if completed.returncode != 0:
            raise MtpBridgeError((completed.stderr or completed.stdout or "MTP import failed.").strip())
        data = _last_json(completed.stdout)
        if not data.get("ok"):
            raise MtpBridgeError(str(data.get("error") or "MTP import failed."))
        mirror_wsl = windows_path_to_wsl_path(str(data["mirror_windows_path"]))
        if not mirror_wsl:
            raise MtpBridgeError(f"Could not convert Windows staging path to WSL: {data['mirror_windows_path']}")
        data["mirror_wsl_path"] = mirror_wsl
        return data

    def export_changed_files(self, mtp_path: str, mirror_wsl_path: str | Path, report: dict[str, Any]) -> dict[str, Any]:
        shell = _powershell_exe()
        if not shell:
            raise MtpBridgeError("Windows PowerShell is not available from this WSL process.")
        mirror_windows = _wsl_path_to_windows(Path(mirror_wsl_path))
        payload = json.dumps(report, separators=(",", ":"))
        added_missions = report.get("added_missions")
        segment_count = len(added_missions) if isinstance(added_missions, list) else 1
        # Windows Shell/MTP serializes many operations. Allow the bounded timeout
        # to scale with a segmented mission set, while the PowerShell script uses
        # presence checks and the subsequent phone re-import performs the
        # authoritative byte/hash verification.
        timeout = max(240, min(1800, 120 + 150 * max(1, segment_count)))
        completed = _run_powershell(
            shell,
            _export_script(),
            {
                "MtpPath": mtp_path,
                "MirrorWindowsPath": mirror_windows,
                "ReportJson": payload,
            },
            timeout=timeout,
        )
        if completed.returncode != 0:
            raise MtpBridgeError((completed.stderr or completed.stdout or "MTP export failed.").strip())
        data = _last_json(completed.stdout)
        if not data.get("ok"):
            raise MtpBridgeError(str(data.get("error") or "MTP export failed."))
        return data

    def verify_phone_copy(self, mtp_path: str, report: dict[str, Any], export_report: dict[str, Any] | None = None) -> dict[str, Any]:
        imported = self.import_waypoint(mtp_path, purpose=f"verify_{int(time.time())}")
        root = Path(str(imported["mirror_wsl_path"]))
        added_missions = report.get("added_missions")
        if isinstance(added_missions, list) and added_missions:
            checks: dict[str, bool] = {}
            details: list[dict[str, Any]] = []
            for item in added_missions:
                mission_id = str(item.get("mission_id") or "")
                kmz_name = str(item.get("kmz_name") or "")
                expected_hash = str((item.get("generated") or {}).get("sha256") or "")
                folder_kmz = root / mission_id / kmz_name
                root_kmz = root / kmz_name
                shot_snap = root / mission_id / "image" / "ShotSnap.json"
                expected_photos = int((item.get("generated") or {}).get("take_photo_count") or 0)
                folder_hash = sha256_file(folder_kmz) if folder_kmz.is_file() else None
                root_hash = sha256_file(root_kmz) if root_kmz.is_file() else None
                shot_snap_count: int | None = None
                if shot_snap.is_file():
                    try:
                        shot_snap_data = json.loads(shot_snap.read_text(encoding="utf-8"))
                        waypoint_records = shot_snap_data.get("WAY_POINT") if isinstance(shot_snap_data, dict) else None
                        if isinstance(waypoint_records, dict):
                            shot_snap_count = len(waypoint_records)
                    except (OSError, UnicodeError, json.JSONDecodeError):
                        shot_snap_count = None
                segment_checks = {
                    "folder_kmz_hash_match": bool(expected_hash and folder_hash == expected_hash),
                    "root_kmz_hash_match": bool(expected_hash and root_hash == expected_hash),
                    "shot_snap_present": expected_photos <= 0 or shot_snap.is_file(),
                    "shot_snap_photo_count_match": expected_photos <= 0 or shot_snap_count == expected_photos,
                }
                key = f"segment_{int(item.get('segment') or len(details) + 1):03d}"
                checks[key] = all(segment_checks.values())
                details.append(
                    {
                        "segment": int(item.get("segment") or len(details) + 1),
                        "mission_id": mission_id,
                        "kmz_name": kmz_name,
                        "expected_sha256": expected_hash,
                        "folder_kmz_sha256": folder_hash,
                        "root_kmz_sha256": root_hash,
                        "shot_snap_path": str(shot_snap),
                        "shot_snap_photo_count": shot_snap_count,
                        "expected_photo_count": expected_photos,
                        "checks": segment_checks,
                    }
                )
            return {
                "ok": bool(checks) and all(checks.values()),
                "checks": checks,
                "details": {
                    "mode": "mission_set_add",
                    "segment_count": len(details),
                    "segments": details,
                },
                "verification_mirror_wsl_path": imported["mirror_wsl_path"],
            }
        placeholder = dict(report.get("placeholder") or {})
        generated = dict(report.get("generated") or {})
        expected_hash = str(generated.get("sha256") or "")
        fallback = dict((export_report or {}).get("fallback_insert") or {})
        folder_name = str(fallback.get("folder_name") or placeholder.get("folder_name") or "")
        kmz_name = str(fallback.get("kmz_name") or placeholder.get("kmz_name") or "")
        checks: dict[str, bool] = {}
        details: dict[str, Any] = {
            "folder_name": folder_name,
            "kmz_name": kmz_name,
            "expected_sha256": expected_hash,
            "mode": "fallback_insert" if fallback else "placeholder_replace",
        }
        if folder_name and kmz_name and expected_hash:
            folder_kmz = root / folder_name / kmz_name
            details["folder_kmz_path"] = str(folder_kmz)
            details["folder_kmz_exists"] = folder_kmz.exists()
            details["folder_kmz_sha256"] = sha256_file(folder_kmz) if folder_kmz.exists() else None
            checks["folder_kmz_hash_match"] = details["folder_kmz_sha256"] == expected_hash
        root_kmz_names = [str(fallback.get("root_kmz_name"))] if fallback.get("root_kmz_name") else [Path(str(path)).name for path in placeholder.get("root_kmz_paths", [])]
        if root_kmz_names and expected_hash:
            root_hashes = {
                name: sha256_file(root / name) if (root / name).exists() else None
                for name in root_kmz_names
            }
            details["root_kmz_hashes"] = root_hashes
            checks["root_kmz_hashes_match"] = all(value == expected_hash for value in root_hashes.values())
        if int(generated.get("take_photo_count") or 0) > 0 and folder_name:
            shot_snap = root / folder_name / "image" / "ShotSnap.json"
            details["shot_snap_path"] = str(shot_snap)
            details["shot_snap_exists"] = shot_snap.exists()
            checks["shot_snap_present"] = shot_snap.exists()
        return {
            "ok": bool(checks) and all(checks.values()),
            "checks": checks,
            "details": details,
            "verification_mirror_wsl_path": imported["mirror_wsl_path"],
        }


def _wsl_path_to_windows(path: Path) -> str:
    text = str(path)
    match = re.match(r"^/mnt/([a-zA-Z])/(.*)$", text)
    if match:
        return f"{match.group(1).upper()}:\\{match.group(2).replace('/', '\\')}"
    completed = subprocess.run(["wslpath", "-w", text], check=False, capture_output=True, text=True, timeout=10)
    if completed.returncode != 0:
        raise MtpBridgeError(f"Could not convert WSL path to Windows path: {text}")
    return completed.stdout.strip()


def _last_json(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise MtpBridgeError(stdout.strip() or "PowerShell command did not return JSON.")


def _run_powershell(shell: str, script: str, variables: dict[str, str], *, timeout: int) -> subprocess.CompletedProcess[str]:
    bridge_dir = _powershell_bridge_dir()
    token = uuid.uuid4().hex
    script_path = bridge_dir / f"{token}.ps1"
    variables_path = bridge_dir / f"{token}.json"
    bootstrap = r'''
param([string]$VariablesJson)
$__DroneStrataVars = Get-Content -LiteralPath $VariablesJson -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($__DroneStrataProp in $__DroneStrataVars.PSObject.Properties) {
  Set-Variable -Name $__DroneStrataProp.Name -Value ([string]$__DroneStrataProp.Value) -Scope Local
}
'''
    try:
        bridge_dir.mkdir(parents=True, exist_ok=True)
        script_path.write_text(f"{bootstrap}\n{script}", encoding="utf-8-sig")
        variables_path.write_text(json.dumps(variables, ensure_ascii=False), encoding="utf-8")
        return subprocess.run(
            [
                shell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                _wsl_path_to_windows(script_path),
                "-VariablesJson",
                _wsl_path_to_windows(variables_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    finally:
        for path in (script_path, variables_path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass


def _powershell_bridge_dir() -> Path:
    user = Path.home().name
    candidates = [
        Path("/mnt/c/Users") / user / "AppData/Local/DroneStrata/mtp_waypoint_bridge/powershell",
        Path("/mnt/c/Windows/Temp/DroneStrata/mtp_waypoint_bridge/powershell"),
        Path("/tmp/dronestrata_mtp_powershell"),
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            continue
    raise MtpBridgeError("Could not create a temporary PowerShell bridge directory.")


def _postprocess_discovery_candidates(candidates: list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(candidates, dict):
        # PowerShell's ConvertTo-Json collapses a single-element array into one
        # object; treat that object as the sole candidate.
        candidates = [candidates]
    processed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in candidates:
        item = dict(raw)
        windows_path = str(item.get("windows_path") or "")
        if windows_path:
            wsl = windows_path_to_wsl_path(windows_path)
            if wsl:
                item["wsl_path"] = wsl
                if item.get("source") != "windows_mtp":
                    item["path"] = wsl
        key = str(item.get("path") or item.get("windows_path") or item.get("label") or "")
        if not key or key in seen:
            continue
        seen.add(key)
        item.setdefault("selectable", True)
        processed.append(item)
    return sorted(
        processed,
        key=lambda item: (
            0 if item.get("kind") == "dji_waypoint_folder" else 1,
            0 if item.get("source") == "windows_mtp" else 1,
            str(item.get("label") or ""),
        ),
    )


def _discover_script() -> str:
    return r'''
$ErrorActionPreference = "Stop"
$OutputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new()
function OutJson($obj) { $obj | ConvertTo-Json -Depth 12 -Compress }
function ChildByName($folder, [string]$name) {
  if ($null -eq $folder) { return $null }
  $items = @($folder.Items())
  $match = $items | Where-Object { $_.Name -eq $name } | Select-Object -First 1
  if ($null -eq $match) { $match = $items | Where-Object { $_.Name.ToLowerInvariant() -eq $name.ToLowerInvariant() } | Select-Object -First 1 }
  return $match
}
function FindChildPath($startItem, [string[]]$segments) {
  $item = $startItem
  foreach ($segment in $segments) {
    if ($null -eq $item) { return $null }
    $item = ChildByName $item.GetFolder $segment
  }
  return $item
}
$shell = New-Object -ComObject Shell.Application
$pc = $shell.Namespace(17)
$rootLabel = [string]$pc.Self.Name
if (-not $rootLabel) { $rootLabel = "This PC" }
$candidates = @()
foreach ($item in @($pc.Items())) {
  $name = [string]$item.Name
  $type = [string]$item.Type
  $path = [string]$item.Path
  if ($path -match '^[A-Za-z]:\\$') {
    $candidates += @{
      label = "Windows drive $name"
      path = $path
      windows_path = $path
      source = "windows_drive"
      kind = "drive"
      description = "Windows drive visible from the host operating system."
      selectable = $true
    }
  }
  $isPhone = $type -match 'Telefone|Phone|Portable|Cellular|Celular' -or $path -match 'usb#.*mtp|6ac27878-a6fa-4155-ba85-f98f491d4f33'
  if ($isPhone) {
    $candidates += @{
      label = "Android phone: $name"
      path = "$rootLabel\$name"
      source = "windows_mtp"
      kind = "phone"
      description = "Connected Android phone visible in Windows This PC."
      selectable = $false
    }
    foreach ($storage in @($item.GetFolder.Items())) {
      $storageName = [string]$storage.Name
      $mtpStoragePath = "$rootLabel\$name\$storageName"
      $target = FindChildPath $storage @("Android", "data", "dji.go.v5", "files", "waypoint")
      if ($null -ne $target) {
        $candidates += @{
          label = "$name DJI Fly waypoint folder"
          path = "$mtpStoragePath\Android\data\dji.go.v5\files\waypoint"
          source = "windows_mtp"
          kind = "dji_waypoint_folder"
          description = "DJI Fly waypoint folder found on $storageName. DroneStrata can stage and copy back through Windows MTP."
          selectable = $true
          recommended = $true
        }
      } else {
        $candidates += @{
          label = "$name $storageName"
          path = $mtpStoragePath
          source = "windows_mtp"
          kind = "phone_storage"
          description = "Phone storage is visible, but the DJI Fly waypoint folder was not found under Android\data\dji.go.v5\files."
          selectable = $false
        }
      }
    }
  }
}
$stage = Join-Path $env:LOCALAPPDATA "DroneStrata\mtp_waypoint_bridge"
if (Test-Path -LiteralPath $stage) {
  $candidates += @{
    label = "DroneStrata MTP staging"
    path = $stage
    windows_path = $stage
    source = "windows_staging"
    kind = "folder"
    description = "Previous staged Android waypoint copies."
    selectable = $true
  }
  Get-ChildItem -LiteralPath $stage -Directory -Recurse -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -eq "waypoint" } |
    Select-Object -First 20 |
    ForEach-Object {
      $candidates += @{
        label = "Staged waypoint copy"
        path = $_.FullName
        windows_path = $_.FullName
        source = "windows_staging"
        kind = "dji_waypoint_folder"
        description = "Copied waypoint folder in Windows LocalAppData."
        selectable = $true
      }
    }
}
$doc = Join-Path $env:USERPROFILE "Documents\DroneStrata"
if (Test-Path -LiteralPath $doc) {
  $candidates += @{
    label = "Documents DroneStrata"
    path = $doc
    windows_path = $doc
    source = "windows_documents"
    kind = "folder"
    description = "Common folder for copied waypoint data."
    selectable = $true
  }
}
OutJson @{ ok=$true; windows_available=$true; candidates=$candidates }
'''


def _import_script() -> str:
    return r'''
$ErrorActionPreference = "Stop"
$OutputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new()
function OutJson($obj) { $obj | ConvertTo-Json -Depth 12 -Compress }
function ChildByName($folder, [string]$name) {
  $items = @($folder.Items())
  $match = $items | Where-Object { $_.Name -eq $name } | Select-Object -First 1
  if ($null -eq $match) { $match = $items | Where-Object { $_.Name.ToLowerInvariant() -eq $name.ToLowerInvariant() } | Select-Object -First 1 }
  return $match
}
function ResolveMtpPath([string]$path) {
  $parts = @($path -replace '/', '\' -split '\\+' | Where-Object { $_ -and $_.Trim() })
  if ($parts.Count -gt 0 -and $parts[0] -match '^(Este Computador|This PC|Meu computador|Computador|My Computer)$') { $parts = $parts[1..($parts.Count - 1)] }
  if ($parts.Count -lt 2) { throw "MTP path must include phone name and storage name." }
  $shell = New-Object -ComObject Shell.Application
  $pc = $shell.Namespace(17)
  $item = ChildByName $pc $parts[0]
  if ($null -eq $item) { $item = @($pc.Items()) | Where-Object { $_.Name -like '*A55*' -or $_.Type -match 'Telefone|Phone|Portable' } | Select-Object -First 1 }
  if ($null -eq $item) { throw "Android phone is not visible in Windows This PC." }
  for ($i = 1; $i -lt $parts.Count; $i++) {
    $folder = $item.GetFolder
    if ($null -eq $folder) { throw "Cannot open MTP segment '$($parts[$i - 1])'." }
    $next = ChildByName $folder $parts[$i]
    if ($null -eq $next) { throw "MTP segment '$($parts[$i])' was not found." }
    $item = $next
  }
  return $item
}
$item = ResolveMtpPath $MtpPath
$base = Join-Path $env:LOCALAPPDATA "DroneStrata\mtp_waypoint_bridge"
$parent = Join-Path $base ($Slug + "_" + $Purpose)
$target = Join-Path $parent "waypoint"
if (Test-Path -LiteralPath $parent) { Remove-Item -LiteralPath $parent -Recurse -Force }
New-Item -ItemType Directory -Force -Path $parent | Out-Null
$shell = New-Object -ComObject Shell.Application
$dest = $shell.Namespace($parent)
$dest.CopyHere($item, 20)
$lastCount = -1
$stable = 0
for ($i = 0; $i -lt 240; $i++) {
  if (Test-Path -LiteralPath $target) {
    $count = (Get-ChildItem -LiteralPath $target -Force -Recurse -ErrorAction SilentlyContinue | Measure-Object).Count
    if ($count -gt 0 -and $count -eq $lastCount) { $stable += 1 } else { $stable = 0 }
    $lastCount = $count
    if ($stable -ge 4) { break }
  }
  Start-Sleep -Milliseconds 500
}
if (!(Test-Path -LiteralPath $target)) { throw "Timed out copying MTP waypoint folder into staging." }
OutJson @{ ok=$true; mtp_path=$MtpPath; mirror_windows_path=$target; item_count=$lastCount; mode="windows_mtp_bridge" }
'''


def _export_script() -> str:
    return r'''
$ErrorActionPreference = "Stop"
$OutputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new()
function OutJson($obj) { $obj | ConvertTo-Json -Depth 12 -Compress }
function ChildByName($folder, [string]$name) {
  $items = @($folder.Items())
  $match = $items | Where-Object { $_.Name -eq $name } | Select-Object -First 1
  if ($null -eq $match) { $match = $items | Where-Object { $_.Name.ToLowerInvariant() -eq $name.ToLowerInvariant() } | Select-Object -First 1 }
  return $match
}
function ResolveMtpPath([string]$path) {
  $parts = @($path -replace '/', '\' -split '\\+' | Where-Object { $_ -and $_.Trim() })
  if ($parts.Count -gt 0 -and $parts[0] -match '^(Este Computador|This PC|Meu computador|Computador|My Computer)$') { $parts = $parts[1..($parts.Count - 1)] }
  $shell = New-Object -ComObject Shell.Application
  $item = ChildByName $shell.Namespace(17) $parts[0]
  if ($null -eq $item) { $item = @($shell.Namespace(17).Items()) | Where-Object { $_.Name -like '*A55*' -or $_.Type -match 'Telefone|Phone|Portable' } | Select-Object -First 1 }
  if ($null -eq $item) { throw "Android phone is not visible in Windows This PC." }
  for ($i = 1; $i -lt $parts.Count; $i++) {
    $folder = $item.GetFolder
    $item = ChildByName $folder $parts[$i]
    if ($null -eq $item) { throw "MTP segment '$($parts[$i])' was not found." }
  }
  return $item
}
function WaitForMtpChild($targetFolderItem, [string]$name, [int]$timeoutMs) {
  $started = Get-Date
  while (((Get-Date) - $started).TotalMilliseconds -lt $timeoutMs) {
    $folder = $targetFolderItem.GetFolder
    if ($null -ne $folder) {
      $child = ChildByName $folder $name
      if ($null -ne $child) { return $child }
    }
    Start-Sleep -Milliseconds 500
  }
  return $null
}
function WaitForMtpChildSize($targetFolderItem, [string]$name, [long]$expectedSize, [int]$timeoutMs) {
  $started = Get-Date
  $actualSize = $null
  $exists = $false
  while (((Get-Date) - $started).TotalMilliseconds -lt $timeoutMs) {
    $folder = $targetFolderItem.GetFolder
    if ($null -ne $folder) {
      $child = ChildByName $folder $name
      if ($null -ne $child) {
        $exists = $true
        try { $actualSize = [long]$child.Size } catch { $actualSize = $null }
        if ($expectedSize -le 0 -or ($null -ne $actualSize -and $actualSize -eq $expectedSize)) {
          return @{ ok=$true; exists=$true; name=$name; expected_size=$expectedSize; actual_size=$actualSize }
        }
      }
    }
    Start-Sleep -Milliseconds 500
  }
  return @{ ok=$false; exists=$exists; name=$name; expected_size=$expectedSize; actual_size=$actualSize; timeout_ms=$timeoutMs }
}
function WaitForMtpMissionStructure($missionItem, [string]$kmzName, [int]$expectedPhotos, [int]$timeoutMs) {
  $started = Get-Date
  $kmzPresent = $false
  $shotSnapPresent = $expectedPhotos -le 0
  while (((Get-Date) - $started).TotalMilliseconds -lt $timeoutMs) {
    $missionFolder = $missionItem.GetFolder
    if ($null -ne $missionFolder) {
      $kmzPresent = $null -ne (ChildByName $missionFolder $kmzName)
      if ($expectedPhotos -gt 0) {
        $imageItem = ChildByName $missionFolder "image"
        $shotSnapPresent = $null -ne $imageItem -and $null -ne (ChildByName $imageItem.GetFolder "ShotSnap.json")
      }
      if ($kmzPresent -and $shotSnapPresent) {
        return @{ ok=$true; folder_kmz_present=$true; shot_snap_present=$true }
      }
    }
    Start-Sleep -Milliseconds 500
  }
  return @{ ok=$false; folder_kmz_present=[bool]$kmzPresent; shot_snap_present=[bool]$shotSnapPresent; timeout_ms=$timeoutMs }
}
function CopyLocalFileToMtpFolder([string]$localFile, $targetFolderItem, [string]$label) {
  if (!(Test-Path -LiteralPath $localFile)) { return @{ label=$label; ok=$false; skipped=$true; reason="local file missing"; file=$localFile } }
  $localItem = Get-Item -LiteralPath $localFile
  $folder = $targetFolderItem.GetFolder
  if ($null -eq $folder) { throw "Cannot open MTP target folder for $label." }
  $folder.CopyHere($localFile, 20)
  $wait = WaitForMtpChildSize $targetFolderItem $localItem.Name ([long]$localItem.Length) 60000
  return @{
    label=$label
    ok=[bool]$wait.ok
    file=$localFile
    target_name=$localItem.Name
    expected_size=[long]$localItem.Length
    actual_size=$wait.actual_size
    exists=$wait.exists
    wait=$wait
  }
}
function NewFallbackMissionInsert($waypointItem, [string]$mirrorWindowsPath, [string]$oldFolderName, [string]$oldKmzName) {
  $insertId = ([Guid]::NewGuid().ToString()).ToUpperInvariant()
  $sourceFolder = Join-Path $mirrorWindowsPath $oldFolderName
  $sourceKmz = Join-Path $sourceFolder $oldKmzName
  if (!(Test-Path -LiteralPath $sourceFolder)) {
    return @{ ok=$false; folder_name=$insertId; reason="staged mission folder missing"; source_folder=$sourceFolder }
  }
  if (!(Test-Path -LiteralPath $sourceKmz)) {
    return @{ ok=$false; folder_name=$insertId; reason="staged mission KMZ missing"; source_kmz=$sourceKmz }
  }
  $base = Join-Path $env:LOCALAPPDATA "DroneStrata\mtp_waypoint_bridge\insert_build"
  $buildRoot = Join-Path $base $insertId
  if (Test-Path -LiteralPath $buildRoot) { Remove-Item -LiteralPath $buildRoot -Recurse -Force }
  New-Item -ItemType Directory -Force -Path $buildRoot | Out-Null
  $insertFolder = Join-Path $buildRoot $insertId
  New-Item -ItemType Directory -Force -Path $insertFolder | Out-Null
  Get-ChildItem -LiteralPath $sourceFolder -Force | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination $insertFolder -Recurse -Force
  }
  Get-ChildItem -LiteralPath $insertFolder -Filter "*.kmz" -File -ErrorAction SilentlyContinue | Remove-Item -Force
  $insertKmzName = "$insertId.kmz"
  $insertKmz = Join-Path $insertFolder $insertKmzName
  Copy-Item -LiteralPath $sourceKmz -Destination $insertKmz -Force
  $kmzSize = [long](Get-Item -LiteralPath $insertKmz).Length

  $waypointItem.GetFolder.CopyHere($insertFolder, 20)
  $insertItem = WaitForMtpChild $waypointItem $insertId 90000
  if ($null -eq $insertItem) {
    $folderWait = @{ ok=$false; exists=$false; name=$insertKmzName; expected_size=$kmzSize; actual_size=$null; reason="insert folder not visible on phone"; timeout_ms=90000 }
  } else {
    $folderWait = WaitForMtpChildSize $insertItem $insertKmzName $kmzSize 90000
  }

  $waypointItem.GetFolder.CopyHere($insertKmz, 20)
  $rootWait = WaitForMtpChildSize $waypointItem $insertKmzName $kmzSize 60000
  return @{
    ok=[bool]($folderWait.ok -and $rootWait.ok)
    folder_name=$insertId
    kmz_name=$insertKmzName
    root_kmz_name=$insertKmzName
    local_folder=$insertFolder
    local_kmz=$insertKmz
    expected_size=$kmzSize
    folder_wait=$folderWait
    root_wait=$rootWait
    reason="Created a fresh mission id because Windows MTP did not replace every existing placeholder file."
  }
}
function CopyNewMissionSetEntry($waypointItem, [string]$mirrorWindowsPath, $entry) {
  $folderName = [string]$entry.folder_name
  $kmzName = [string]$entry.kmz_name
  $localFolder = Join-Path $mirrorWindowsPath $folderName
  $localKmz = Join-Path $localFolder $kmzName
  $localRootKmz = Join-Path $mirrorWindowsPath $kmzName
  $expectedPhotos = 0
  try { $expectedPhotos = [int]$entry.generated.take_photo_count } catch { $expectedPhotos = 0 }
  if ([string]::IsNullOrWhiteSpace($folderName) -or [string]::IsNullOrWhiteSpace($kmzName)) {
    return @{ ok=$false; segment=$entry.segment; reason="mission-set entry has no folder or KMZ identity" }
  }
  if (!(Test-Path -LiteralPath $localFolder) -or !(Test-Path -LiteralPath $localKmz) -or !(Test-Path -LiteralPath $localRootKmz)) {
    return @{ ok=$false; segment=$entry.segment; folder_name=$folderName; reason="staged mission-set files are incomplete" }
  }
  $targetFolder = $waypointItem.GetFolder
  $missionItem = ChildByName $targetFolder $folderName
  $folderAlreadyPresent = $null -ne $missionItem
  if ($null -eq $missionItem) {
    $targetFolder.CopyHere($localFolder, 20)
    $missionItem = WaitForMtpChild $waypointItem $folderName 90000
  }
  if ($null -eq $missionItem) {
    return @{ ok=$false; segment=$entry.segment; folder_name=$folderName; reason="new mission folder was not visible on phone after copy" }
  }

  # Shell.Application frequently reports Size=0 for a complete MTP file. Wait
  # for the expected structure here; Python re-imports the phone and verifies
  # exact SHA-256 hashes before the transaction can succeed.
  $structure = WaitForMtpMissionStructure $missionItem $kmzName $expectedPhotos 90000

  $rootItem = ChildByName $targetFolder $kmzName
  $rootAlreadyPresent = $null -ne $rootItem
  if ($null -eq $rootItem) {
    $targetFolder.CopyHere($localRootKmz, 20)
    $rootItem = WaitForMtpChild $waypointItem $kmzName 60000
  }
  $structureOk = [bool]$structure.ok -and $null -ne $rootItem
  return @{
    ok=[bool]$structureOk
    segment=$entry.segment
    folder_name=$folderName
    kmz_name=$kmzName
    resumed_existing_folder=[bool]$folderAlreadyPresent
    root_already_present=[bool]$rootAlreadyPresent
    folder_kmz_present=[bool]$structure.folder_kmz_present
    shot_snap_present=[bool]$structure.shot_snap_present
    root_kmz_present=[bool]($null -ne $rootItem)
    verification="Exact sizes and SHA-256 hashes are checked after a fresh phone re-import."
  }
}
$report = $ReportJson | ConvertFrom-Json
$waypoint = ResolveMtpPath $MtpPath
$waypointFolder = $waypoint.GetFolder
if ([string]$report.install_mode -eq "add_mission_set") {
  $added = @()
  foreach ($entry in @($report.added_missions)) {
    $added += CopyNewMissionSetEntry $waypoint $MirrorWindowsPath $entry
  }
  $addedOk = $added.Count -gt 0 -and (@($added) | Where-Object { -not $_.ok }).Count -eq 0
  OutJson @{ ok=[bool]$addedOk; added_missions=$added; fallback_insert=$null; mode="windows_mtp_bridge"; install_mode="add_mission_set" }
  exit 0
}
$placeholder = $report.placeholder
if ($null -eq $placeholder) { throw "Install report does not include placeholder metadata." }
$folderName = [string]$placeholder.folder_name
$kmzName = [string]$placeholder.kmz_name
$missionItem = ChildByName $waypointFolder $folderName
if ($null -eq $missionItem) { throw "MTP mission folder '$folderName' was not found on the phone." }
$results = @()
$fallback = $null
$results += CopyLocalFileToMtpFolder (Join-Path (Join-Path $MirrorWindowsPath $folderName) $kmzName) $missionItem "mission KMZ"
if ($results[-1].ok) {
  $imageItem = ChildByName $missionItem.GetFolder "image"
  $localImage = Join-Path (Join-Path $MirrorWindowsPath $folderName) "image"
  $localShotSnap = Join-Path $localImage "ShotSnap.json"
  if ($null -eq $imageItem -and (Test-Path -LiteralPath $localImage)) {
    $missionItem.GetFolder.CopyHere($localImage, 20)
    $imageItem = WaitForMtpChild $missionItem "image" 30000
  }
  if ($null -ne $imageItem -and (Test-Path -LiteralPath $localShotSnap)) {
    $results += CopyLocalFileToMtpFolder $localShotSnap $imageItem "ShotSnap.json"
  } elseif (Test-Path -LiteralPath $localShotSnap) {
    $results += @{ label="ShotSnap.json"; ok=$false; file=$localShotSnap; reason="image folder was not visible on the phone after copy" }
  }
  foreach ($rootK in @($placeholder.root_kmz_paths)) {
    if ([string]::IsNullOrWhiteSpace([string]$rootK)) { continue }
    $name = [IO.Path]::GetFileName([string]$rootK)
    $localFile = Join-Path $MirrorWindowsPath $name
    $results += CopyLocalFileToMtpFolder $localFile $waypoint "root KMZ $name"
  }
}
$directOk = (@($results) | Where-Object { -not $_.ok }).Count -eq 0
if (-not $directOk) {
  $fallback = NewFallbackMissionInsert $waypoint $MirrorWindowsPath $folderName $kmzName
}
$ok = [bool]($directOk -or ($null -ne $fallback -and $fallback.ok))
OutJson @{ ok=$ok; copied=$results; fallback_insert=$fallback; mode="windows_mtp_bridge" }
'''
