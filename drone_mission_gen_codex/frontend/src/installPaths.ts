export function normalizeInstallRootInput(rawPath: string): string {
  const trimmed = rawPath.trim();
  if (!trimmed || looksLikeWindowsMtpPath(trimmed)) return trimmed;
  return windowsDrivePathToWslPath(trimmed) ?? trimmed;
}

export function windowsDrivePathToWslPath(rawPath: string): string | null {
  const match = rawPath.trim().match(/^([a-zA-Z]):[\\/](.*)$/);
  if (!match) return null;
  const drive = match[1].toLowerCase();
  const rest = match[2].replace(/\\/g, "/");
  return `/mnt/${drive}/${rest}`;
}

export function looksLikeWindowsMtpPath(rawPath: string): boolean {
  const trimmed = rawPath.trim();
  if (!trimmed) return false;
  const normalized = trimmed.replace(/\\/g, "/").replace(/^\/+/, "");
  const lower = normalized.toLowerCase();
  const hasShellRoot = /^(este computador|this pc|meu computador|computador|my computer)\//.test(lower);
  const hasPhoneStorage = /(internal storage|armazenamento interno|phone storage)\/android\/data\/dji\.go\.v5\/files\/waypoint/.test(lower);
  const realFilesystemPath = trimmed.startsWith("/") || /^[a-zA-Z]:[\\/]/.test(trimmed);
  return hasShellRoot || (hasPhoneStorage && !realFilesystemPath);
}
