// os.freemem() on macOS counts only pages nothing has touched, so a Mac with a warm file cache
// looks almost full. Activity Monitor's "Memory Used" is app memory + wired + compressed, where
// app memory is anonymous pages minus the purgeable ones. File cache is left out because the
// kernel drops it the moment a program asks for memory.

/** Bytes in use, read from `vm_stat` output. Null if it can't be parsed. */
export function macUsedBytes(vmStat: string, totalBytes: number): number | null {
  const pageSize = Number(vmStat.match(/page size of (\d+) bytes/)?.[1]);
  if (!Number.isFinite(pageSize) || pageSize <= 0) return null;
  const pages = (label: string): number =>
    Number(vmStat.match(new RegExp(`^${label}:\\s+(\\d+)\\.?\\s*$`, "m"))?.[1]);
  const used =
    pages("Anonymous pages") -
    pages("Pages purgeable") +
    pages("Pages wired down") +
    pages("Pages occupied by compressor");
  if (!Number.isFinite(used)) return null;
  return Math.min(Math.max(used * pageSize, 0), totalBytes);
}
