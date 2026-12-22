export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function assignUniqueExportNames<T extends { file: File }>(
  items: T[],
): Array<{ item: T; exportName: string }> {
  const used = new Map<string, number>()

  return items.map((item) => {
    const rawName = item.file.name || 'image.jpg'
    const lower = rawName.toLowerCase()
    const count = used.get(lower) ?? 0
    used.set(lower, count + 1)

    if (count === 0) {
      return { item, exportName: rawName }
    }

    const dotIdx = rawName.lastIndexOf('.')
    const stem = dotIdx > 0 ? rawName.slice(0, dotIdx) : rawName
    const ext = dotIdx > 0 ? rawName.slice(dotIdx) : ''
    let suffix = count + 1
    let candidate = `${stem}_${suffix}${ext}`
    while (used.has(candidate.toLowerCase())) {
      suffix += 1
      candidate = `${stem}_${suffix}${ext}`
    }
    used.set(candidate.toLowerCase(), 1)
    return { item, exportName: candidate }
  })
}

export async function parseApiError(response: Response, fallback: string): Promise<string> {
  try {
    const data = await response.json()
    if (data && typeof data.detail === 'string') {
      return data.detail
    }
  } catch {
    // ignore JSON parse errors
  }
  return `${fallback}: ${response.statusText || response.status}`
}
