import type { Source } from './api'

export const CITE_PREFIX = '#cite-'

// "[1]", "[1, 2]", "[1-3]" (or "[1–3]" with an en dash), and mixes like "[1, 3-4]".
// Not "[text](url)": a markdown link stays a link.
const CITATION = /\[(\d+(?:\s*[-–,]\s*\d+)*)\](?!\()/g

// Real citation numbers are small. "[2023-2025]" is a period of years, not citations 2023 to 2025.
const MAX_CITATION = 99

/** "1, 3-4" -> [1, 3, 4]. Null if it doesn't look like citations, so the text is left alone. */
export function parseCitationList(list: string): number[] | null {
  const numbers: number[] = []
  for (const part of list.split(',')) {
    const ends = part.split(/[-–]/).map((n) => Number(n.trim()))
    if (ends.length > 2) return null // "1-2-3" isn't a range
    const [from, to = from] = ends
    if (from < 1 || to < from || to > MAX_CITATION) return null
    for (let n = from; n <= to; n++) numbers.push(n)
  }
  return numbers
}

/** Every citation number used in a text. */
export function citedIn(text: string): Set<number> {
  const numbers = new Set<number>()
  for (const match of text.matchAll(CITATION)) parseCitationList(match[1])?.forEach((n) => numbers.add(n))
  return numbers
}

/** Turn "[1]", "[2][3]", "[1, 2]" and "[1-3]" into markdown links the renderer can recognise. */
export function linkCitations(text: string): string {
  return text.replace(CITATION, (whole, list: string) => {
    const numbers = parseCitationList(list)
    if (!numbers) return whole
    return numbers.map((n) => `[\\[${n}\\]](${CITE_PREFIX}${n})`).join('')
  })
}

/** Which source page (index in `sources`) each citation number belongs to. */
export function citationIndex(sources: Source[]): Map<number, number> {
  const map = new Map<number, number>()
  sources.forEach((source, i) => source.numbers.forEach((n) => map.set(n, i)))
  return map
}

export function sourceId(turnId: string, index: number) {
  return `${turnId}-src-${index}`
}

export function hostOf(url: string) {
  try {
    return new URL(url).hostname.replace(/^www\./, '')
  } catch {
    return url
  }
}

// Every official site the app's sources come from (data/sources.json and data/manual/).
const OFFICIAL_DOMAINS = ['gob.es', 'boe.es', 'seg-social.es']

/**
 * Should a link in an answer be clickable? Only when it points to a site the answer's sources
 * come from, or one of the official sites above. The answer is written by a model from web
 * pages, so a link elsewhere could come from text planted in a page: it is shown as plain
 * text instead.
 */
export function isTrustedLink(href: string, sources: Source[]): boolean {
  let host: string
  try {
    const url = new URL(href)
    if (url.protocol !== 'https:' && url.protocol !== 'http:') return false
    host = url.hostname.replace(/^www\./, '')
  } catch {
    return false
  }
  const official = OFFICIAL_DOMAINS.some((domain) => host === domain || host.endsWith(`.${domain}`))
  return official || sources.some((source) => hostOf(source.url) === host)
}
