import type { Source } from './api'

export const CITE_PREFIX = '#cite-'

const CITATION = /\[(\d+(?:\s*,\s*\d+)*)\](?!\()/g

/** Every citation number used in a text. */
export function citedIn(text: string): Set<number> {
  const numbers = new Set<number>()
  for (const match of text.matchAll(CITATION)) match[1].split(',').forEach((n) => numbers.add(Number(n)))
  return numbers
}

/** Turn "[1]", "[2][3]" and "[1, 2]" into markdown links the renderer can recognise. */
export function linkCitations(text: string): string {
  return text.replace(CITATION, (_, list: string) =>
    list
      .split(',')
      .map((n) => `[\\[${n.trim()}\\]](${CITE_PREFIX}${n.trim()})`)
      .join(''),
  )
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
