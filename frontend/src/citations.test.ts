import { describe, expect, it } from 'vitest'
import type { Source } from './api'
import { citationIndex, citedIn, isTrustedLink, linkCitations, parseCitationList } from './citations'

const source = (url: string, numbers: number[]): Source => ({ url, numbers, title: 't', similarity: 0.5 })

describe('parseCitationList', () => {
  it('reads single numbers, lists and ranges', () => {
    expect(parseCitationList('2')).toEqual([2])
    expect(parseCitationList('1, 2')).toEqual([1, 2])
    expect(parseCitationList('1-3')).toEqual([1, 2, 3])
    expect(parseCitationList('1–3')).toEqual([1, 2, 3])
    expect(parseCitationList('1, 3-4')).toEqual([1, 3, 4])
  })

  it('leaves years and backwards ranges alone', () => {
    expect(parseCitationList('2023-2025')).toBeNull()
    expect(parseCitationList('2024')).toBeNull()
    expect(parseCitationList('3-1')).toBeNull()
    expect(parseCitationList('1-2-3')).toBeNull()
  })
})

describe('linkCitations', () => {
  it('turns citations into links', () => {
    expect(linkCitations('X [1]')).toBe('X [\\[1\\]](#cite-1)')
    expect(linkCitations('X [1-2]')).toBe('X [\\[1\\]](#cite-1)[\\[2\\]](#cite-2)')
  })

  it('keeps markdown links and years as they are', () => {
    expect(linkCitations('[3](https://a.gob.es)')).toBe('[3](https://a.gob.es)')
    expect(linkCitations('during [2023-2025]')).toBe('during [2023-2025]')
  })
})

describe('citedIn', () => {
  it('collects every number, ranges included', () => {
    expect([...citedIn('A [1] B [2, 4] C [5-6]')].sort()).toEqual([1, 2, 4, 5, 6])
  })
})

describe('citationIndex', () => {
  it('maps each citation number to its page', () => {
    const map = citationIndex([source('https://a.gob.es/x', [1, 3]), source('https://b.es/y', [2])])
    expect([...map]).toEqual([
      [1, 0],
      [3, 0],
      [2, 1],
    ])
  })
})

describe('isTrustedLink', () => {
  const sources = [source('https://www.boe.es/buscar/act.php', [1])]

  it('allows source hosts and the official sites', () => {
    expect(isTrustedLink('https://boe.es/other', sources)).toBe(true)
    expect(isTrustedLink('https://sede.agenciatributaria.gob.es/x', sources)).toBe(true)
    expect(isTrustedLink('https://www.seg-social.es/wps/portal', [])).toBe(true)
    expect(isTrustedLink('https://www.boe.es/buscar/act.php', [])).toBe(true)
  })

  it('refuses other sites and non-web links', () => {
    expect(isTrustedLink('https://evil.example/login', sources)).toBe(false)
    expect(isTrustedLink('https://gob.es.evil.example', sources)).toBe(false)
    expect(isTrustedLink('https://notseg-social.es', sources)).toBe(false)
    expect(isTrustedLink('javascript:alert(1)', sources)).toBe(false)
    expect(isTrustedLink('not a url', sources)).toBe(false)
  })
})
