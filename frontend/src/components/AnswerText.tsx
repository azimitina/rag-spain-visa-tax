import Markdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Source } from '../api'
import { CITE_PREFIX, citationIndex, isTrustedLink, linkCitations, sourceId } from '../citations'

interface Props {
  text: string
  sources: Source[]
  turnId: string
  lang: 'en' | 'es'
}

export function AnswerText({ text, sources, turnId, lang }: Props) {
  const index = citationIndex(sources)
  const sourceWord = lang === 'es' ? 'Fuente' : 'Source'

  const components: Components = {
    a({ href, children }) {
      if (href?.startsWith(CITE_PREFIX)) {
        const n = Number(href.slice(CITE_PREFIX.length))
        const i = index.get(n)
        if (i === undefined) return <span className="cite cite--missing">[{n}]</span>
        const source = sources[i]
        return (
          <a className="cite" href={`#${sourceId(turnId, i)}`} title={source.title} aria-label={`${sourceWord} ${n}: ${source.title}`}>
            {n}
          </a>
        )
      }
      // A link to a site the sources don't come from stays plain text (see isTrustedLink).
      if (!href || !isTrustedLink(href, sources)) return <span>{children}</span>
      return (
        <a href={href} target="_blank" rel="noopener noreferrer">
          {children}
        </a>
      )
    },
    // Wide comparison tables scroll sideways instead of breaking the layout.
    table({ children }) {
      return (
        <div className="table-scroll" tabIndex={0} role="region" aria-label={lang === 'es' ? 'Tabla' : 'Table'}>
          <table>{children}</table>
        </div>
      )
    },
  }

  return (
    <div className="prose">
      <Markdown remarkPlugins={[remarkGfm]} components={components}>
        {linkCitations(text)}
      </Markdown>
    </div>
  )
}
