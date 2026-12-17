import { useEffect, useState } from 'react'
import type { AnswerStatus, AskResponse, Source } from '../api'
import { citedIn, hostOf, sourceId } from '../citations'
import { AnswerText } from './AnswerText'

export type View = 'both' | 'en' | 'es'

export interface Turn {
  id: string
  question: string
  status: 'pending' | 'done' | 'error'
  response?: AskResponse
  error?: string
}

interface Props {
  turn: Turn
  view: View
  onRetry: (turn: Turn) => void
}

export function TurnView({ turn, view, onRetry }: Props) {
  return (
    <article className="turn" aria-labelledby={`${turn.id}-q`}>
      <h2 className="turn__question" id={`${turn.id}-q`}>
        {turn.question}
      </h2>
      {turn.status === 'pending' && <Pending />}
      {turn.status === 'error' && (
        <div className="turn__error" role="alert">
          <p>{turn.error}</p>
          <button type="button" className="button button--quiet" onClick={() => onRetry(turn)}>
            Try again
          </button>
        </div>
      )}
      {turn.status === 'done' && turn.response && <Answer turnId={turn.id} response={turn.response} view={view} />}
    </article>
  )
}

function Pending() {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000)
    return () => clearInterval(timer)
  }, [])
  return (
    <div className="pending" role="status">
      <div className="pending__bar" aria-hidden="true" />
      <p>
        Searching the official pages and writing the answer in both languages. This usually takes 10 to 30 seconds.
        <span className="pending__time" aria-hidden="true">
          {' '}
          {seconds}s
        </span>
      </p>
    </div>
  )
}

function normalise(text: string) {
  return text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim()
}

function Answer({ turnId, response, view }: { turnId: string; response: AskResponse; view: View }) {
  const { answer_en, answer_es, sources, standalone_question, question, status, confidence } = response
  const answered = status === 'answered' || status === undefined // undefined: an older backend
  const showEn = view !== 'es' || !answer_es
  const showEs = view !== 'en' && Boolean(answer_es)
  const rewritten = normalise(standalone_question) !== normalise(question)

  // Pages the answer actually cites come first; the rest were only searched.
  const citedNumbers = citedIn(`${answer_en}\n${answer_es}`)
  const indexed = sources.map((source, index) => ({ source, index }))
  const cited = indexed.filter(({ source }) => source.numbers.some((n) => citedNumbers.has(n)))
  const uncited = indexed.filter(({ source }) => !source.numbers.some((n) => citedNumbers.has(n)))

  return (
    <>
      {rewritten && (
        <p className="turn__rewritten">
          Read as: <q>{standalone_question}</q>
        </p>
      )}
      {!answered && <NotCovered status={status} confidence={confidence} />}
      {view === 'es' && !answer_es && (
        <p className="turn__rewritten" lang="es">
          Esta respuesta no tiene versión en español, así que se muestra en inglés.
        </p>
      )}
      <div className={`sheet ${showEn && showEs ? 'sheet--both' : ''}`}>
        {showEn && (
          <section className="sheet__col" lang="en" aria-label="Answer in English">
            <h3 className="sheet__lang">English</h3>
            <AnswerText text={answer_en} sources={sources} turnId={turnId} lang="en" />
          </section>
        )}
        {showEs && (
          <section className="sheet__col sheet__col--es" lang="es" aria-label="Respuesta en español">
            <h3 className="sheet__lang">Español</h3>
            <AnswerText text={answer_es} sources={sources} turnId={turnId} lang="es" />
          </section>
        )}
      </div>
      {sources.length > 0 && (
        <section className="sources" aria-labelledby={`${turnId}-sources`}>
          <h3 className="sources__title" id={`${turnId}-sources`}>
            {status === 'weak_match'
              ? 'Closest official pages found (not close enough to answer from)'
              : answered
                ? 'Official pages behind this answer'
                : 'Official pages searched'}
          </h3>
          <SourceList turnId={turnId} items={cited.length ? cited : uncited} />
          {cited.length > 0 && uncited.length > 0 && (
            <details className="sources__more">
              <summary>
                {uncited.length === 1 ? '1 more page was searched' : `${uncited.length} more pages were searched`} but not cited
              </summary>
              <SourceList turnId={turnId} items={uncited} />
            </details>
          )}
        </section>
      )}
    </>
  )
}

const NOT_COVERED_REASON: Record<Exclude<AnswerStatus, 'answered'>, string> = {
  out_of_scope: 'This question is outside what the assistant covers: Spanish visas, permits, taxes and Social Security.',
  weak_match: 'No official page matched this question closely enough, so the assistant did not guess.',
  model: 'The official pages found don’t answer this question.',
}

/** A rubber-stamp notice for "I don't know" answers, so they never read like a real answer. */
function NotCovered({ status, confidence }: { status: Exclude<AnswerStatus, 'answered'>; confidence: number | null }) {
  return (
    <div className="not-covered" role="note">
      <span className="not-covered__stamp" aria-hidden="true">
        No answer · <span lang="es">Sin respuesta</span>
      </span>
      <p className="not-covered__reason">
        {NOT_COVERED_REASON[status]}
        {status === 'weak_match' && confidence !== null && (
          <span className="not-covered__score"> Best match: {Math.round(confidence * 100)}%.</span>
        )}
      </p>
    </div>
  )
}

function SourceList({ turnId, items }: { turnId: string; items: { source: Source; index: number }[] }) {
  return (
    <ol className="sources__list">
      {items.map(({ source, index }) => (
        <li key={source.url} id={sourceId(turnId, index)} className="source">
          <span className="source__numbers" aria-label={`Citations ${source.numbers.join(', ')}`}>
            {source.numbers.map((n) => (
              <span key={n} className="source__number">
                {n}
              </span>
            ))}
          </span>
          <a className="source__link" href={source.url} target="_blank" rel="noopener noreferrer" lang="es">
            <span className="source__name">{source.title}</span>
            <span className="source__host">
              {hostOf(source.url)}
              {source.downloaded && <> · checked {formatDate(source.downloaded)}</>}
              <span className="visually-hidden"> (opens in a new tab)</span>
            </span>
          </a>
        </li>
      ))}
    </ol>
  )
}

/** '2026-11-23' -> '23 Nov 2026'; anything unexpected is shown as it is. */
function formatDate(isoDate: string) {
  const date = new Date(`${isoDate}T00:00:00`)
  return Number.isNaN(date.getTime())
    ? isoDate
    : date.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })
}
