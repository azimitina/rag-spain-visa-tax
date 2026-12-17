import { useEffect, useRef, useState } from 'react'
import { AskError, askQuestion, type HistoryTurn } from './api'
import { Composer } from './components/Composer'
import { ThemeButton } from './components/ThemeButton'
import { TurnView, type Turn, type View } from './components/TurnView'

const EXAMPLES = [
  'What are the requirements for the digital nomad visa?',
  'Can I switch from a digital nomad visa to a regular self-employed permit?',
  'As an autónomo, what taxes and Social Security do I pay?',
  'Can my spouse and children come with me on a digital nomad visa?',
  'How long does the digital nomad permit last, and how do I renew it?',
]

const VIEWS: { value: View; label: string }[] = [
  { value: 'both', label: 'Both' },
  { value: 'en', label: 'English' },
  { value: 'es', label: 'Español' },
]

function loadView(): View {
  const saved = localStorage.getItem('view')
  return saved === 'en' || saved === 'es' || saved === 'both' ? saved : 'both'
}

// Unique even across hot reloads; also used in DOM ids, so it starts with a letter.
const newId = () => `t${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`

export default function App() {
  const [turns, setTurns] = useState<Turn[]>([])
  const [view, setView] = useState<View>(loadView)
  // Read out by screen readers when an answer arrives (errors already use role="alert").
  const [announcement, setAnnouncement] = useState('')
  const controller = useRef<AbortController | null>(null)

  useEffect(() => localStorage.setItem('view', view), [view])
  useEffect(() => () => controller.current?.abort(), [])

  const busy = turns.some((t) => t.status === 'pending')

  // Earlier finished turns, as the backend wants them for follow-ups.
  function historyBefore(list: Turn[], id: string): HistoryTurn[] {
    const end = list.findIndex((t) => t.id === id)
    return list
      .slice(0, end === -1 ? list.length : end)
      .flatMap((t) => (t.response ? [{ question: t.response.standalone_question, answer: t.response.answer }] : []))
  }

  async function run(turn: Turn, history: HistoryTurn[]) {
    controller.current = new AbortController()
    setAnnouncement('')
    try {
      const response = await askQuestion(turn.question, history, controller.current.signal)
      setTurns((list) => list.map((t) => (t.id === turn.id ? { ...t, status: 'done', response } : t)))
      setAnnouncement(response.status === 'answered' ? 'Answer ready.' : 'No answer found for this question.')
    } catch (error) {
      if (controller.current?.signal.aborted) return
      const message = error instanceof AskError ? error.message : 'Something went wrong. Try again.'
      setTurns((list) => list.map((t) => (t.id === turn.id ? { ...t, status: 'error', error: message } : t)))
    }
  }

  function ask(question: string) {
    if (busy) return
    const turn: Turn = { id: newId(), question, status: 'pending' }
    const history = historyBefore(turns, turn.id)
    setTurns((list) => [...list, turn])
    requestAnimationFrame(() => document.getElementById(`${turn.id}-q`)?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
    run(turn, history)
  }

  function retry(turn: Turn) {
    if (busy) return
    const history = historyBefore(turns, turn.id)
    setTurns((list) => list.map((t) => (t.id === turn.id ? { ...t, status: 'pending', error: undefined } : t)))
    run(turn, history)
  }

  function startOver() {
    controller.current?.abort()
    setTurns([])
    window.scrollTo({ top: 0 })
  }

  const started = turns.length > 0

  return (
    <div className={`app ${started ? 'app--chat' : 'app--intro'}`}>
      <p className="visually-hidden" role="status" aria-live="polite">
        {announcement}
      </p>
      <a className="skip-link" href="#question">
        Skip to the question box
      </a>
      <header className="topbar">
        <button type="button" className="brand" onClick={startOver}>
          <span className="brand__mark" aria-hidden="true" />
          <span className="brand__name">Spain visa &amp; tax questions</span>
        </button>
        <fieldset className="toggle">
          <legend className="visually-hidden">Answer language</legend>
          {VIEWS.map((v) => (
            <label key={v.value} className="toggle__option">
              <input type="radio" name="view" value={v.value} checked={view === v.value} onChange={() => setView(v.value)} />
              <span>{v.label}</span>
            </label>
          ))}
        </fieldset>
        {started && (
          <button type="button" className="button button--quiet topbar__new" onClick={startOver}>
            Start over
          </button>
        )}
        <ThemeButton />
      </header>

      <main className="main">
        {!started ? (
          <section className="intro" aria-labelledby="intro-title">
            <h1 id="intro-title" className="intro__title">
              <span lang="en">Ask about visas and taxes in Spain.</span>
              <span lang="es" className="intro__title-es">
                Pregunta sobre visados e impuestos en España.
              </span>
            </h1>
            <p className="intro__lede">
              Ask in English. You get the answer in English and Spanish, written only from official Spanish government
              pages, with a link to the page behind every claim.
            </p>
            <Composer onAsk={ask} busy={busy} followUp={false} />
            <div className="examples">
              <h2 className="examples__title">Or start with a common question</h2>
              <ul className="examples__list">
                {EXAMPLES.map((q) => (
                  <li key={q}>
                    <button type="button" className="example" onClick={() => ask(q)} disabled={busy}>
                      <span>{q}</span>
                      <span className="example__arrow" aria-hidden="true">
                        →
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
            <Disclaimer />
          </section>
        ) : (
          <div className="conversation">
            {turns.map((turn) => (
              <TurnView key={turn.id} turn={turn} view={view} onRetry={retry} />
            ))}
          </div>
        )}
      </main>

      {started && (
        <div className="dock">
          <div className="dock__inner">
            <Composer onAsk={ask} busy={busy} followUp />
            <p className="dock__note">
              Not legal or tax advice.<span className="hide-small"> Check the linked official page before you act.</span>
            </p>
          </div>
        </div>
      )}

      {!started && (
        <footer className="footer">
          <p>
            <strong>Sources:</strong> Ministerio de Inclusión, Agencia Tributaria, Seguridad Social, Unidad de Grandes
            Empresas and the BOE.
          </p>
          <p>An independent project, not affiliated with the Spanish government.</p>
        </footer>
      )}
    </div>
  )
}

function Disclaimer() {
  return (
    <aside className="disclaimer" aria-label="Disclaimer">
      <p>
        <strong>This is not legal or tax advice.</strong> Answers are generated by AI and can be incomplete, wrong or out
        of date. Always check the linked official page, and for your own case talk to a lawyer, a <em lang="es">gestor</em>{' '}
        or the relevant office.
      </p>
    </aside>
  )
}
