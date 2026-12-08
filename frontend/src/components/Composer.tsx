import { useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { MAX_QUESTION_LENGTH } from '../api'

interface Props {
  onAsk: (question: string) => void
  busy: boolean
  followUp: boolean
}

export function Composer({ onAsk, busy, followUp }: Props) {
  const [text, setText] = useState('')
  const ref = useRef<HTMLTextAreaElement>(null)

  // Grow with the text, up to the max-height set in CSS. Modern browsers do this with
  // `field-sizing: content`; this is the fallback for the rest.
  useLayoutEffect(() => {
    const el = ref.current
    if (!el || CSS.supports('field-sizing', 'content')) return
    el.style.height = 'auto'
    el.style.height = `${el.scrollHeight}px`
  }, [text])

  const trimmed = text.trim()
  function submit(event?: FormEvent) {
    event?.preventDefault()
    if (busy) return
    // An empty box: the button stays solid (it never looks broken); it just puts you in the box.
    if (!trimmed) return ref.current?.focus()
    onAsk(trimmed)
    setText('')
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      submit()
    }
  }

  const left = MAX_QUESTION_LENGTH - text.length

  return (
    <form className="composer" onSubmit={submit}>
      <label htmlFor="question" className="visually-hidden">
        {followUp ? 'Ask a follow-up question' : 'Your question'}
      </label>
      <textarea
        id="question"
        ref={ref}
        rows={1}
        value={text}
        maxLength={MAX_QUESTION_LENGTH}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={onKeyDown}
        placeholder={followUp ? 'Ask a follow-up question' : 'For example: can my family join me on a digital nomad visa?'}
        aria-describedby={left < 150 ? 'question-count' : undefined}
      />
      <button type="submit" className="button button--primary" disabled={busy}>
        {busy ? (
          'Answering…'
        ) : (
          <>
            Ask
            <span className="button__arrow" aria-hidden="true">
              →
            </span>
          </>
        )}
      </button>
      {left < 150 && (
        <p id="question-count" className="composer__count" aria-live="polite">
          {left} characters left
        </p>
      )}
    </form>
  )
}
