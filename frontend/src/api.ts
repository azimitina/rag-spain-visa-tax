// Typed client for the FastAPI backend (scripts/api.py).

export const API_URL = (import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000').replace(/\/+$/, '')

/** Same limit the backend enforces, so the user sees it before sending. */
export const MAX_QUESTION_LENGTH = 1000

/** The backend only uses the last 3 turns, so don't send more. */
const HISTORY_TURNS = 3

/** Give up after this long, so a stuck server doesn't leave the spinner running forever. */
export const REQUEST_TIMEOUT_MS = 120_000

export interface Source {
  numbers: number[] // the [1], [2] citation numbers that point to this page
  title: string
  url: string
  similarity: number | null
  downloaded?: string | null // when the page's text was saved (YYYY-MM-DD)
}

/**
 * "I don't know" states. answered = a real answer; the others explain why there isn't one:
 * out_of_scope = not about Spanish visas/taxes, weak_match = no official page matched closely,
 * model = the pages found don't answer it.
 */
export type AnswerStatus = 'answered' | 'out_of_scope' | 'weak_match' | 'model'

export interface AskResponse {
  question: string
  standalone_question: string
  answer: string
  answer_en: string
  answer_es: string
  sources: Source[]
  status: AnswerStatus
  confidence: number | null // best match of the pages found, 0 to 1
}

export interface HistoryTurn {
  question: string
  answer: string
}

export class AskError extends Error {}

export async function askQuestion(
  question: string,
  history: HistoryTurn[],
  signal?: AbortSignal,
): Promise<AskResponse> {
  let response: Response
  const timeout = AbortSignal.timeout(REQUEST_TIMEOUT_MS)
  try {
    response = await fetch(`${API_URL}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, history: history.slice(-HISTORY_TURNS) }),
      // Stops on whichever comes first: the user starting over, or the timeout.
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    })
  } catch (error) {
    if (signal?.aborted) throw error
    if (timeout.aborted) {
      throw new AskError('The server took too long to answer. Try again in a moment.')
    }
    throw new AskError(
      `Couldn't reach the API at ${API_URL}. Start it from the project folder with "uvicorn api:app --app-dir scripts", then try again.`,
    )
  }

  if (response.ok) return response.json()

  if (response.status === 422) {
    // FastAPI says which field was wrong in detail[].loc, e.g. ["body", "question"].
    // Only blame the question's length when the question is what failed.
    const field = await response
      .json()
      .then((body) => body?.detail?.[0]?.loc?.[1])
      .catch(() => undefined)
    if (field === 'history') {
      throw new AskError('The server couldn\'t use the earlier conversation. Click "Start over" and ask again.')
    }
    throw new AskError(`Questions can be up to ${MAX_QUESTION_LENGTH} characters and can't be empty.`)
  }
  if (response.status === 413) {
    throw new AskError('The conversation is too long to send. Click "Start over" and ask again.')
  }
  if (response.status === 429) {
    throw new AskError('Too many questions in a short time. Wait a minute and try again.')
  }
  let detail = ''
  try {
    const body = await response.json()
    if (typeof body?.detail === 'string') detail = body.detail
  } catch {
    // not JSON; fall through to the generic message
  }
  throw new AskError(detail || `The server couldn't answer (error ${response.status}). Try again in a moment.`)
}
