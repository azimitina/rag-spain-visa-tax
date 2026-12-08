import { useEffect, useState } from 'react'

type Theme = 'light' | 'dark'

const systemQuery = window.matchMedia('(prefers-color-scheme: dark)')

function savedTheme(): Theme | null {
  const saved = localStorage.getItem('theme')
  return saved === 'light' || saved === 'dark' ? saved : null
}

/** Switches between light and dark. Until it is clicked, the page follows the system setting. */
export function ThemeButton() {
  const [chosen, setChosen] = useState<Theme | null>(savedTheme)
  const [systemDark, setSystemDark] = useState(systemQuery.matches)

  useEffect(() => {
    const onChange = (e: MediaQueryListEvent) => setSystemDark(e.matches)
    systemQuery.addEventListener('change', onChange)
    return () => systemQuery.removeEventListener('change', onChange)
  }, [])

  useEffect(() => {
    if (chosen) {
      document.documentElement.dataset.theme = chosen
      localStorage.setItem('theme', chosen)
    }
  }, [chosen])

  const dark = (chosen ?? (systemDark ? 'dark' : 'light')) === 'dark'
  const label = dark ? 'Switch to light mode' : 'Switch to dark mode'

  return (
    <button
      type="button"
      className="theme-button"
      onClick={() => setChosen(dark ? 'light' : 'dark')}
      aria-label={label}
      title={label}
    >
      {dark ? (
        // Sun: shown in dark mode, switches to light
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
        </svg>
      ) : (
        // Moon: shown in light mode, switches to dark
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11z" />
        </svg>
      )}
    </button>
  )
}
