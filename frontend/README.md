# Web app

React + TypeScript + Vite front end for the Spain visa & tax assistant. See the main [README](../README.md#5-start-the-web-app-terminal-2) for how to run it.

| File | Role |
|---|---|
| `src/api.ts` | Typed `fetch` client for `POST /ask`, with readable error messages |
| `src/App.tsx` | Page layout, conversation state, follow-up history |
| `src/components/TurnView.tsx` | One question: the bilingual answer and its official sources |
| `src/components/AnswerText.tsx` | Renders the answer's markdown and turns `[1]` into links to the sources |
| `src/citations.ts` | Citation parsing helpers (`[1]`, `[1, 2]`, `[1-3]`) and which links in an answer are clickable; tested in `src/citations.test.ts` (`npm test`) |
| `src/index.css` | All styles (light and dark) |

`VITE_API_URL` sets the API address (see `.env.example`).
