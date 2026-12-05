# DigitalTwin Clinical Report Workspace

The React/Vite frontend reuses the Point Bust template's animated stage and styling for a DigitalTwin report dashboard. It connects to the FastAPI backend in `E:\DigitalTwin`.

## Run locally

Start the backend from `E:\DigitalTwin`:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8001
```

Set `GEMINI_API_KEY` in the backend environment before analyzing reports. This frontend is configured in `.env.local` to use `http://127.0.0.1:8001`. Change `VITE_API_BASE_URL` if the API runs elsewhere.

Start the frontend from this folder:

```powershell
npm install
npm run dev
npm run typecheck
npm run build
```

## Features

- **Start a project** uploads a PDF, JPEG, PNG, or WebP to `/api/analyze-report`. Optional patient context is supported.
- Displays the backend's summary, report type, urgency, consultation percentage, abnormal markers, disease predictions, recommended scan and next steps, remedies, follow-up questions, and matched or generated scan workflows.
- Report history and period/category statistics are loaded from `/api/report-history`, `/api/report-statistics`, and `/api/workflows`.
- The Clinical Twin sends report context and questions to `/api/twin-chat` and displays its reply and telemetry.
- Exports the selected analysis as a FHIR `DocumentReference` bundle JSON or a browser-printable PDF summary.

## Data and privacy

The backend stores structured report-analysis JSON and aggregate fields in `E:\DigitalTwin\digitaltwin.sqlite3`. It does not save the uploaded file or optional patient context. Report files and chat context are sent to the configured Gemini service for analysis. The database may contain sensitive clinical details; protect the local machine and database accordingly.

The backend currently has no user authentication and is configured for development. Do not expose it to the public internet with real patient data.

## Template

The UI is implemented in `src/components/ui/point-bust-template.tsx` and rendered by `src/App.tsx`. The animated sticky-stage choreography and the existing lilac/lime palette are retained.

License: MIT. The underlying template credits Kedhareswer Naidu (https://kedhar.pages.dev).
