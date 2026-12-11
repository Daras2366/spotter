# Spotter frontend

The `/live-session` route connects a local webcam to the Python squat models. Dashboard and history use demo data. See the repository [quick start](../README.md#live-frontend-quick-start) and [backend protocol](../backend/README.md). The frontend never embeds model weights or API secrets.

This project was built with [Lovable](https://lovable.dev).

## Build with Lovable

Continue developing this project in the [Lovable editor](https://lovable.dev/projects/c7b7c3fe-abbc-4263-b303-808c3c83d273).

- **Ship faster**: describe what you want to build and Lovable handles the code.
- **Stay in sync**: every change made in Lovable is committed straight to this repository.
- **Full ownership**: this code is yours. Push to `main` on GitHub and your changes sync back into Lovable, ready for your next prompt.

## Development

Install the Python requirements and existing model artifacts as described in the repository [quick start](../README.md#live-frontend-quick-start). Start the backend from the repository root in one PowerShell window:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Install Node.js and npm, then start the frontend in another PowerShell window from the repository root:

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173/live-session`. The development server fails if port 5173 is occupied. Run `npm run test`, `npx tsc --noEmit`, `npm run build`, and `npm run lint` to verify the frontend.

The browser submits distinct frames for Lite pose processing at no more than 15 FPS. Experimental ALEX depth and Zenodo back/heel feedback may abstain when the view or landmarks are insufficient; model scores are not calibrated for webcam use. The browser does not run the frozen Tasks Full heel classifier, which requires genuine 30 FPS original-frame capture. The standalone experimental webcam remains available with `.\.venv\Scripts\python.exe webcam.py --exercise squat --view side --camera 0 --experimental-form` from the repository root.
