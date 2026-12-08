# ChilliGuard API

## Setup and start

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

The trained checkpoints are read from `ml\models` by default. The existing
`frontend\dist` bundle is served by FastAPI at `http://127.0.0.1:8000` when
present, so its same-origin API requests reach the backend. Override model
paths, device, CORS origins, and upload limit by copying [`.env.example`](.env.example)
to `backend\.env`. The FTIR classifier checkpoint contains an SNV + linear
SVM pipeline; its separate concentration estimator uses Savitzky-Golay
first-derivative + SNV + Ridge. The `.joblib` artifact is a trusted local
pickle-based model and should not be replaced with an untrusted file.

To open the existing frontend bundle through Vite on port 5173, run these
commands in separate terminals:

```powershell
# Terminal 1: repository root
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2: frontend directory
npm run dev
```

The frontend package script serves the surviving `frontend\dist` build and
proxies `/api` requests to the backend. It does not rebuild React: the React
source files are absent from this checkout.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Liveness and API version |
| POST | `/api/predict` | Multipart prediction; fields `file` and `mode` (`binary`, `multiclass`, or `ftir`) |
| GET | `/api/model` | Model status summary |
| GET | `/api/model/status` | Readiness, per-mode checkpoint status, and class list |
| GET | `/api/model/metrics` | Existing phase-6 evaluation JSON files |
| GET | `/api/dataset` | Saved dataset metadata status |
| GET | `/api/dataset/status` | Dataset metadata and available reports |
| POST | `/api/dataset/inspect` | Return the saved dataset inspection summary |
| GET | `/api/dataset/report` | Saved dataset and evaluation report |
| GET | `/api/dataset/charts/{chart_name}` | Serve a chart from `reports\figures` |

Image modes accept JPEG, PNG, WebP, BMP, and TIFF. FTIR mode accepts CSV,
XLSX, XLS, and NPY with one numeric spectrum; vectors with a different number
of points are linearly resampled to the model's 1610 features. Uploads are
limited to 10 MB by default. A missing model returns HTTP 503 and does not
produce a placeholder prediction.

Successful predictions use `status: "prediction_ready"` and return
`predicted_class` and `confidence`; multiclass results include
`top5_predictions` and FTIR results include the available estimated
concentration. Errors use standard HTTP error codes and a `detail` message.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

The React source tree and package manifest are not present in this checkout,
so the existing frontend bundle cannot be rebuilt here. The checked-in build
artifact remains available through the backend at the address above.
