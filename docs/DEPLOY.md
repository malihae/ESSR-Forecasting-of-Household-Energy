# Deployment

Three paths: run it locally, publish it on Vercel, or ship the container
anywhere. The dashboard is static; the Monte Carlo scenario runs in a Python
function.

## 1. Local

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-pipeline.txt
python -m src.pipeline --backend standin
uvicorn api.index:app --reload
```

Open <http://localhost:8000>. The same process serves `public/` and `/api/*`.
`pytest` should pass before you deploy.

The interactive schema lives at `/api/docs` and is mounted only when
`ESSR_API_DOCS=1` is set (for example
`ESSR_API_DOCS=1 uvicorn api.index:app --reload`). Without the flag the app
serves the endpoints the dashboard calls and answers 404 for `/api/docs` and
`/api/openapi.json`, which is how it is deployed.

To use the real dataset from scratch:

```bash
python -m src.fetch_public_data
python -m src.pipeline --backend standin
```

## 2. GitHub

The repository ships the generated payloads (`data_export/`, `public/data/`,
`outputs/figures/`), so a clone works without running the pipeline.

```bash
git init
git add .
git commit -m "Household ESSR forecasting: pipeline, API and dashboard"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

`.gitignore` already excludes the virtual environments, the 57 MB raw archive,
checkpoints and the Arrow file. Do not commit `_datawork/` or `checkpoints/`.

## 3. Vercel

The production site is at <https://essr-forecasting.vercel.app>. It was
deployed from this folder with the Vercel CLI and checked against the endpoints
listed below.

1. Push the repository to GitHub first.
2. In Vercel choose **Add New → Project**, import the repository.
3. Framework preset: **Other**. Leave the build command and output directory
   empty.
4. Root directory: the repository root (where `vercel.json` lives).
5. Deploy. No environment variables are required.

How the pieces connect:

- `public/` is served as static files at the site root.
- `api/index.py` exports the FastAPI `app`; Vercel's Python runtime turns it
  into a function mounted at `/api`, so `/api/health` reaches FastAPI with that
  path intact and needs no rewriting.
- `vercel.json` bundles `src/`, `data_export/`, `public/` and `config.yaml`
  with the function through a single `includeFiles` glob. It deliberately has
  no `rewrites`: a rewrite whose destination is `/api/index.py` replaces the
  request path with the destination, so every endpoint would see
  `/api/index.py` and return 404 while the UI still rendered.
- `requirements.txt` is intentionally small (numpy, fastapi, pydantic). The
  pipeline dependencies (pandas, scipy, matplotlib) are not installed on
  Vercel, which keeps the function inside the size limit.

Verify after the first deployment:

```bash
curl -s https://<your-app>.vercel.app/api/health
curl -s https://<your-app>.vercel.app/api/meta
curl -s -X POST https://<your-app>.vercel.app/api/whatif \
  -H "Content-Type: application/json" \
  -d '{"household_id":"A001","pv_scale":1.2,"demand_scale":1.0,"scenarios":2000}'
```

Then open the site, change a household, and run one scenario. The status line
under the button should report the compute time.

### Deploy without GitHub (CLI)

If you do not want to connect a repository yet, the CLI can upload this folder
directly. It still needs your Vercel account:

```bash
npx vercel login                 # one time, opens a browser
bash scripts/deploy_vercel.sh    # production deploy
```

Or create a token at <https://vercel.com/account/tokens> and run
`VERCEL_TOKEN=... bash scripts/deploy_vercel.sh`. Never commit the token; the
script reads it from the environment and does not write it to disk.

### What was verified

Before deploying, the function bundle was reproduced with only
`requirements.txt` installed (numpy, fastapi, pydantic, plus uvicorn for the
test). With pandas and scipy absent, `/`, `/data/dashboard.json`, `/api/health`
and `/api/whatif` all returned 200. That is the dependency set Vercel installs
for `api/index.py`.

On the live deployment:

- `/` and the CSS/JS assets return 200; the page loads both engines.
- `/api/health`, `/api/meta`, `/api/households`, `/api/household/A001` return
  200 JSON.
- `POST /api/whatif` returns 200 in about 0.6 s (cold) and 0.16 s warm for
  5,000 scenarios.
- Out-of-range scales return 422; unknown households and runs return 404.

The CLI uploads the working folder, so `.vercelignore` keeps the virtualenvs,
the raw archive and the scratch folders out of the deployment.

## 4. Add the fine-tuned Chronos run

The deployed site can only replay forecasts that were produced offline. To put a
real Chronos run behind it:

1. Open `notebooks/train_chronos_colab.ipynb` in Colab with a GPU runtime.
2. Set the repository URL in the first code cell.
3. Run the notebook. It fine-tunes the checkpoint, re-runs the pipeline with
   `--backend chronos`, and downloads a zip.
4. Unzip over the repository and commit:

   ```bash
   git add data_export public/data outputs/figures
   git commit -m "Add fine-tuned Chronos forecasts"
   git push
   ```

Vercel redeploys on push. The dashboard now lists both engines and selects
Chronos by default; `public/data/dashboard.json` contains `runs.chronos`.

The checkpoint itself stays out of git. To regenerate forecasts later, either
keep it on a GPU machine or attach it as a release asset and download it before
running `python -m src.pipeline`.

## 5. Docker

```bash
docker build -t essr-forecasting .
docker run --rm -p 8000:8000 essr-forecasting
```

The image installs the pipeline dependencies because it runs the full app, not
just the function.

## 6. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: src` on Vercel | `includeFiles` did not match | Keep the `functions` block in `vercel.json`; deploy from the root |
| Every `/api/*` returns `{"detail":"Not Found"}` | A rewrite sends requests to `/api/index.py` and replaces the path | Remove the rewrite; let Vercel mount the file at `/api` |
| `/api/*` returns the HTML page | Function not detected | Check that `api/index.py` exports `app`; redeploy without a cache |
| 503 "inference.json is missing" | Payload not committed | Run the pipeline and commit `data_export/` |
| Page shows "payload is not here yet" | `public/data/dashboard.json` missing | Re-run the pipeline; it writes both copies |
| Sliders disabled, "controls are offline" | Static host without the API | Use Vercel or run `uvicorn`; GitHub Pages cannot run Python |
| Function exceeds the size limit | Heavy dependencies leaked into `requirements.txt` | Keep pandas/scipy/matplotlib in `requirements-pipeline.txt` |
| Scenario is slow on the first click | Cold start | Warm with `curl /api/health`; reduce scenarios |
| Charts blank | JavaScript error | Open the browser console; check that `app.js` and `dashboard.json` load |
| Numbers differ from the paper | Different data, window and covariates | Expected; see `docs/REVIEW.md` |

## 7. Updating results

```bash
python -m src.pipeline --backend standin   # fast, no GPU
python -m src.pipeline --backend chronos --model <checkpoint>
```

Runs are merged by dataset fingerprint. If the data or the split changes, the
old runs are discarded and the dashboard is rebuilt, so a stale run cannot sit
next to a new one.
