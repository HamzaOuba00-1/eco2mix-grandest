# Deploying WattCast on Google Cloud

WattCast runs on serverless products only, in `us-east1`, in the same project and billing
account as another small app. Everything is sized to stay inside the free tiers, which are
shared by every project of the billing account.

```mermaid
flowchart LR
    S[Cloud Scheduler<br>every hour, minute 20] -->|runs| J[Cloud Run job<br>wattcast cycle]
    J -->|RTE realtime data| O[ODRÉ API]
    J -->|weather forecasts| M[Open-Meteo API]
    J <-->|data, models,<br>forecast archive| B[(Cloud Storage<br>bucket)]
    B -->|data and champion model,<br>checked every 5 min| A[Cloud Run service<br>API and web page]
    U[Visitors] -->|wattcast.spaceh.online| A
```

- **Service** `wattcast`: the FastAPI app and the static page. Scales to zero, request-based
  billing. At startup, and then at most every 5 minutes, it downloads the data again if the
  job has published a new version (`data/manifest.json`).
- **Job** `wattcast-cycle`, run every hour: `wattcast cycle` ingests the latest RTE data, updates
  the weather (nightly, and before the issue), issues the day-ahead forecast after 12:00 Paris
  time, retrains weekly (the new model is served only if it passes the guardrails) and scores
  the issued forecasts daily. A failed step is reported and does not stop the others; a lock
  in the bucket prevents overlapping runs.
- **Bucket** `<project>-wattcast`: model registry, forecast archive, monitoring, and the working
  data (DuckDB file and weather, about 18 MB). Only changed files are uploaded.
- **Image**: built without Prefect (`--build-arg EXTRAS="--extra gcp"`), about 250 MB compressed,
  published as a public package on GitHub Container Registry (`ghcr.io/hamzaouba00-1/wattcast`).
  Cloud Run deploys public GHCR images directly and keeps its own copy while a revision uses
  it, so Artifact Registry, whose free 0.5 GB is already used by the other app, is not needed.
  The image holds only the code and its dependencies: no data, no credentials.

## Measured sizing (2026-12-04, on a laptop, Docker, one CPU)

| What | Measured |
|---|---|
| Image, compressed (`docker save` with gzip, close to what a registry stores) | 249 MB |
| API memory after serving every endpoint | 148 MiB |
| API ready after container start (local data, no download) | about 4 s |
| Weekly training, inside the image | 29 s, 442 MB peak memory |
| Hourly run with nothing else due (`uv run wattcast cycle`, outside Docker) | 9 s |
| Data synchronized (DuckDB + weather) | 18 MB |
| One model version | 3.6 MB |

## Monthly cost estimate

These are **estimates** derived from the measurements above, not observed bills. Prices
and free tiers were read on cloud.google.com on 2026-12-04.

| Product | Expected use | Free tier (per billing account) | Estimate |
|---|---|---|---|
| Cloud Run job | 720 runs, assumed at most 30 s each on 1 vCPU / 1 GiB: about 22,000 vCPU-s and 22,000 GiB-s | 240,000 vCPU-s, 450,000 GiB-s | 0 $ |
| Cloud Run service | scales to zero, billed only while serving | 180,000 vCPU-s, 360,000 GiB-s, 2 M requests | 0 $ for portfolio traffic |
| Cloud Storage | under 0.3 GB in the first year; about 4 write (class A) operations per hourly run, about 3,000 a month | 5 GB-month, 5,000 class A, 50,000 class B | 0 $ if the other app keeps its few hundred operations |
| Container images | on GitHub Container Registry, public package | free for public packages | 0 $ |
| Cloud Scheduler | 1 job | 3 jobs (counted in job-days: 93 a month); the billing account has 1 | 0 $ (then 0.10 $ per job per 31 days) |
| Domain mapping | none billed | | 0 $ |

So the expected total is **0 $ a month**, as long as the other app's use stays as it is
(2026-12-04 bill for the whole billing account: 0.01 $ for December 1 to 4). The closest
limit is the 5,000 Cloud Storage write operations. Check that the 1 $ budget alert is set on
the whole billing account, not on one project.

## Deploying

All commands are in [`deploy.ps1`](deploy.ps1) (Windows PowerShell 5.1). Preview any step
with `-WhatIf`; nothing is created or changed then.

Before the first image: `docker login ghcr.io` with a GitHub token (classic) that has the
`write:packages` scope. After the first push, make the package public, once, in its GitHub
settings (Package settings, Change visibility): new packages are private.

```powershell
.\deploy\gcp\deploy.ps1 -Step Bucket,Account -WhatIf
.\deploy\gcp\deploy.ps1 -Step Bucket,Account
.\deploy\gcp\deploy.ps1 -Step Image          # needs a clean git tree; the tag is the commit
.\deploy\gcp\deploy.ps1 -Step Seed           # once: local data, models and archive
.\deploy\gcp\deploy.ps1 -Step Service,Job
.\deploy\gcp\deploy.ps1 -Step Scheduler
.\deploy\gcp\deploy.ps1 -Step Domain         # then CNAME wattcast -> ghs.googlehosted.com.
```

To deploy a new version of the code: commit, then `-Step Image,Service,Job`.

## Rolling back

| Problem | Command |
|---|---|
| A new image breaks the page or the API | `gcloud run services update-traffic wattcast --to-revisions=<previous revision>=100 --region=us-east1` (`gcloud run revisions list --service=wattcast --region=us-east1` lists them) |
| A new image breaks the job | `gcloud run jobs update wattcast-cycle --image=<previous image> --region=us-east1` |
| The served model is bad | `gcloud run jobs execute wattcast-cycle --args="models,rollback,--reason,<why>" --region=us-east1` |
| Stop all scheduled work | `gcloud scheduler jobs pause wattcast-cycle-hourly --location=us-east1` (a paused job is still billed) |

Removing everything (service, job, scheduler job, domain mapping, then the bucket)
deletes the forecast archive for good: export the bucket first
(`gcloud storage rsync gs://<project>-wattcast <folder> --recursive`).
