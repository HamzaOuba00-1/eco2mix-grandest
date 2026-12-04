<#
.SYNOPSIS
    Deploy WattCast to Google Cloud (Cloud Run service + hourly Cloud Run job + Cloud Storage).

.DESCRIPTION
    Runs only the steps you name, in the order given below. Every step can be previewed
    with -WhatIf: the gcloud and docker commands are printed, nothing is created or changed.
    Read-only checks (does the bucket already exist?) still run under -WhatIf.

    Steps, in order:
      Bucket     Cloud Storage bucket for models, forecasts and data (us-east1, private)
      Account    service account used by the service and the job, write access to that bucket only
      Image      local docker build (without Prefect), pushed to GitHub Container Registry
                 (public images are free there; Cloud Run deploys them directly)
      Seed       one-time upload of the local data and artifacts (models, archive, monitoring)
      Service    Cloud Run service: web page and API, public, scales to zero
      Job        Cloud Run job running `wattcast cycle`
      Scheduler  Cloud Scheduler job that runs the job every hour (3 jobs free per billing
                 account, then paid: see deploy/gcp/README.md)
      Domain     maps wattcast.spaceh.online to the service (then add the CNAME at the registrar)

.EXAMPLE
    .\deploy\gcp\deploy.ps1 -Step Bucket,Account -WhatIf
.EXAMPLE
    .\deploy\gcp\deploy.ps1 -Step Image,Service,Job
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("Bucket", "Account", "Image", "Seed", "Service", "Job", "Scheduler", "Domain")]
    [string[]]$Step,

    [string]$Project = "veloflow-513808",
    [string]$Region = "us-east1",
    [string]$Domain = "wattcast.spaceh.online",
    # GitHub Container Registry namespace (lowercase GitHub account name).
    [string]$Registry = "ghcr.io/hamzaouba00-1",
    # Image tag; defaults to the current git commit, so every image is traceable to the code.
    [string]$Tag = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version 3

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Bucket = "$Project-wattcast"
$Account = "wattcast-runner@$Project.iam.gserviceaccount.com"
$Service = "wattcast"
$Job = "wattcast-cycle"
$Schedule = "wattcast-cycle-hourly"
if (-not $Tag) { $Tag = (& git -C $Root rev-parse --short HEAD).Trim() }
$Image = "$Registry/wattcast:$Tag"
$EnvVars = "WATTCAST_ARTIFACTS_URI=gs://$Bucket,WATTCAST_SYNC_DATA=1"

function Invoke-Native {
    # Runs a command, or only prints it under -WhatIf. Stops on a non-zero exit code.
    [CmdletBinding(SupportsShouldProcess = $true)]
    param([string]$Exe, [string[]]$Arguments)
    $line = "$Exe $($Arguments -join ' ')"
    if ($PSCmdlet.ShouldProcess($line, "Run")) {
        # Native tools write progress to stderr; PowerShell 5.1 would turn it into errors.
        $ErrorActionPreference = "Continue"
        & $Exe @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Failed with exit code ${LASTEXITCODE}: $line" }
    }
}

function Test-Native {
    # True if a read-only command (describe) succeeds: used to skip what already exists.
    param([string]$Exe, [string[]]$Arguments)
    $ErrorActionPreference = "Continue"
    & $Exe @Arguments *> $null
    return ($LASTEXITCODE -eq 0)
}

function Write-Utf8 {
    # No byte order mark (Set-Content in PowerShell 5.1 adds one, which breaks JSON readers).
    param([string]$Path, [string]$Text)
    [System.IO.File]::WriteAllText($Path, $Text, (New-Object System.Text.UTF8Encoding $false))
}

$Common = @("--project=$Project")
# gcloud.cmd, not the gcloud.ps1 wrapper: the wrapper's own commands would obey -WhatIf too,
# and the read-only checks would then not run properly.
$Gcloud = "gcloud.cmd"
Write-Host "Project $Project, region $Region, image $Image"

if ($Step -contains "Bucket") {
    if (Test-Native $Gcloud (@("storage", "buckets", "describe", "gs://$Bucket") + $Common)) {
        Write-Host "Bucket gs://$Bucket already exists"
    } else {
        Invoke-Native $Gcloud (@("storage", "buckets", "create", "gs://$Bucket",
            "--location=$Region", "--default-storage-class=STANDARD",
            "--uniform-bucket-level-access", "--public-access-prevention") + $Common)
    }
}

if ($Step -contains "Account") {
    if (Test-Native $Gcloud (@("iam", "service-accounts", "describe", $Account) + $Common)) {
        Write-Host "Service account $Account already exists"
    } else {
        Invoke-Native $Gcloud (@("iam", "service-accounts", "create", "wattcast-runner",
            "--display-name=WattCast service and scheduled job") + $Common)
    }
    # Read and write objects in the WattCast bucket only: no project-wide role.
    Invoke-Native $Gcloud (@("storage", "buckets", "add-iam-policy-binding", "gs://$Bucket",
        "--member=serviceAccount:$Account", "--role=roles/storage.objectAdmin") + $Common)
}

if ($Step -contains "Image") {
    $dirty = (& git -C $Root status --porcelain --untracked-files=no)
    if ($dirty) { throw "Uncommitted changes: commit first, so that the tag $Tag matches the code" }
    # Needs `docker login ghcr.io` once, with a GitHub token that has the write:packages scope.
    Invoke-Native docker @("build", "--platform=linux/amd64", "--provenance=false",
        "--build-arg", "EXTRAS=--extra gcp", "-t", $Image, $Root)
    Invoke-Native docker @("push", $Image)
}

if ($Step -contains "Seed") {
    # One time, before the first deployment: the service needs a champion model and data.
    if (Test-Native $Gcloud (@("storage", "objects", "describe",
            "gs://$Bucket/champion.json") + $Common)) {
        throw "gs://$Bucket already has a champion: refusing to overwrite production artifacts"
    }
    Invoke-Native $Gcloud (@("storage", "rsync", (Join-Path $Root "artifacts"), "gs://$Bucket",
        "--recursive", "--exclude=^locks[/\\]") + $Common)
    $files = @{
        "data/wattcast.duckdb"           = "data\wattcast.duckdb"
        "data/weather/observed.parquet"  = "data\weather\observed.parquet"
        "data/weather/forecasts.parquet" = "data\weather\forecasts.parquet"
    }
    foreach ($key in $files.Keys) {
        Invoke-Native $Gcloud (@("storage", "cp", (Join-Path $Root $files[$key]),
            "gs://$Bucket/$key") + $Common)
    }
    # The manifest goes last: the service downloads the data once it sees it.
    $manifest = Join-Path $env:TEMP "wattcast-manifest.json"
    $now = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ss+00:00")
    Write-Utf8 $manifest "{`"updated_at`": `"$now`"}"
    Invoke-Native $Gcloud (@("storage", "cp", $manifest, "gs://$Bucket/data/manifest.json") + $Common)
}

if ($Step -contains "Service") {
    # Request-based billing, scales to zero; measured memory use about 150 MiB.
    Invoke-Native $Gcloud (@("run", "deploy", $Service, "--image=$Image", "--region=$Region",
        "--service-account=$Account", "--allow-unauthenticated",
        "--cpu=1", "--memory=512Mi", "--concurrency=40",
        "--min-instances=0", "--max-instances=2",
        "--set-env-vars=$EnvVars") + $Common)
}

if ($Step -contains "Job") {
    # A training run measured 442 MB and 29 s on one CPU; one try, no overlap (locked anyway).
    Invoke-Native $Gcloud (@("run", "jobs", "deploy", $Job, "--image=$Image", "--region=$Region",
        "--service-account=$Account", "--command=wattcast", "--args=cycle",
        "--cpu=1", "--memory=1Gi", "--task-timeout=15m", "--max-retries=0",
        "--set-env-vars=$EnvVars") + $Common)
}

if ($Step -contains "Scheduler") {
    Invoke-Native $Gcloud (@("run", "jobs", "add-iam-policy-binding", $Job, "--region=$Region",
        "--member=serviceAccount:$Account", "--role=roles/run.invoker") + $Common)
    if (Test-Native $Gcloud (@("scheduler", "jobs", "describe", $Schedule,
            "--location=$Region") + $Common)) {
        Write-Host "Scheduler job $Schedule already exists"
    } else {
        # Minute 20 of every hour (UTC); the forecast is issued by the 12:20 Paris run.
        Invoke-Native $Gcloud (@("scheduler", "jobs", "create", "http", $Schedule,
            "--location=$Region", "--schedule=20 * * * *", "--time-zone=Etc/UTC",
            "--uri=https://run.googleapis.com/v2/projects/$Project/locations/$Region/jobs/${Job}:run",
            "--http-method=POST", "--oauth-service-account-email=$Account") + $Common)
    }
}

if ($Step -contains "Domain") {
    # Same mechanism as veloflow.spaceh.online (Cloud Run domain mapping, in Preview).
    Invoke-Native $Gcloud (@("beta", "run", "domain-mappings", "create", "--service=$Service",
        "--domain=$Domain", "--region=$Region") + $Common)
    Write-Host "Then add at the registrar: CNAME  wattcast  ghs.googlehosted.com."
}
