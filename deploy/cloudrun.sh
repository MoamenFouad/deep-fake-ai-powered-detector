#!/usr/bin/env bash
# Deploy DeepShield to Google Cloud Run.
#
# Run it in Google Cloud Shell (https://shell.cloud.google.com, a terminal in the browser):
#   curl -fsSL https://raw.githubusercontent.com/MoamenFouad/deep-fake-ai-powered-detector/main/deploy/cloudrun.sh | bash
#
# What it does, in about 15 to 20 minutes the first time:
#   1. uses the current project, or creates one and links your billing account
#   2. turns on Cloud Run, Cloud Build and Artifact Registry
#   3. builds the Docker image from this repository with Cloud Build (model weights baked in)
#   4. deploys it: 2 vCPU, 4 GiB, scales to zero when nobody is using it, at most 1 copy
#   5. waits until the models are loaded and prints the public link
#
# Cost: Cloud Run's free tier (180,000 vCPU-seconds and 360,000 GiB-seconds a month) covers
# light use, and the app costs nothing while scaled to zero. CPU stays on while a copy is
# running (--no-cpu-throttling) so the models finish loading in the background; a copy
# shuts down about 15 minutes after the last visit. Storing the image (about 3 GB) in
# Artifact Registry costs roughly 0.25 USD a month. To delete everything:
#   gcloud projects delete <project id>
#
# Settings can be changed with environment variables, for example:
#   REGION=us-central1 bash cloudrun.sh
set -euo pipefail

APP="${APP:-deepshield}"
REGION="${REGION:-europe-west1}"
REPO_URL="${REPO_URL:-https://github.com/MoamenFouad/deep-fake-ai-powered-detector.git}"
CPU="${CPU:-2}"
MEMORY="${MEMORY:-4Gi}"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }

say "1/6  Checking the Google Cloud account"
ACCOUNT=$(gcloud config get-value account 2>/dev/null || true)
if [ -z "$ACCOUNT" ]; then
  echo "Not signed in. Open this from https://shell.cloud.google.com so you are signed in." >&2
  exit 1
fi
echo "Signed in as $ACCOUNT"

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
if [ -z "$PROJECT" ]; then
  PROJECT="deepshield-$(date +%s | tail -c 7)"
  say "     No project selected, creating $PROJECT"
  gcloud projects create "$PROJECT" --name="DeepShield"
fi
gcloud config set project "$PROJECT" >/dev/null
echo "Project: $PROJECT"

BILLING=$(gcloud billing projects describe "$PROJECT" --format="value(billingEnabled)" 2>/dev/null || true)
if [ "$BILLING" != "True" ]; then
  ACCOUNT_ID=$(gcloud billing accounts list --filter=open=true --format="value(name)" --limit=1)
  if [ -z "$ACCOUNT_ID" ]; then
    echo "No billing account found. Add one (a card is needed once) at" >&2
    echo "https://console.cloud.google.com/billing and run this script again." >&2
    exit 1
  fi
  say "     Linking billing account $ACCOUNT_ID"
  gcloud billing projects link "$PROJECT" --billing-account="$ACCOUNT_ID"
fi

say "2/6  Turning on Cloud Run, Cloud Build and Artifact Registry (first time only)"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

say "3/6  Getting the code (with the model files stored in Git LFS)"
if ! git lfs version >/dev/null 2>&1; then
  sudo apt-get install -y -qq git-lfs >/dev/null
fi
git lfs install --skip-repo >/dev/null
WORK=$(mktemp -d)
git clone --depth 1 "$REPO_URL" "$WORK/app"
(cd "$WORK/app" && git lfs pull)

say "4/6  Building the image with Cloud Build (about 10 minutes)"
gcloud artifacts repositories describe "$APP" --location="$REGION" >/dev/null 2>&1 \
  || gcloud artifacts repositories create "$APP" --repository-format=docker --location="$REGION" \
       --description="DeepShield images"
IMAGE="$REGION-docker.pkg.dev/$PROJECT/$APP/$APP:latest"
gcloud builds submit "$WORK/app" --tag "$IMAGE" --timeout=3600s

say "5/6  Deploying to Cloud Run"
gcloud run deploy "$APP" \
  --image "$IMAGE" \
  --region "$REGION" \
  --cpu "$CPU" --memory "$MEMORY" \
  --min-instances 0 --max-instances 1 --concurrency 4 \
  --timeout 300 --cpu-boost --no-cpu-throttling \
  --allow-unauthenticated
URL=$(gcloud run services describe "$APP" --region "$REGION" --format="value(status.url)")

say "6/6  Waiting until the models are loaded (the first start takes 1 to 3 minutes)"
for _ in $(seq 1 60); do
  if curl -fsS -m 30 "$URL/api/health" | grep -q '"models_loaded":true'; then
    curl -fsS "$URL/api/health"; echo
    say "Done. DeepShield is live at:"
    echo "  $URL"
    echo
    echo "It scales to zero when idle, so the first visit after a pause takes about a minute."
    echo "Before a presentation, keep one copy warm, then turn it off again:"
    echo "  gcloud run services update $APP --region $REGION --min-instances 1"
    echo "  gcloud run services update $APP --region $REGION --min-instances 0"
    exit 0
  fi
  sleep 10
done
echo "The app is deployed at $URL but did not report ready yet. Open it in a minute, or check the logs:"
echo "  gcloud run services logs read $APP --region $REGION --limit 50"
