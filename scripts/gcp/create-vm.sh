#!/usr/bin/env bash
# EXPERIMENTAL, not yet verified end to end: check the image family, quota and
# prices for your zone before relying on it.
# Create a GPU VM for LittleBit training trials. Run from a machine with gcloud
# (Cloud Shell works). Billing starts at creation: delete the VM when done.
#
#   PROJECT=my-proj ZONE=us-central1-a bash create-vm.sh            # L4 smoke test
#   PROFILE=a100 ZONE=us-central1-f bash create-vm.sh                # 1x A100 80GB
set -euo pipefail

: "${PROJECT:?set PROJECT}"
ZONE=${ZONE:-us-central1-a}
NAME=${NAME:-littlebit-trial}
PROFILE=${PROFILE:-l4}
SPOT=${SPOT:-1}

case "$PROFILE" in
    l4)   machine=g2-standard-8;  accel=();                                         disk=200 ;;
    t4)   machine=n1-standard-8;  accel=(--accelerator=type=nvidia-tesla-t4,count=1); disk=200 ;;
    a100) machine=a2-ultragpu-1g; accel=();                                         disk=500 ;;
    *) echo "unknown PROFILE $PROFILE (l4|t4|a100)" >&2; exit 1 ;;
esac

# Pick the newest Deep Learning VM family with CUDA 12.x on Ubuntu 22.04, or set IMAGE_FAMILY.
if [ -z "${IMAGE_FAMILY:-}" ]; then
    IMAGE_FAMILY=$(gcloud compute images list --project=deeplearning-platform-release --no-standard-images \
        --filter="family~^common-cu12.*ubuntu-2204" --format="value(family)" | sort -u | tail -1)
fi
[ -n "$IMAGE_FAMILY" ] || { echo "No CUDA image family found; list with: gcloud compute images list --project=deeplearning-platform-release --no-standard-images" >&2; exit 1; }
echo "Using image family: $IMAGE_FAMILY"

args=(--project="$PROJECT" --zone="$ZONE" --machine-type="$machine" "${accel[@]}"
      --image-family="$IMAGE_FAMILY" --image-project=deeplearning-platform-release
      --boot-disk-size="${disk}GB" --boot-disk-type=pd-ssd
      --maintenance-policy=TERMINATE --metadata=install-nvidia-driver=True)
if [ "$SPOT" = 1 ]; then args+=(--provisioning-model=SPOT --instance-termination-action=STOP); fi

gcloud compute instances create "$NAME" "${args[@]}"
echo "Next: gcloud compute ssh $NAME --zone=$ZONE --project=$PROJECT, then run setup-vm.sh"
echo "Stop billing: gcloud compute instances delete $NAME --zone=$ZONE --project=$PROJECT"
