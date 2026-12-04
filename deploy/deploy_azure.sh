#!/usr/bin/env bash
set -euo pipefail

# One-shot Azure VM deployment for NSE Paper Trader (Standard_B1s / Standard_B1ms)
# Requires: `az login` completed beforehand.
RG="${AZURE_RG:-nse-trader-rg}"
LOC="${AZURE_LOC:-centralindia}"
VM_NAME="${AZURE_VM:-nse-paper-vm}"
VM_SIZE="${AZURE_VM_SIZE:-Standard_B2ats_v2}"
VM_ZONE="${AZURE_ZONE:-1}"
ADMIN_USER="${AZURE_USER:-azureuser}"

if ! command -v az >/dev/null 2>&1; then
  echo "ERROR: Azure CLI (az) is not installed. Run: brew install azure-cli && az login" >&2
  exit 1
fi

az account show >/dev/null 2>&1 || { echo "Run 'az login' first." >&2; exit 1; }

echo "Creating resource group $RG in $LOC..."
az group create -n "$RG" -l "$LOC" -o none

echo "Provisioning smallest VM ($VM_SIZE, 64GiB P6 Premium_LRS, zone $VM_ZONE) in $LOC..."
if ! IP=$(az vm create \
  -g "$RG" -n "$VM_NAME" -l "$LOC" --zone "$VM_ZONE" \
  --image Ubuntu2404 \
  --size "$VM_SIZE" \
  --os-disk-size-gb 64 \
  --storage-sku Premium_LRS \
  --assign-identity \
  --admin-username "$ADMIN_USER" \
  --generate-ssh-keys \
  --public-ip-sku Standard \
  --query publicIpAddress -o tsv); then
  echo "$VM_SIZE failed in zone $VM_ZONE; retrying with Standard_B2ts_v2..."
  IP=$(az vm create \
    -g "$RG" -n "$VM_NAME" -l "$LOC" --zone "$VM_ZONE" \
    --image Ubuntu2404 \
    --size Standard_B2ts_v2 \
    --os-disk-size-gb 64 \
    --storage-sku Premium_LRS \
    --assign-identity \
    --admin-username "$ADMIN_USER" \
    --generate-ssh-keys \
    --public-ip-sku Standard \
    --query publicIpAddress -o tsv)
fi

PRINCIPAL_ID=$(az vm show -g "$RG" -n "$VM_NAME" --query "identity.principalId" -o tsv)
RG_ID=$(az group show -n "$RG" --query id -o tsv)
az role assignment create --assignee "$PRINCIPAL_ID" --role "Virtual Machine Contributor" --scope "$RG_ID" -o none || true

echo "VM IP: $IP — packaging artifacts and deploying..."
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TAR="/tmp/nse_trader_bundle.tar.gz"
tar -czf "$TAR" -C "$ROOT_DIR" \
  src/deploy/live_paper_trader.py \
  src/__init__.py src/deploy/__init__.py \
  deploy/artifacts deploy/requirements_vm.txt deploy/bootstrap_vm.sh 2>/dev/null || \
tar -czf "$TAR" -C "$ROOT_DIR" \
  src/deploy/live_paper_trader.py \
  deploy/artifacts deploy/requirements_vm.txt deploy/bootstrap_vm.sh

ssh -o StrictHostKeyChecking=no "$ADMIN_USER@$IP" "sudo mkdir -p /opt/nse-trader && sudo chown -R $ADMIN_USER:$ADMIN_USER /opt/nse-trader"
scp -o StrictHostKeyChecking=no "$TAR" "$ADMIN_USER@$IP:/tmp/bundle.tar.gz"
ssh -o StrictHostKeyChecking=no "$ADMIN_USER@$IP" "tar -xzf /tmp/bundle.tar.gz -C /opt/nse-trader && mkdir -p /opt/nse-trader/src/deploy && touch /opt/nse-trader/src/__init__.py /opt/nse-trader/src/deploy/__init__.py && bash /opt/nse-trader/deploy/bootstrap_vm.sh"

echo "Deployed! Smoke testing snapshot run on VM..."
ssh -o StrictHostKeyChecking=no "$ADMIN_USER@$IP" "cd /opt/nse-trader && .venv/bin/python -m src.deploy.live_paper_trader --mode snapshot --date 2026-11-27 && rm -f /opt/nse-trader/deploy/logs/open_trades_*.json && sudo systemctl start nse-trader.service && sudo systemctl status nse-trader.service --no-pager | head -n 12"
echo "LIVE ON AZURE: ssh $ADMIN_USER@$IP 'tail -f /opt/nse-trader/deploy/logs/trader_*.log'"
