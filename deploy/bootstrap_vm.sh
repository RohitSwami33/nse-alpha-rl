#!/usr/bin/env bash
set -euo pipefail

# Bootstrap inside Ubuntu 22.04/24.04 Azure VM for NSE Live Paper Trader
sudo timedatectl set-timezone Asia/Kolkata

# 2 GB swapfile ensures zero OOM even on 1 GiB Standard_B1s
if [ ! -f /swapfile ]; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

# Trim idle Ubuntu bloat (saves ~55 MiB RAM)
sudo systemctl disable --now multipathd packagekit snapd.socket snapd >/dev/null 2>&1 || true

sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-pip libgomp1

cd /opt/nse-trader
python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r deploy/requirements_vm.txt

# Systemd service + Mon-Fri 08:30 IST daily timer
sudo tee /etc/systemd/system/nse-trader.service >/dev/null <<'EOF'
[Unit]
Description=NSE 64-bar RL Paper Trader (Safest 4-Way + TabEns_CEM)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/nse-trader
Environment="TRADER_ART_DIR=/opt/nse-trader/deploy/artifacts"
Environment="TRADER_LOG_DIR=/opt/nse-trader/deploy/logs"
Environment="TRADER_INIT_CAP=2000.0"
Environment="AZURE_SELF_DEALLOCATE=1"
Environment="OMP_NUM_THREADS=1"
ExecStart=/opt/nse-trader/.venv/bin/python -m src.deploy.live_paper_trader --mode daemon
Restart=on-failure
RestartSec=30

[Install]
WantedBy=multi-user.target
EOF

sudo tee /etc/systemd/system/nse-trader.timer >/dev/null <<'EOF'
[Unit]
Description=Start NSE Paper Trader Mon-Fri at 08:30 IST

[Timer]
OnCalendar=Mon..Fri *-*-* 08:30:00 Asia/Kolkata
Persistent=false
Unit=nse-trader.service

[Install]
WantedBy=timers.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable nse-trader.service
sudo systemctl enable --now nse-trader.timer
sudo systemctl list-timers nse-trader.timer --no-pager
echo "VM bootstrap complete. Next trigger: Mon-Fri 08:30 IST; exits cleanly at 15:35 IST."
