#!/bin/bash
#
# setup_vast.sh - rebuild a MIID (SN54) miner on a Vast.ai instance and run it
# as a supervisor service. Safe to re-run: every step skips what is already done.
#
# What it does:
#   1. apt build packages (no apt upgrade, no driver packages)
#   2. miner_env venv: requirements.txt, MIID (editable), requirements-miner.txt
#   3. voice stack (scripts/miner/setup_voice.sh)
#   4. AdaFace repo + pretrained checkpoint
#   5. checks HF_TOKEN (from ${WORKSPACE}/.env) and gated FLUX access, pre-downloads FLUX
#   6. checks the wallet: copies the hotkey from ./hotkeys/ if the wallet lacks it;
#      the coldkey is never created here (only its public half is needed to mine)
#   7. installs + starts supervisor service "miid_miner" (logs: /var/log/portal/miid_miner.log)
#
# Usage (from the repo root, as the normal user with sudo):
#   echo 'HF_TOKEN="hf_..."' >> /workspace/.env      # once
#   bash scripts/miner/setup_vast.sh                  # hotkey_0 on port 8095, mainnet 54
#   MIID_HOTKEY=hotkey_1 MIID_PORT=8096 bash scripts/miner/setup_vast.sh
#   bash scripts/miner/setup_vast.sh --no-start       # install only
#
# Settings (env): MIID_COLDKEY (phantom_coldkey), MIID_HOTKEY (hotkey_0),
#   MIID_PORT (8095; must be an open Vast port, public side = VAST_TCP_PORT_<port>),
#   MIID_NETUID (54), MIID_NETWORK (finney), MIID_CHAIN_ENDPOINT, MIID_SERVICE (miid_miner)

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
WORKSPACE="${WORKSPACE:-/workspace}"
COLDKEY="${MIID_COLDKEY:-phantom_coldkey}"
HOTKEY="${MIID_HOTKEY:-hotkey_0}"
PORT="${MIID_PORT:-8095}"
NETUID="${MIID_NETUID:-54}"
NETWORK="${MIID_NETWORK:-finney}"
ENDPOINT="${MIID_CHAIN_ENDPOINT:-wss://entrypoint-finney.opentensor.ai:443}"
SERVICE="${MIID_SERVICE:-miid_miner}"
RUN_USER="$(id -un)"
RUN_HOME="$HOME"
START=1
[[ "${1:-}" == "--no-start" ]] && START=0

info() { echo -e "\e[34m[INFO]\e[0m $*"; }
ok()   { echo -e "\e[32m[ OK ]\e[0m $*"; }
warn() { echo -e "\e[33m[WARN]\e[0m $*"; }
die()  { echo -e "\e[31m[FAIL]\e[0m $*" >&2; exit 1; }

[[ "$(id -u)" != "0" ]] || die "Run as the normal user (with sudo), not root: the wallet lives in that user's home."
sudo -n true 2>/dev/null || die "Passwordless sudo is required (apt + supervisor)."

# HF_TOKEN etc. from the workspace .env (the same file supervisor services read)
if [[ -f "$WORKSPACE/.env" ]]; then set -a; . "$WORKSPACE/.env"; set +a; fi

# ---------------------------------------------------------------- 1. apt
info "System packages..."
sudo apt-get update -q >/dev/null || warn "apt-get update had errors; continuing"
sudo apt-get install -y -q python3-venv python3-dev build-essential cmake git curl jq >/dev/null
ok "System packages"

# ---------------------------------------------------------------- 2. venv + python deps
PY="$REPO/miner_env/bin/python"
[[ -x "$PY" ]] || python3 -m venv miner_env
export VIRTUAL_ENV="$REPO/miner_env" PATH="$REPO/miner_env/bin:$PATH"
if command -v uv >/dev/null; then PIP=(uv pip); else PIP=("$PY" -m pip); fi

if "$PY" -c "import torch, diffusers, bittensor, MIID" 2>/dev/null; then
    ok "Python packages already installed"
else
    info "Python packages (several minutes)..."
    "${PIP[@]}" install --upgrade pip "setuptools>=68,<82" wheel
    "${PIP[@]}" install -r requirements.txt
    "${PIP[@]}" install -e . || "${PIP[@]}" install -e . --no-build-isolation
    "${PIP[@]}" install -r requirements-miner.txt
fi
# The default PyPI torch must have kernels for this GPU (Blackwell needs CUDA >= 12.8 builds)
"$PY" -W ignore -c "import torch; assert torch.cuda.is_available(); (torch.ones(2, device='cuda') * 2).sum().item()" \
    || die "torch cannot run on this GPU. Check: vast-capabilities | jq .hardware.gpu.cuda"
"$PY" -W ignore -c "from bittensor import timelock" || warn "bittensor.timelock missing: images would ship unencrypted"
btcli --version >/dev/null 2>&1 || warn "btcli does not start (see the scalecodec/cyscale notes in scripts/miner/setup.sh)"
ok "Python env: $("$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda)')"

# ---------------------------------------------------------------- 3. voice
if "$PY" -W ignore -c "import chatterbox.mtl_tts, speechbrain.inference.speaker" 2>/dev/null; then
    ok "Voice stack already installed"
else
    info "Voice stack..."
    bash scripts/miner/setup_voice.sh
fi

# ---------------------------------------------------------------- 4. AdaFace
ADA=MIID/miner/AdaFace
CKPT=$ADA/pretrained/adaface_ir50_ms1mv2.ckpt
[[ -d $ADA ]] || git clone -q https://github.com/mk-minchul/AdaFace.git "$ADA"
if [[ ! -s $CKPT ]]; then
    info "AdaFace checkpoint (700 MB)..."
    mkdir -p "$ADA/pretrained"
    "$REPO/miner_env/bin/gdown" -q 1eUaSHG4pGlIZK7hBkqjyp2fc2epKoBvI -O "$CKPT" \
        || die "AdaFace download failed. Get it from https://drive.google.com/file/d/1eUaSHG4pGlIZK7hBkqjyp2fc2epKoBvI and place it at $CKPT"
fi
ok "AdaFace"

# ---------------------------------------------------------------- 5. HF token + FLUX
[[ -n "${HF_TOKEN:-}" ]] || die "HF_TOKEN not set. Add it:  echo 'HF_TOKEN=\"hf_...\"' >> $WORKSPACE/.env"
"$PY" -W ignore - <<'EOF' || die "HF token cannot read the gated FLUX models: accept their licenses on huggingface.co"
from huggingface_hub import hf_hub_download
for m in ("black-forest-labs/FLUX.2-klein-4B", "black-forest-labs/FLUX.1-Kontext-dev"):
    hf_hub_download(m, "model_index.json")
EOF
info "FLUX weights (~15 GB on first run)..."
FLUX_DEVICE=cuda "$PY" -W ignore -m MIID.miner.downloading_model >/dev/null 2>&1 \
    || warn "FLUX pre-download failed; the miner will download it on first start"
ok "Hugging Face models"

# ---------------------------------------------------------------- 6. wallet
WDIR="$RUN_HOME/.bittensor/wallets/$COLDKEY"
mkdir -p "$WDIR/hotkeys"
if [[ ! -f "$WDIR/hotkeys/$HOTKEY" && -f "hotkeys/$HOTKEY" ]]; then
    info "Copying $HOTKEY from ./hotkeys/ into wallet $COLDKEY"
    cp -n "hotkeys/$HOTKEY" "hotkeys/${HOTKEY}pub.txt" "$WDIR/hotkeys/" 2>/dev/null || true
    chmod 600 "$WDIR/hotkeys/"*
fi
[[ -f "$WDIR/hotkeys/$HOTKEY" ]] || die "No hotkey $COLDKEY/$HOTKEY. Restore it: btcli wallet regen-hotkey --wallet.name $COLDKEY --wallet.hotkey $HOTKEY"
if [[ ! -f "$WDIR/coldkeypub.txt" ]]; then
    die "No $WDIR/coldkeypub.txt. Mining only needs the coldkey's PUBLIC half:
       $REPO/miner_env/bin/btcli wallet regen-coldkeypub --wallet.name $COLDKEY --ss58 <your coldkey ss58 address>
     then re-run this script."
fi
"$PY" -W ignore - "$COLDKEY" "$HOTKEY" "$NETWORK" "$NETUID" <<'EOF' || warn "Could not confirm the registration on chain"
import sys, bittensor as bt
from bittensor_wallet import Wallet
ck, hk, net, uid = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
w = Wallet(name=ck, hotkey=hk)
m = bt.Subtensor(network=net).metagraph(uid)
a = w.hotkey.ss58_address
if a not in m.hotkeys:
    print(f"\033[33m[WARN]\033[0m {hk} ({a[:8]}…) is NOT registered on netuid {uid}: register it before it can earn")
else:
    u = m.hotkeys.index(a); ax = m.axons[u]
    print(f"\033[32m[ OK ]\033[0m {hk} is UID {u} on netuid {uid}; chain currently points at {ax.ip}:{ax.port}")
    if m.coldkeys[u] != w.coldkeypub.ss58_address:
        print("\033[31m[WARN]\033[0m that UID's owner coldkey differs from this wallet's coldkeypub")
EOF

# ---------------------------------------------------------------- 7. supervisor service
PUB_VAR="VAST_TCP_PORT_${PORT}"
[[ -n "${!PUB_VAR:-}" ]] || die "Port $PORT is not an open Vast port. Free ones: vast-capabilities | jq '.instance.open_ports[]|select(.in_use==false)'"
[[ -n "${PUBLIC_IPADDR:-}" ]] || die "PUBLIC_IPADDR is empty"

TMP="$(mktemp -d)"
cat > "$TMP/run.sh" <<EOF
#!/bin/bash
# Generated by scripts/miner/setup_vast.sh: $HOTKEY on :$PORT (netuid $NETUID)
utils=/opt/supervisor-scripts/utils
. "\${utils}/logging.sh"
. "\${utils}/environment.sh"          # /etc/environment + \${WORKSPACE}/.env (HF_TOKEN)
export HOME=$RUN_HOME
cd $REPO
export FLUX_DEVICE="\${FLUX_DEVICE:-cuda}" MIID_ARCHIVE_IMAGES="\${MIID_ARCHIVE_IMAGES:-1}" \\
       MIID_OFFLOAD_MODE="\${MIID_OFFLOAD_MODE:-mapped}" MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false \\
       PYTORCH_CUDA_ALLOC_CONF="\${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" PYTHONUNBUFFERED=1
exec $REPO/miner_env/bin/python neurons/miner.py \\
    --netuid $NETUID --subtensor.network $NETWORK --subtensor.chain_endpoint $ENDPOINT \\
    --wallet.name $COLDKEY --wallet.hotkey $HOTKEY \\
    --axon.port $PORT --axon.ip 0.0.0.0 \\
    --axon.external_ip "\$PUBLIC_IPADDR" --axon.external_port "\${$PUB_VAR:-$PORT}" \\
    --logging.debug 2>&1
EOF
# stdout -> /dev/stdout: logging.sh tees into /var/log/portal/$SERVICE.log. Do not point
# stdout_logfile into /var/log/portal directly: it is a sticky dir, and root cannot open
# a log file there owned by another user (supervisor fails with EACCES).
cat > "$TMP/svc.conf" <<EOF
[program:$SERVICE]
environment=PROC_NAME="%(program_name)s",HOME="$RUN_HOME",USER="$RUN_USER"
command=/opt/supervisor-scripts/$SERVICE.sh
user=$RUN_USER
directory=$REPO
autostart=true
autorestart=true
startsecs=30
stopwaitsecs=60
stdout_logfile=/dev/stdout
stdout_logfile_maxbytes=0
redirect_stderr=true
EOF
sudo install -m 755 "$TMP/run.sh" "/opt/supervisor-scripts/$SERVICE.sh"
sudo install -m 644 "$TMP/svc.conf" "/etc/supervisor/conf.d/$SERVICE.conf"
rm -rf "$TMP"
ok "Service files: /etc/supervisor/conf.d/$SERVICE.conf"

if [[ $START -eq 0 ]]; then
    sudo sed -i 's/^autostart=true/autostart=false/' "/etc/supervisor/conf.d/$SERVICE.conf"
    sudo supervisorctl reread >/dev/null && sudo supervisorctl update >/dev/null
    ok "Installed, not started (--no-start). Start with: sudo supervisorctl start $SERVICE"
    exit 0
fi

sudo supervisorctl reread >/dev/null
sudo supervisorctl update >/dev/null
sudo supervisorctl restart "$SERVICE" >/dev/null
info "Waiting for the miner to come up..."
LOG=/var/log/portal/$SERVICE.log
for _ in $(seq 1 24); do
    sleep 5
    grep -aqE 'Axon already served|Serving axon with' "$LOG" 2>/dev/null && break
done
sudo supervisorctl status "$SERVICE"
sed 's/\x1b\[[0-9;]*m//g' "$LOG" 2>/dev/null | grep -aE 'Phase 4 image generation|Response budgets|Voice challenge|Axon already served|Serving axon with|Traceback' | tail -6
echo
ok "Miner: $HOTKEY on netuid $NETUID at $PUBLIC_IPADDR:${!PUB_VAR}"
echo "   logs:    tail -f $LOG"
echo "   control: sudo supervisorctl {status|restart|stop} $SERVICE"
echo "   Make sure no other machine is running $HOTKEY at the same time."
