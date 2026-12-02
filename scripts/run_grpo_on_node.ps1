# Set up SSH to the GPU node with your private key, then run seed-17 GRPO there.
# 1. Paste your private key between the @' and '@ lines below (keep those lines exactly as they are).
# 2. Run:  powershell -ExecutionPolicy Bypass -File scripts\run_grpo_on_node.ps1
# Stops at the first failure; training starts only after tests and --check pass.

$PrivateKey = @'
-----BEGIN OPENSSH PRIVATE KEY-----
PASTE YOUR KEY HERE
-----END OPENSSH PRIVATE KEY-----
'@

$NodeHost = "221.5.60.34"
$NodeUser = "root"
$Repo     = ""   # leave empty: auto-finds an existing python-fixer checkout on the node, else clones to /root/python-fixer
$CpuGuest = ""   # leave empty: auto-finds the CPU sandbox VM's SSH port from the running QEMU on the node

# ---------- local setup: save key, lock permissions, add ssh config entry ----------
$ErrorActionPreference = "Stop"
$sshDir  = Join-Path $HOME ".ssh"
$keyPath = Join-Path $sshDir "grpo_node_key"
New-Item -ItemType Directory -Force $sshDir | Out-Null
[IO.File]::WriteAllText($keyPath, ($PrivateKey.Trim() -replace "`r`n", "`n") + "`n")
icacls $keyPath /inheritance:r | Out-Null
icacls $keyPath /grant:r "$($env:USERNAME):(R)" | Out-Null

$cfgPath = Join-Path $sshDir "config"
if (-not (Test-Path $cfgPath)) { New-Item -ItemType File $cfgPath | Out-Null }
if (-not (Select-String -Path $cfgPath -Pattern "^Host grpo-node$" -Quiet)) {
    Add-Content -Encoding ascii $cfgPath @"

Host grpo-node
    HostName $NodeHost
    User $NodeUser
    IdentityFile $($keyPath -replace '\\','/')
    IdentitiesOnly yes
    ServerAliveInterval 30
"@
}

# ---------- connection test ----------
Write-Host "Testing connection to grpo-node..."
$probe = ssh -o ConnectTimeout=15 grpo-node "echo ok"
if ($probe -ne "ok") { Write-Host "Node did not run a command. Fix node access first."; exit 1 }

# ---------- remote: update, install, sandbox context, tests, preflight, train ----------
$remote = @"
set -euo pipefail
REPO='$Repo'
if [ -z "`$REPO" ]; then
  REPO=`$(find / -maxdepth 5 -type d -name python-fixer -exec test -f {}/scripts/train_grpo.py \; -print 2>/dev/null | head -1 || true)
  [ -n "`$REPO" ] || REPO=/root/python-fixer
fi
echo "checkout: `$REPO"
if [ ! -d "`$REPO/.git" ]; then git clone https://github.com/asapacsin/python-fixer.git "`$REPO"; fi
cd "`$REPO"
GUEST='$CpuGuest'
if [ -z "`$GUEST" ] && ! docker context inspect python-fixer-cpu >/dev/null 2>&1; then
  PORT=`$(ps -eo args | grep -o 'hostfwd=tcp:[0-9.]*:\([0-9]*\)-:22' | head -1 | sed 's/.*:\([0-9]*\)-:22/\1/' || true)
  [ -n "`$PORT" ] || { echo "No CPU sandbox VM found running (no QEMU with SSH forward). Start the VM, or set CpuGuest."; exit 1; }
  GUEST="root@127.0.0.1:`$PORT"
fi
echo "cpu guest: `${GUEST:-existing context}"
git fetch origin && git checkout main && git pull --ff-only origin main
python3 -m pip install -r requirements-train.lock
docker context inspect python-fixer-cpu >/dev/null 2>&1 || docker context create python-fixer-cpu --docker "host=ssh://`$GUEST"
python3 -m unittest discover -s tests -p 'test_grpo*.py' -v
python3 scripts/train_grpo.py --check
nohup python3 scripts/train_grpo.py > grpo-train.log 2>&1 &
echo "TRAINING STARTED, pid `$!  log: `$REPO/grpo-train.log"
"@
ssh grpo-node $remote

# Watch:   ssh grpo-node "tail -f /root/python-fixer/grpo-train.log"
# Result:  /tmp/python-fixer-grpo-seed17-continuation-v2/run-manifest.json
# Resume:  ssh grpo-node "cd /root/python-fixer && nohup python3 scripts/train_grpo.py --resume >> grpo-train.log 2>&1 &"
