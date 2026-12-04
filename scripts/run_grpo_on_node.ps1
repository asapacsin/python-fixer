# Readiness only. Uses SSH for setup, never launches training or creates keys.
param(
    [Parameter(Mandatory=$true)][string]$NodeHost,
    [Parameter(Mandatory=$true)][string]$KeyPath,
    [string]$NodeUser = 'root',
    [string]$Repo = '/.platform/state/python-fixer-grpo-local-prepared'
)
$ErrorActionPreference = 'Stop'
if ($Repo -notmatch '^/[A-Za-z0-9_./-]+$') { throw 'Repo must be an absolute path with simple path characters.' }
ssh -o BatchMode=yes -o ConnectTimeout=15 -i $KeyPath "$NodeUser@$NodeHost" "cd '$Repo' && bash scripts/prepare_grpo_node.sh"
exit $LASTEXITCODE
