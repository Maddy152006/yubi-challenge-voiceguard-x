# Run after committing reviewed code and docs. Does not commit or push.
$ErrorActionPreference = 'Stop'
$sha = (git rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $sha -notmatch '^[0-9a-f]{40}$') { throw 'Invalid checkpoint SHA' }
$p = (Resolve-Path SUBMISSION.md).Path
$txt = [IO.File]::ReadAllText($p)
if (-not $txt.Contains('[CODE_CHECKPOINT_SHA]')) { throw 'Checkpoint placeholder absent' }
$txt = $txt.Replace('[CODE_CHECKPOINT_SHA]', $sha)
if (($txt.Trim() -split '\s+').Count -gt 800) { throw 'Report exceeds 800 words' }
[IO.File]::WriteAllText($p, $txt, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "Report checkpoint: $sha. Commit this metadata-only change separately; submit final remote SHA."
