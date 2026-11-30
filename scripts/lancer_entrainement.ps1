<#
.SYNOPSIS
    Lance l'entraînement nocturne de NightVision Gen (appelé par la tâche planifiée).

.DESCRIPTION
    Enchaîne A, B puis C avec reprise automatique (nightvision.cli.train_all) jusqu'à l'heure de
    fin, puis sauvegarde et s'arrête. Hors de la plage horaire (PC allumé en journée après un
    démarrage manqué), le script ne fait rien. Le journal est écrit dans reports\logs\.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\lancer_entrainement.ps1 -MaxSteps 30000
#>
param(
    [string]$Debut = "23:00",
    [string]$Fin = "07:00",
    [int]$MaxSteps = 0
)

$Projet = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Projet ".venv\Scripts\python.exe"
Set-Location $Projet

$t = (Get-Date).TimeOfDay
$d = [TimeSpan]::Parse($Debut)
$f = [TimeSpan]::Parse($Fin)
if ($d -gt $f) {
    $dansPlage = ($t -ge $d) -or ($t -lt $f)    # plage qui passe minuit (23:00 -> 07:00)
} else {
    $dansPlage = ($t -ge $d) -and ($t -lt $f)
}
if (-not $dansPlage) {
    Write-Host "Hors de la plage $Debut-$Fin : rien à faire."
    exit 0
}

$Journal = Join-Path $Projet ("reports\logs\entrainement_{0:yyyy-MM-dd_HHmm}.log" -f (Get-Date))
$Arguments = @("-m", "nightvision.cli.train_all", "--stop-at", $Fin, "--log", $Journal)
if ($MaxSteps -gt 0) {
    $Arguments += @("--max-steps", "$MaxSteps")
}
$env:PYTHONIOENCODING = "utf-8"
$Host.UI.RawUI.WindowTitle = "NightVision Gen - entrainement (fermer = sauvegarde puis arret)"
& $Python @Arguments
exit $LASTEXITCODE
