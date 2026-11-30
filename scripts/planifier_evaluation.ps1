<#
.SYNOPSIS
    Planifie l'évaluation finale de NightVision Gen avec relance automatique.

.DESCRIPTION
    Crée la tâche "NightVisionGen-Evaluation" qui lance nightvision.cli.evaluate_all :
    - à l'ouverture de session et toutes les 10 minutes (si elle ne tourne pas déjà) : après un
      redémarrage, une mise en veille ou un plantage, l'évaluation repart toute seule ;
    - sur batterie, l'évaluation en cours est arrêtée puis relancée dès le retour du secteur ;
    - les évaluations déjà faites (reports\runs\<nom>.json) sont sautées.
    Quand tout est fait, chaque lancement s'arrête aussitôt ; supprimer alors la tâche.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\planifier_evaluation.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\planifier_evaluation.ps1 -Supprimer
#>
param(
    [int]$IntervalleMinutes = 10,
    [switch]$Supprimer
)

$ErrorActionPreference = "Stop"
$NomTache = "NightVisionGen-Evaluation"
$Projet = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Projet ".venv\Scripts\python.exe"

if ($Supprimer) {
    Unregister-ScheduledTask -TaskName $NomTache -Confirm:$false
    Write-Host "Tâche $NomTache supprimée."
    exit 0
}
if (-not (Test-Path $Python)) {
    throw "Environnement .venv introuvable dans $Projet"
}

$Commande = "`$env:PYTHONIOENCODING='utf-8'; & '$Python' -m nightvision.cli.evaluate_all " +
            "--log 'reports\logs\evaluation_finale.log'"
$Action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -Command `"$Commande`"" -WorkingDirectory $Projet
$Repetition = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $IntervalleMinutes) `
    -RepetitionDuration (New-TimeSpan -Days 365)
$Session = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$Reglages = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -DontStopOnIdleEnd `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)

Register-ScheduledTask -TaskName $NomTache -Action $Action -Trigger @($Repetition, $Session) `
    -Settings $Reglages -Force `
    -Description "NightVision Gen : évaluation finale (test LOL + ExDark), reprise automatique" |
    Out-Null

Write-Host "Tâche $NomTache créée : relance à l'ouverture de session et toutes les $IntervalleMinutes min."
Write-Host "Journal : reports\logs\evaluation_finale.log   Supprimer : ajouter -Supprimer"
