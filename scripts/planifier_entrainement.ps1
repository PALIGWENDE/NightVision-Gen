<#
.SYNOPSIS
    Planifie l'entraînement de NightVision Gen chaque soir (Planificateur de tâches Windows).

.DESCRIPTION
    Crée la tâche "NightVisionGen-Entrainement" qui lance scripts\lancer_entrainement.ps1 tous les
    jours à l'heure de début (23:00 par défaut). L'entraînement sauvegarde puis s'arrête à l'heure de
    fin (07:00 par défaut) et reprend la nuit suivante, jusqu'à ce que A, B et C soient terminés.

    - La tâche réveille le PC s'il est en veille (il faut que les minuteurs de réveil soient
      autorisés dans les options d'alimentation) ; elle ne démarre pas sur batterie.
    - Si le PC était éteint à 23:00, la tâche démarre dès qu'il est rallumé, mais seulement si l'on
      est encore dans la plage début-fin.
    - Elle s'exécute dans la session de l'utilisateur : une fenêtre de console s'ouvre. La fermer
      déclenche une sauvegarde avant l'arrêt.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\planifier_entrainement.ps1 -MaxSteps 30000

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\planifier_entrainement.ps1 -Supprimer
#>
param(
    [string]$Debut = "23:00",
    [string]$Fin = "07:00",
    [int]$MaxSteps = 0,
    [switch]$Supprimer
)

$ErrorActionPreference = "Stop"
$NomTache = "NightVisionGen-Entrainement"
$Projet = Split-Path -Parent $PSScriptRoot
$Lanceur = Join-Path $PSScriptRoot "lancer_entrainement.ps1"

if ($Supprimer) {
    Unregister-ScheduledTask -TaskName $NomTache -Confirm:$false
    Write-Host "Tâche $NomTache supprimée."
    exit 0
}
if (-not (Test-Path (Join-Path $Projet ".venv\Scripts\python.exe"))) {
    throw "Environnement .venv introuvable dans $Projet"
}

$Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$Lanceur`" " +
             "-Debut $Debut -Fin $Fin -MaxSteps $MaxSteps"
$Action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $Arguments `
    -WorkingDirectory $Projet
$Declencheur = New-ScheduledTaskTrigger -Daily -At $Debut
$Reglages = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable `
    -DontStopIfGoingOnBatteries -DontStopOnIdleEnd -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 12)

Register-ScheduledTask -TaskName $NomTache -Action $Action -Trigger $Declencheur `
    -Settings $Reglages -Force `
    -Description "NightVision Gen : entraînement A/B/C de $Debut à $Fin, reprise automatique" |
    Out-Null

Write-Host "Tâche $NomTache créée : chaque jour de $Debut à $Fin."
if ($MaxSteps -gt 0) {
    Write-Host "Pas par variante : $MaxSteps"
} else {
    Write-Host "Pas par variante : valeur des configs (max_steps)"
}
Write-Host "Journaux : reports\logs\   Supprimer : ajouter -Supprimer"
