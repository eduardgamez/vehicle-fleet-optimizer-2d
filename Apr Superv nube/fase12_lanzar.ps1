# Lanza (o REANUDA tras un apagon) la fase 12 (mas DART y mas epocas): tres procesos ocultos que siguen
# vivos aunque se cierre esta ventana. Se puede ejecutar las veces que haga
# falta: lo ya medido no se repite y cada entrenamiento a medias continua desde
# su ultimo guardado.
$d = $PSScriptRoot
$s = Join-Path $d "datos\modelos\fase12"
$py = Join-Path (Split-Path $d -Parent) ".venv\Scripts\python.exe"

$vivos = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like '*dart_barrido.py*' }
if ($vivos) { Write-Host "Ya hay un barrido de DART en marcha."; exit }

New-Item -ItemType Directory -Force $s | Out-Null
$sello = Get-Date -Format "MMdd_HHmmss"
foreach ($i in 0, 1, 2) {
    $a = @("-u", "dart_barrido.py", "--tanda", "12", "--idt", "$i", "--frac-vram", "0.27")
    # Solo el primero libera las reservas que dejo el apagon; los otros dos
    # arrancan cuando ya lo ha hecho.
    if ($i -eq 0) { $a += "--reanudar" }
    Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $d `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $s "log_t${i}_$sello.txt") `
        -RedirectStandardError (Join-Path $s "err_t${i}_$sello.txt")
    if ($i -eq 0) { Start-Sleep -Seconds 40 }
}
Write-Host "Fase 12 lanzada. Resultados: python dart_barrido.py --tanda 12 --resumen"
