# Lanza (o REANUDA tras un apagon) la fase 12 (mas DART y mas epocas): un proceso oculto que sigue
# vivo aunque se cierre esta ventana. Se puede ejecutar las veces que haga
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
# De uno en uno: medido, un entrenamiento solo da 96 pasos/s y tres a la vez
# suman 78, porque se turnan la grafica. Los datos caben de sobra.
$a = @("-u", "dart_barrido.py", "--tanda", "12", "--idt", "0", "--frac-vram", "0.9", "--reanudar")
Start-Process -FilePath $py -ArgumentList $a -WorkingDirectory $d `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $s "log_t0_$sello.txt") `
    -RedirectStandardError (Join-Path $s "err_t0_$sello.txt")
Write-Host "Fase 12 lanzada. Resultados: python dart_barrido.py --tanda 12 --resumen"
