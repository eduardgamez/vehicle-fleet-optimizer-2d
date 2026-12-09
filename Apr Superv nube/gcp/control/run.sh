#!/bin/bash
# Lanzador de tandas de generación. Lo dispara Cloud Scheduler a través de un
# Cloud Run Job. TODO corre en GCP: no depende del PC del usuario.
#
# Tope POR DINERO: se mide el consumo REAL de vCPU-hora del proyecto en Cloud
# Monitoring (compute.googleapis.com/instance/cpu/reserved_cores) y se valora
# con el precio de catálogo del spot C4 en Madrid. Es una cifra ABSOLUTA del
# mes en curso, no un acumulador por deltas.
#
# El acumulador por deltas anterior (runDuration del job × 2 VMs, sumado cada
# hora) contabilizaba solo el 57 % del gasto real — verificado el 2026-07-30:
# decía 56,24 € cuando el cargo real fue de 100 €. Tenía tres agujeros:
#   1. filtraba por '^gen-c4-', así que los jobs 'smoke-'/'tdr-val-' no
#      sumaban NADA pese a gastar VMs iguales;
#   2. si un job moría y otro arrancaba entre dos ticks horarios, el tramo
#      final del viejo se perdía entero (DELTA pasaba a ser el del nuevo);
#   3. runDuration es el reloj de pared del JOB, no las VM-hora: los
#      reintentos (maxRetryCount) levantan VMs nuevas que no aparecían ahí.
# Medir el consumo real de una vez elimina los tres de golpe.
set -euo pipefail
B="gs://flota-opt-893379-tdr"
R="europe-southwest1"
PROY="flota-opt-893379"

# Precio de catálogo, spot C4 en Madrid (europe-southwest1), EUR.
# Verificado contra la Cloud Billing Catalog API el 2026-07-30.
P_CORE=0.010617        # EUR por vCPU-hora
P_RAM=0.001206         # EUR por GiB-hora
GIB_CORE=4             # c4-standard = 4 GiB por vCPU (¡cambiar si cambia el tipo!)

# Gasto CONGELADO anterior a $INI, en euros. Existe porque el precio depende del
# tipo de máquina: hasta el 2026-08-01 17:00Z se usó c4-highcpu-32 (2 GiB por
# vCPU) y a partir de ahí c4-standard-32 (4 GiB), para que las búsquedas duras
# no agoten la memoria. Sin congelar, al cambiar GIB_CORE se revaloraban también
# las horas viejas y el gasto saltaba de 147,59 € a 178,37 € de golpe, que es
# falso. De paso resuelve la caducidad de la métrica: Monitoring solo guarda
# ~6 semanas, así que el tramo viejo hay que tenerlo en una constante igualmente.
BASE_EUR=147.59

BUDGET="$(gcloud storage cat "$B/control/budget_eur.txt" 2>/dev/null || echo 0)"

# ---- gasto real del mes: vCPU-hora consumidas × precio ---------------------
# Fecha FIJA de arranque del proyecto, no el principio del mes en curso: el
# presupuesto es un tope TOTAL para la generación, no una asignación mensual.
# Con el mes en curso, el 1 de agosto el contador se puso a cero y los ~130 €
# de julio dejaron de contar, con lo que los 250 € se habrían convertido en
# 250 € AL MES.
# OJO: Cloud Monitoring guarda esta métrica ~6 semanas. Pasado ese plazo el
# tramo más viejo desaparece y el gasto empezaría a salir corto; si el proyecto
# se alarga, hay que congelar el acumulado en un fichero y sumar desde ahí.
INI="2026-08-01T17:00:00Z"   # desde el cambio de máquina; lo anterior va en BASE_EUR
FIN="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
TOK="$(gcloud auth print-access-token)"
URL="https://monitoring.googleapis.com/v3/projects/$PROY/timeSeries"
CORES=0
PAGE=""
# Se pagina: con alineación horaria un mes son ~720 puntos por serie y la API
# los trocea. Sin recorrer las páginas, el gasto saldría corto otra vez.
for _ in $(seq 1 50); do
  RESP="$(curl -s -H "Authorization: Bearer $TOK" -G "$URL" \
    --data-urlencode 'filter=metric.type="compute.googleapis.com/instance/cpu/reserved_cores"' \
    --data-urlencode "interval.startTime=$INI" \
    --data-urlencode "interval.endTime=$FIN" \
    --data-urlencode 'aggregation.alignmentPeriod=3600s' \
    --data-urlencode 'aggregation.perSeriesAligner=ALIGN_MEAN' \
    --data-urlencode 'aggregation.crossSeriesReducer=REDUCE_SUM' \
    ${PAGE:+--data-urlencode "pageToken=$PAGE"})"
  # '|| true' en los dos: con 'set -e' + 'pipefail', un grep sin resultados
  # (última página, o respuesta vacía) tumbaba el lanzador entero en silencio.
  SUB="$(printf '%s' "$RESP" | grep -o '"doubleValue":[^,}]*' | sed 's/.*://' \
         | tr -d '" ' | awk '{s+=$1} END{printf "%.4f", s+0}' || true)"
  CORES="$(awk "BEGIN{printf \"%.4f\", $CORES + ${SUB:-0}}")"
  PAGE="$(printf '%s' "$RESP" | grep -o '"nextPageToken": *"[^"]*"' \
          | sed 's/.*: *"//;s/"$//' | head -1 || true)"
  [ -z "$PAGE" ] && break
done

SPENT="$(awk "BEGIN{printf \"%.2f\", $BASE_EUR + $CORES*($P_CORE + $GIB_CORE*$P_RAM)}")"
printf '%s' "$SPENT" | gcloud storage cp - "$B/control/spent_eur.txt" 2>/dev/null
printf '%s' "$CORES" | gcloud storage cp - "$B/control/core_horas.txt" 2>/dev/null

echo "[lanzador] presupuesto=EUR $BUDGET · gastado(total, real)=EUR $SPENT ($CORES vCPU-h)"

# Solo cuenta compute. Storage/Logging/Build van aparte, pero son calderilla
# frente a las VMs (≈2 € sobre 100 € el 2026-07-30).
if awk "BEGIN{exit !($SPENT >= $BUDGET)}"; then
  echo "[lanzador] presupuesto de EUR $BUDGET alcanzado. No lanzo."
  exit 0
fi

ACTIVO="$(gcloud batch jobs list --location="$R" \
  --filter='status.state=QUEUED OR status.state=SCHEDULED OR status.state=RUNNING' \
  --format='value(name.basename())' 2>/dev/null | head -1 || true)"

if [ -n "$ACTIVO" ]; then
  echo "[lanzador] ya hay una tanda activa ($ACTIVO). No lanzo."
  exit 0
fi

gcloud storage cp "$B/control/job_gen.json" /tmp/job.json
NAME="gen-c4-$(date +%s)"
echo "[lanzador] enviando tanda $NAME ..."
gcloud batch jobs submit "$NAME" --location="$R" --config /tmp/job.json
printf '%s' "$NAME" | gcloud storage cp - "$B/control/last_job.txt" 2>/dev/null
echo "[lanzador] $NAME enviada."
