# Guía de integración — Churn Decision Engine → ChurnControl

Cómo consumir el modelo de churn desde la plataforma de agentes. Todo es HTTP + JSON; no
necesitas saber nada de ML. Contacto: **Mark** (predicción).

---

## 1. Arrancar el servicio

```bash
pip install -r requirements.txt
python -m src.generate_data && python -m src.features && python -m src.train
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
- Swagger interactivo (probar en vivo): **`http://localhost:8000/docs`**
- OpenAPI JSON (para generar cliente): `http://localhost:8000/openapi.json`

> **Cold start:** el primer llamado a `/decide` o `/portfolio` entrena y calibra el modelo
> (~15-20 s) y luego queda cacheado en memoria. **Recomendado:** hacer un `/decide` "dummy"
> al levantar el servicio para precargar. `/health` NO carga el modelo.

> **CORS:** si el frontend llama directo desde el navegador, hay que habilitar CORS (hoy no
> está). Ver §6.

---

## 2. Endpoints (resumen)

| Método | Ruta | Para qué | Powers en ChurnControl |
|---|---|---|---|
| `POST` | **`/decide`** | Decisión completa de UNA cuenta | Ficha de cuenta, badge de riesgo, waterfall, acción |
| `POST` | **`/portfolio`** | Agregados de MUCHAS cuentas | Risk Radar, MRR at risk, Gross churn, cola de acciones |
| `POST` | `/predict` | Score simple de una cuenta (legacy) | Columna Churn Risk (mínimo) |
| `GET` | `/health` | Liveness check | Monitoreo |

---

## 3. `POST /decide` — decisión de una cuenta

**Request** (todos los campos son opcionales; los que falten valen 0):

```json
{
  "account_id": 101,
  "days_since_last_activity": 60,
  "attainment_current": 0.1,
  "attainment_vs_best": 0.1,
  "ticket_sentiment_avg": -0.9,
  "sentinel_alert_level_numeric": 3,
  "echo_causa_codigo": 1,
  "mrr_usd": 999.0
}
```

**Response:**

```json
{
  "risk_score": 0.4797,
  "p_hat_calibrated": 0.1835,
  "top_reasons": ["attainment_vs_best", "ticket_sentiment_avg", "credits_pct_of_baseline_7d"],
  "drivers": [
    {"feature": "attainment_vs_best", "shap": 3.38, "value": 0.1},
    {"feature": "ticket_sentiment_avg", "shap": 0.62, "value": -0.9},
    {"feature": "credits_pct_of_baseline_7d", "shap": 0.39, "value": 0.0}
  ],
  "cause_action": "PREVENTION: reactivación de uso — mostrar quick-win y agendar sesión de valor.",
  "expected_mrr_saved": 64.16
}
```

| Campo | Tipo | Qué es | Úsalo para |
|---|---|---|---|
| `p_hat_calibrated` | float 0-1 | **Probabilidad real** de churn a 30 días | **La columna Churn Risk, umbrales de alerta** |
| `risk_score` | float 0-1 | Ranking crudo (no calibrado) | Ordenar (usa `p_hat_calibrated` si necesitas un %) |
| `top_reasons` | string[] (≤3) | Features que más suben el riesgo de esta cuenta | Chips de "por qué" |
| `drivers` | obj[] (≤3) | `{feature, shap, value}` — contribución + valor | **Waterfall SHAP en la ficha** |
| `cause_action` | string | Acción recomendada según la causa | Sugerencia a PREVENTION/RETENTION |
| `expected_mrr_saved` | float | `p̂ × MRR × 0.35` (prob. de retener) | **Priorizar por valor** |

**Tiers de riesgo** (derívalos de `p_hat_calibrated`): `crítica ≥ 0.40` · `alta 0.20–0.40` ·
`media 0.08–0.20` · `sana < 0.08`.

---

## 4. `POST /portfolio` — agregados de la cartera

Un solo llamado con la lista de cuentas → los números que pintan casi todo el Control Report.

**Request:**

```json
{ "accounts": [
    {"account_id": 101, "days_since_last_activity": 60, "attainment_vs_best": 0.1,
     "ticket_sentiment_avg": -0.9, "mrr_usd": 999.0, "echo_causa_codigo": 1},
    {"account_id": 102, "attainment_current": 1.1, "attainment_vs_best": 1.0,
     "ticket_sentiment_avg": 0.8, "mrr_usd": 49.0, "echo_causa_codigo": 4}
] }
```

**Response:**

```json
{
  "n": 2,
  "mrr_at_risk": 245.15,
  "churn_forecast": {"expected_rate": 0.136, "expected_count": 0.272, "ci_low": 0.0, "ci_high": 1.17},
  "accounts_by_tier": {"critica": 0, "alta": 1, "media": 0, "sana": 1},
  "cause_mix": {"1": 1},
  "top_actions": [
    {"account_id": 101, "expected_mrr_saved": 85.32, "tier": "alta", "action": "PREVENTION: …"},
    {"account_id": 102, "expected_mrr_saved": 0.48, "tier": "sana", "action": "PREVENTION: …"}
  ]
}
```

| Campo | Tipo | Qué es | Powers |
|---|---|---|---|
| `mrr_at_risk` | float | Σ (p̂ × MRR) de la cartera | **KPI "MRR at risk"** |
| `churn_forecast.expected_rate` | float 0-1 | Tasa de churn esperada | **Gross churn %** |
| `churn_forecast.expected_count` | float | Nº esperado de cancelaciones | Trayectoria a la meta |
| `churn_forecast.ci_low/ci_high` | float | Banda de confianza (95%) | Banda del forecast |
| `accounts_by_tier` | obj | Conteo por tier (critica/alta/media/sana) | **Risk Radar** |
| `cause_mix` | obj `{código: count}` | Distribución de causa entre cuentas en riesgo | Churn causes (ver nota ⚠️) |
| `top_actions` | obj[] | Top-10 por MRR salvado: `{account_id, expected_mrr_saved, tier, action}` | **Cola de intervención** |

> ⚠️ **`cause_mix`** hoy sale ~uniforme (la causa es sintética-aleatoria). Es un placeholder
> del futuro **CAUSE CLASSIFIER** (modelo de causa, fase 2). No lo destaques todavía.

---

## 5. Catálogo de campos de entrada (features)

El modelo usa **17 features conductuales**. Manda las que tengas; el resto → 0. `account_id`
y `mrr_usd` son metadatos (no features del modelo). Campos extra que no estén en la lista se
ignoran sin error.

| Campo | Tipo | Rango | Significado |
|---|---|---|---|
| `account_id` | int | — | identificador (se devuelve en `top_actions`) |
| `mrr_usd` | float | >0 | MRR de la cuenta (para `expected_mrr_saved`; default 199) |
| `days_since_last_activity` | int | ≥0 | días desde la última actividad |
| `credits_pct_of_baseline_7d` | float | ≥0 | consumo de la semana / baseline (1.0 = normal) |
| `weeks_below_20pct_baseline` | int | ≥0 | semanas seguidas consumiendo <20% del baseline |
| `credits_trend_slope` | float | neg/pos | pendiente de consumo (últimas 4 sem; negativo = cayendo) |
| `consecutive_zero_days` | int | ≥0 | racha de días sin consumo |
| `attainment_current` | float | ≥0 | outcomes reales / objetivo (1.0 = cumple KPI) |
| `weeks_no_cumple_consecutive` | int | ≥0 | semanas seguidas con attainment <0.5 |
| `attainment_vs_best` | float | 0-1+ | attainment actual / mejor histórico |
| `sentinel_alert_level_numeric` | int | 0-3 | nivel de alerta (0=none … 3=crítica) |
| `guardian_messages_unanswered` | int | ≥0 | mensajes de PREVENTION sin respuesta |
| `ticket_sentiment_avg` | float | -1 a 1 | sentimiento promedio en soporte |
| `tickets_unresolved_14d` | int | ≥0 | tickets abiertos >14 días |
| `connection_rate_delta_wow` | float | neg/pos | cambio en tasa de conexión semana vs semana |
| `plan_price_usd` | float | >0 | precio del plan |
| `payment_failures_90d` | int | ≥0 | fallos de cobro en 90 días |
| `echo_causa_codigo` | int | 1-8 | causa (1=Lack of Use, 2=Cost/Outcomes, 3=Precio, 4=Support, 5=Competidor, 6=Producto, 7=Cambio Interno, 8=No Declarada) |
| `lifecycle_phase` | int | 0-2 | 0=Onboarding, 1=Ramp, 2=Established |

> **Nota:** `cancel_at_period_end` NO es una feature (se excluye a propósito: confirma, no
> predice). Si la mandas, se ignora.

---

## 6. Notas de operación

- **CORS** (si el frontend llama directo desde el navegador): agregar a `src/api.py`:
  ```python
  from fastapi.middleware.cors import CORSMiddleware
  app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
  ```
- **Warmup:** al arrancar, hacer un `POST /decide` con un body mínimo para pagar el cold start
  antes del primer usuario.
- **Batch grande:** `/portfolio` acepta miles de cuentas en un request; para toda la cartera
  (1.750 cuentas) tarda unos segundos. Si necesitas tiempo real por cuenta, usa `/decide`.
- **Datos reales:** hoy el modelo entrena sobre datos sintéticos al importar. Para producción,
  reemplazar `generate_panel()` por el loader de datos reales y reentrenar (el resto no cambia).
- **Versionado:** API v1. Cambios incompatibles → nueva ruta (`/v2/...`).

---

## 7. Ejemplos rápidos (curl)

```bash
# Decisión de una cuenta
curl -X POST http://localhost:8000/decide -H "Content-Type: application/json" \
  -d '{"account_id":101,"days_since_last_activity":60,"attainment_vs_best":0.1,"ticket_sentiment_avg":-0.9,"mrr_usd":999,"echo_causa_codigo":1}'

# Agregados de cartera
curl -X POST http://localhost:8000/portfolio -H "Content-Type: application/json" \
  -d '{"accounts":[{"account_id":101,"days_since_last_activity":60,"mrr_usd":999},{"account_id":102,"attainment_vs_best":1.0,"mrr_usd":49}]}'
```

Dudas → Mark. El repo tiene el código, tests y notebooks: los campos viven en `src/config.py`
(`MVP_FEATURES`) y los endpoints en `src/api.py`.
