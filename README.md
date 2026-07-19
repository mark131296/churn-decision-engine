# Churn Decision Engine — ChurnControl

El **cerebro predictivo** de ChurnControl: convierte señales de comportamiento de una cuenta
en una **decisión con valor económico** — no solo *quién* va a cancelar, sino *cuándo*, *por qué*,
*qué hacer* y *cuánto MRR* está en juego. Calibrado y validado en datos sintéticos **y reales**.

> OpenAI Build Week · pieza de análisis y predicción (Mark). Se integra con la plataforma de
> agentes ChurnControl vía una API HTTP.

## Demo y presentación

- 📊 **Dashboard analítico** — priorización por MRR, calibración, lift vs baseline, survival, Telco:
  [ver online](https://claude.ai/code/artifact/691bd00b-f072-4643-b5d6-cf001f38e21e) · [`docs/churn-analytics-dashboard.html`](docs/churn-analytics-dashboard.html)
- 🎯 **Deck (pitch)**:
  [ver online](https://claude.ai/code/artifact/5b1d0e30-8982-4d90-8ca5-d1058b1d0ea0) · [`docs/churn-team-pitch.html`](docs/churn-team-pitch.html)
- 📉 **Explicación detallada** (conceptos + método):
  [ver online](https://claude.ai/code/artifact/694bbc71-da5c-4c77-a9c2-ea0ae04caa17) · [`docs/churn-solution-explainer.html`](docs/churn-solution-explainer.html)
- 📐 **Estructura de datos de referencia**: [`docs/estructura-datos-churn-prediction.md`](docs/estructura-datos-churn-prediction.md)

> Los `.html` son self-contained — clónalos y ábrelos en el navegador. Los links "online" son
> artefactos de Claude; requieren que el autor los comparta públicamente.

## Resultados

| Métrica | Sintético (estructura ChurnControl) | IBM Telco (real) |
|---|---|---|
| **Precision@50** | **0.82** | 0.80 |
| PR-AUC | 0.48 | 0.62 |
| C-index (survival) | 0.64 | 0.90 |
| churn base | 5.2% | 26.5% |

- **Baseline explícito:** la regla "ordenar por días sin actividad" da Precision@50 = **0.32**;
  la mejor regla de 1 feature, **0.72**. El modelo, combinando 17 señales, llega a **0.82** → *lift real*.
- **Calibración:** Brier **0.035** — el `p̂` es una probabilidad real ("cuando dice 70%, es 70%"), no solo ranking.
- **MRR esperado salvado @50:** ~**$13.7k/ciclo** (prioriza por plata, no por riesgo crudo).
- 38 tests · pipeline reproducible (semilla fija).

## Integración — API de decisión (para ChurnControl)

```bash
pip install -r requirements.txt
python -m src.generate_data && python -m src.features && python -m src.train
uvicorn src.api:app --reload --port 8000       # Swagger: http://localhost:8000/docs
```

**Endpoint principal — `POST /decide`** (el objeto de decisión completo):

```bash
curl -X POST http://localhost:8000/decide -H "Content-Type: application/json" \
  -d '{"days_since_last_activity": 60, "attainment_current": 0.1, "attainment_vs_best": 0.1,
       "ticket_sentiment_avg": -0.9, "echo_causa_codigo": 1, "mrr_usd": 999.0}'
```
```json
{
  "risk_score": 0.40,
  "p_hat_calibrated": 0.24,
  "top_reasons": ["attainment_vs_best", "ticket_sentiment_avg", "credits_pct_of_baseline_7d"],
  "drivers": [{"feature": "...", "shap": 0.3, "value": 0.1}],
  "cause_action": "PREVENTION: reactivación de uso — mostrar quick-win y agendar sesión de valor.",
  "expected_mrr_saved": 85.32
}
```

- `p_hat_calibrated` → alimenta la columna **Churn Risk** de ChurnControl (probabilidad real 0-1).
- `expected_mrr_saved` → se enchufa al **"MRR at risk"** (priorización por valor).
- `cause_action` → sugerencia para **PREVENTION / RETENTION**.
- `drivers` → explicación **por cuenta** (contribuciones SHAP de LightGBM).
- Campos esperados en `src/config.py` → `MVP_FEATURES` (17, todas conductuales). Campos faltantes → 0.

`POST /predict` (score simple `{risk_score, top_reasons}`) y `GET /health` siguen disponibles.

## Arquitectura

```
generate_data → features → train (LightGBM)  ┐
                                             ├→ predict.decide → API /decide
                          survival (Cox) ────┤
                          calibration ───────┤
                          economics (MRR) ───┤
                          explain (SHAP) ────┘
              evaluate (walk-forward)   telco (datos reales)   export_metrics → dashboard
```

| Módulo | Responsabilidad |
|---|---|
| `generate_data.py` | Panel sintético (salud latente + dormancy + cold-start + MRR por tier) |
| `features.py` | 17 features conductuales + label 30d **anti-leakage** |
| `train.py` | LightGBM, split **por cuenta** (GroupShuffleSplit) |
| `survival.py` | Cox PH (lifelines) — días-hasta-churn, landmark, censoring |
| `calibration.py` | Calibración isotónica + reliability + Brier |
| `economics.py` | **Expected MRR saved** + priorización por valor |
| `explain.py` | SHAP por cuenta + mapa causa→acción |
| `evaluate.py` | Validación walk-forward + reporte consolidado |
| `telco.py` | Mismo pipeline sobre IBM Telco (datos reales) |
| `predict.py` / `api.py` | `decide()` + FastAPI (`/decide`, `/predict`, `/health`) |
| `export_metrics.py` | `data/dashboard_metrics.json` para el dashboard |

Notebooks de demo: `notebooks/churn_analysis.ipynb`, `notebooks/survival_analysis.ipynb`.

## Decisiones de diseño (rigor)

- **`cancel_at_period_end` excluido a propósito** — es confirmatoria (el cliente ya avisó), no
  predictiva. Incluirla infla el número con una casi-etiqueta; el modelo usa solo señales conductuales.
- **Sin data leakage** (verificado en revisión): la etiqueta mira solo hacia adelante (30d), split por cuenta.
- **Diseñado para escalar:** subconjunto de las columnas de `docs/estructura-datos-churn-prediction.md`
  con los mismos nombres. Escalar = agregar columnas, no reescribir el pipeline.

## Limitaciones conocidas (fase 2 / producción)

1. **Datos sintéticos** (primario): las métricas miden la capacidad del modelo, no clientes reales.
   Validación en Telco (real) para credibilidad; pipeline listo para datos reales.
2. **Cold-start** (cuentas nuevas): hoy marcado con `is_cold_start`, atendido por regla — falta un modelo dedicado.
3. **`consecutive_zero_days`** redundante con `days_since_last_activity` en el MVP.
4. **`echo_causa_codigo`**: al conectar datos reales, ECHO clasifica en T-0 → tratar como posible leakage.
5. Pendiente de producción: modelo de causa (multiclase), loop de calibración θ/LEARNING, monitoreo de drift.
