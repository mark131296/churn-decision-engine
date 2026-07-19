# Churn Prediction MVP — Mr. Churn Squad

Predice `churn_next_30d` (¿la cuenta cancela en los próximos 30 días?) sobre datos
**sintéticos** con señal real. Pieza de análisis/predicción del proyecto de agentes.

## Pipeline

```
generate_data.py  →  features.py  →  train.py  →  predict.py
   (panel               (features +      (LightGBM,      (interfaz
    sintético)           label 30d)       split x cuenta)  para agentes)
```

## Setup y ejecución

```bash
pip install -r requirements.txt
python -m src.generate_data      # crea data/raw_synthetic.parquet
python -m src.features           # crea data/training_wide.parquet
python -m src.train              # entrena y guarda models/churn_lgbm.pkl
python -m src.predict            # demo de scoring de una cuenta
python -m pytest -q              # 22 tests
```

El notebook de demo (EDA + métricas + feature importance + evaluación por segmento):
`notebooks/churn_analysis.ipynb`.

## Notebook de survival

Análisis de tiempo-hasta-churn con un modelo Cox (`src/survival.py`): C-index, hazard
ratios por feature, curvas de supervivencia individuales y mediana de días hasta churn
para cuentas de bajo/medio/alto riesgo: `notebooks/survival_analysis.ipynb`.

## Interfaz para el equipo de agentes

```python
from src.predict import predict

predict({
    "days_since_last_activity": 60,
    "attainment_current": 0.1,
    "attainment_vs_best": 0.1,
    "ticket_sentiment_avg": -0.9,
    # ... el resto de config.MVP_FEATURES (18 en total)
})
# → {"risk_score": 0.66, "top_reasons": ["attainment_vs_best", "ticket_sentiment_avg", ...]}
```

- `risk_score`: 0-1, mayor = más riesgo de churn a 30 días. **Úsese para RANKING** (a quién
  contactar primero), no como probabilidad calibrada.
- `top_reasons`: hasta 3 features que más empujaron el riesgo **de esa cuenta**
  (contribuciones por fila de LightGBM).
- Las features esperadas están en `src/config.py` → `MVP_FEATURES`.

## Resultados (datos sintéticos)

- **Precision@50 = 0.78** (base rate ≈ 5%, solo señales conductuales) — de las 50 cuentas de mayor riesgo, ~39 churnan.
- **Baseline:** la regla "ordenar por días sin actividad" da Precision@50 = 0.32; la mejor regla de 1 feature, 0.72. El ML aporta el lift a 0.78.
- **PR-AUC ≈ 0.47**.
- Churn rate por días sin actividad: 4.4% → 15% → 36% → 64%.

## Diseño: escala del MVP (A) al diseño completo (B)

Usa un subconjunto de columnas del `docs/estructura-datos-churn-prediction.md` con los
mismos nombres. Escalar = agregar columnas al generador + a `config.MVP_FEATURES`; el
pipeline (features → train → predict) no cambia.

## API en vivo

```bash
uvicorn src.api:app --reload --port 8000
```

Docs interactivos (Swagger UI): `http://localhost:8000/docs`.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"days_since_last_activity": 60, "attainment_current": 0.1, "attainment_vs_best": 0.1, "ticket_sentiment_avg": -0.9}'
# → {"risk_score": 0.664, "top_reasons": ["attainment_vs_best", "ticket_sentiment_avg", "credits_pct_of_baseline_7d"]}
```

## Limitaciones conocidas (para fase 2 / producción)

0. **`cancel_at_period_end` se excluye del modelo a propósito** — es confirmatoria (el cliente ya avisó que no renueva), no predictiva. Incluirla sube P@50 a 0.82 pero infla con una casi-etiqueta. El modelo usa solo señales conductuales.
1. **`consecutive_zero_days` es redundante** con `days_since_last_activity` en el MVP
   (ambas derivan de `credits > 0`). En producción se derivan de fuentes distintas.
2. **`risk_score` no está calibrado** (se usa `scale_pos_weight`). Válido para ranking;
   para consumirlo como probabilidad, envolver con `CalibratedClassifierCV`.
3. **`echo_causa_codigo`** hoy es ruido sintético; al conectar datos reales, ECHO solo
   clasifica en T-0 → tratar como posible leakage (ver reglas del `.md`).
4. **`predict()` rellena con 0** las features ausentes del dict; validar el payload antes
   de scorear en producción.
5. Datos 100% sintéticos: las métricas reflejan la señal que inyecta el generador, no
   comportamiento real de clientes.
```
