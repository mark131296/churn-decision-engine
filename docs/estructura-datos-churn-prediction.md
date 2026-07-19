# 📐 Estructura de Datos para Churn Prediction — Mr. Churn Squad

## Principios de Diseño del Schema

**UNIDAD DE ANÁLISIS:** Una cuenta (account_id) en un punto del tiempo (snapshot_date)

**ESTRUCTURA BASE:** Panel de datos — una fila por cuenta por semana
→ Permite modelos de series de tiempo, survival analysis y ML clásico
→ Evita data leakage al snapshot forward-looking correctamente

**HORIZONTE DE PREDICCIÓN:**
- Target principal: `churn_next_30d` (clasificación binaria)
- Target secundario: `days_to_churn` (survival analysis — Cox PH / AFT)
- Target terciario: `churn_risk_score` (regresión continua 0-1 = p̂ de ALPHA)

**DEFINICIÓN DE CHURN (label):**
account_status cambia a CANCELLED o FREE dentro de los próximos 30 días
desde la fecha del snapshot.
TBC sin resolución en 30d también cuenta como churn.

## Tabla 1 — churn_prediction_master

La tabla principal. Una fila = un account_id en un snapshot semanal.

```sql
CREATE TABLE churn_prediction_master (
  -- ══════════════════════════════════════════════════
  -- IDENTIFICADORES
  -- ══════════════════════════════════════════════════
  row_id                        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  account_id                    UUID NOT NULL,           -- FK → IAM
  workspace_id                  UUID NOT NULL,           -- workspace principal
  snapshot_date                 DATE NOT NULL,           -- fecha del snapshot (lunes)
  snapshot_week                 INT NOT NULL,            -- semana ISO del año
  snapshot_year                 INT NOT NULL,

  -- ══════════════════════════════════════════════════
  -- TARGET VARIABLE — Churn Label
  -- ══════════════════════════════════════════════════
  -- REGLA: SOLO se llena en modo TRAINING.
  -- En producción estas columnas quedan NULL (son el futuro).
  churn_next_30d                BOOLEAN,      -- ¿Cancela en los próximos 30 días?
  churn_next_60d                BOOLEAN,      -- ¿Cancela en los próximos 60 días?
  days_to_churn                 INT,          -- Días hasta cancelación (NULL = no churnó)
  churned_ever                  BOOLEAN,      -- ¿Eventualmente churneó?
  churn_date                    DATE,         -- Fecha real de cancelación (si aplica)
  churn_cause_echo              VARCHAR(50),  -- Causa según ECHO (training only)
  is_tbc_at_snapshot            BOOLEAN,      -- ¿Ya era TBC en este snapshot?
  is_past_due_at_snapshot       BOOLEAN,

  UNIQUE (account_id, snapshot_date)
);
```

## Tabla 2 — churn_features_identity

Características estáticas o de lento cambio. Se actualizan mensualmente.

```sql
CREATE TABLE churn_features_identity (
  account_id                    UUID NOT NULL,
  snapshot_date                 DATE NOT NULL,

  -- ══════════════════════════════════════════════════
  -- GRUPO A — Perfil de la cuenta (fuente: IAM + HubSpot + DON DEAL)
  -- ══════════════════════════════════════════════════
  plan                          VARCHAR(30),  -- Pro | Scale-Up | Prime | Enterprise
  plan_price_usd                DECIMAL(10,2),
  plan_credits_capacity         INT,          -- créditos incluidos en el plan
  mrr_usd                       DECIMAL(10,2),
  industry                      VARCHAR(100), -- sector del cliente (ECHO/IAM)
  industry_super_category       VARCHAR(50),  -- agrupación de ALPHA
  company_size_band             VARCHAR(20),  -- Small(<50) | Medium | Large | Enterprise
  region                        VARCHAR(20),  -- LATAM | US | EU | OTHER
  account_country               VARCHAR(5),   -- ISO alpha-2

  -- ══════════════════════════════════════════════════
  -- GRUPO B — Antigüedad y fase de vida (fuente: IAM + Orbit)
  -- ══════════════════════════════════════════════════
  account_age_days              INT,          -- días desde creación de cuenta
  days_since_go_live            INT,          -- días desde go-live confirmado
  lifecycle_phase               VARCHAR(20),  -- Onboarding | Ramp | Established | NULL
  is_ramp                       BOOLEAN,      -- días_go_live entre 30 y 59
  is_established                BOOLEAN,      -- días_go_live >= 60
  go_live_confirmed             BOOLEAN,      -- ¿el PM confirmó el go-live en Orbit?

  -- ══════════════════════════════════════════════════
  -- GRUPO C — Contexto del deal (fuente: DON DEAL / Orbit)
  -- ══════════════════════════════════════════════════
  caso_de_uso                   VARCHAR(50),
  kpi_objetivo_registrado       BOOLEAN,      -- ¿DON DEAL capturó el KPI?
  valor_objetivo                FLOAT,
  kpi_confianza                 VARCHAR(10),  -- high | medium | low
  onboarding_completitud_score  FLOAT,        -- score del handoff_report (0-1)
  csm_asignado                  BOOLEAN,
  kam_asignado                  BOOLEAN,

  PRIMARY KEY (account_id, snapshot_date)
);
```

## Tabla 3 — churn_features_usage

Señales de uso y actividad. Corazón del modelo.

```sql
CREATE TABLE churn_features_usage (
  account_id                    UUID NOT NULL,
  snapshot_date                 DATE NOT NULL,

  -- ══════════════════════════════════════════════════
  -- GRUPO D — Consumo de créditos (fuente: Legacy DB)
  -- ══════════════════════════════════════════════════

  -- Ventanas absolutas
  credits_last_7d               INT,          -- créditos consumidos últimos 7 días
  credits_last_14d              INT,
  credits_last_30d              INT,
  credits_last_60d              INT,

  -- Ventanas relativas al plan
  credits_pct_of_plan_7d        FLOAT,        -- credits_last_7d / (plan_capacity/4)
  credits_pct_of_plan_30d       FLOAT,        -- credits_last_30d / plan_capacity

  -- Comparación con baseline histórico del cliente
  credits_baseline_weekly       INT,          -- promedio semanal semanas 3-8
  credits_pct_of_baseline_7d    FLOAT,        -- last_7d / baseline_weekly
  credits_delta_wow             FLOAT,        -- % cambio semana vs semana anterior
  credits_delta_mom             FLOAT,        -- % cambio vs promedio mes anterior

  -- Streak y patrones
  consecutive_zero_days         INT,          -- días consecutivos con 0 créditos
  weeks_below_20pct_baseline    INT,          -- semanas consecutivas < 20% baseline
  had_zero_week                 BOOLEAN,      -- ¿hubo al menos 1 semana en 0?
  days_since_last_activity      INT,          -- días desde último consumo > 0
  max_credits_single_day_30d    INT,          -- pico máximo en 30 días
  credit_volatility_cv          FLOAT,        -- coeficiente de variación (std/mean)

  -- Tendencia (regresión lineal sobre últimas 4 semanas)
  credits_trend_slope           FLOAT,        -- pendiente (+ ascendente, - descendente)
  credits_trend_r2              FLOAT,        -- R² de la tendencia (qué tan limpia es)

  -- ══════════════════════════════════════════════════
  -- GRUPO E — Agentes (fuente: Legacy dapta_agents.agent)
  -- ══════════════════════════════════════════════════
  total_agents_active           INT,          -- agentes con status=ACTIVE
  total_agents_deleted_30d      INT,          -- agentes eliminados en últimos 30 días
  agents_deleted_pct            FLOAT,        -- (eliminados/total)*100
  agent_created_this_week       BOOLEAN,      -- creó algún agente esta semana
  days_since_last_agent_creation INT,

  -- ══════════════════════════════════════════════════
  -- GRUPO F — Llamadas (fuente: Legacy dapta_agents.voice_call)
  -- ══════════════════════════════════════════════════
  total_calls_7d                INT,
  total_calls_30d               INT,
  connected_calls_7d            INT,
  connection_rate_7d            FLOAT,        -- connected/total (%)
  connection_rate_30d           FLOAT,
  connection_rate_delta_wow     FLOAT,        -- cambio tasa conexión WoW
  successful_calls_7d           INT,
  success_rate_7d               FLOAT,
  success_rate_30d              FLOAT,
  avg_call_duration_seconds_30d FLOAT,
  pct_voicemail_30d             FLOAT,        -- % llamadas a buzón
  pct_no_answer_30d             FLOAT,

  -- ══════════════════════════════════════════════════
  -- GRUPO G — Campañas y Flows (fuente: Legacy)
  -- ══════════════════════════════════════════════════
  campaigns_created_30d         INT,
  campaigns_active              INT,
  flows_executed_30d            INT,
  flows_deleted_30d             INT,          -- señal de at_risk en Orbit

  PRIMARY KEY (account_id, snapshot_date)
);
```

## Tabla 4 — churn_features_roi

Señales de resultado vs objetivo. Alimentado por DR. ROI.

```sql
CREATE TABLE churn_features_roi (
  account_id                    UUID NOT NULL,
  snapshot_date                 DATE NOT NULL,

  -- ══════════════════════════════════════════════════
  -- GRUPO H — Attainment (fuente: DR. ROI)
  -- ══════════════════════════════════════════════════
  attainment_current            FLOAT,        -- outcomes_reales / valor_objetivo
  attainment_classification     VARCHAR(15),  -- CUMPLE|PARCIAL|NO_CUMPLE|SIN_DATOS
  attainment_4w_avg             FLOAT,        -- promedio últimas 4 semanas
  attainment_trend_slope        FLOAT,        -- pendiente de attainment
  weeks_no_cumple_consecutive   INT,          -- semanas seguidas < 0.5x
  weeks_parcial_consecutive     INT,
  best_attainment_ever          FLOAT,        -- máximo histórico
  attainment_vs_best            FLOAT,        -- current / best_ever (cuánto cayó)
  attainment_is_first_month     BOOLEAN,      -- ¿es el mes 1? (contexto de rampa)
  kpi_has_value                 BOOLEAN,      -- ¿DON DEAL registró valor_objetivo?

  -- ══════════════════════════════════════════════════
  -- GRUPO I — Costo por outcome (fuente: DR. ROI)
  -- ══════════════════════════════════════════════════
  cost_per_outcome_current      FLOAT,        -- MRR / outcomes_reales_mes
  cost_per_outcome_30d_avg      FLOAT,
  cost_per_outcome_trend        FLOAT,        -- delta WoW

  -- ══════════════════════════════════════════════════
  -- GRUPO J — Variables post-call (fuente: Legacy post_call_analysis)
  -- ══════════════════════════════════════════════════
  post_call_fill_rate_30d       FLOAT,        -- % llamadas con variables llenas
  post_call_positive_rate_30d   FLOAT,        -- % outcomes positivos en 30d
  user_sentiment_positive_pct   FLOAT,        -- % sentimiento positivo
  user_sentiment_negative_pct   FLOAT,

  PRIMARY KEY (account_id, snapshot_date)
);
```

## Tabla 5 — churn_features_support

Señales de soporte e interacción. Alimentado por Intercom + HubSpot.

```sql
CREATE TABLE churn_features_support (
  account_id                    UUID NOT NULL,
  snapshot_date                 DATE NOT NULL,

  -- ══════════════════════════════════════════════════
  -- GRUPO K — Tickets de soporte (fuente: Intercom)
  -- ══════════════════════════════════════════════════
  tickets_open_count            INT,          -- tickets abiertos actualmente
  tickets_created_30d           INT,          -- tickets abiertos en últimos 30 días
  tickets_created_7d            INT,
  days_since_last_ticket        INT,          -- NULL si nunca abrió ticket
  avg_ticket_resolution_days    FLOAT,        -- promedio días para cerrar
  tickets_unresolved_14d        INT,          -- abiertos por más de 14 días sin respuesta
  ticket_sentiment_last         VARCHAR(20),  -- positivo | neutro | negativo (último)
  ticket_sentiment_avg          FLOAT,        -- score promedio (1=positivo, -1=negativo)
  ticket_mentions_integration   INT,          -- tickets que mencionan "integración" o "CRM"
  ticket_mentions_results       INT,          -- tickets que mencionan "resultados" o "leads"
  ticket_mentions_price         INT,          -- tickets que mencionan "precio" o "caro"

  -- ══════════════════════════════════════════════════
  -- GRUPO L — Relación con el equipo Dapta (fuente: HubSpot + Orbit)
  -- ══════════════════════════════════════════════════
  days_since_last_kam_contact   INT,
  days_since_last_csm_contact   INT,
  days_since_last_human_contact INT,          -- min(kam, csm)
  kam_contacts_30d              INT,          -- veces que el KAM contactó
  hubspot_engagements_30d       INT,          -- emails + calls + meetings en HubSpot
  orbit_pm_notes_30d            INT,          -- notas PM en Orbit últimos 30 días
  orbit_project_status          VARCHAR(30),  -- estado del proyecto en Orbit

  PRIMARY KEY (account_id, snapshot_date)
);
```

## Tabla 6 — churn_features_squad

Señales generadas por el propio Squad. Features únicos de este sistema.

```sql
CREATE TABLE churn_features_squad (
  account_id                    UUID NOT NULL,
  snapshot_date                 DATE NOT NULL,

  -- ══════════════════════════════════════════════════
  -- GRUPO M — SENTINEL (señales de alerta)
  -- ══════════════════════════════════════════════════
  sentinel_alert_level_current  VARCHAR(10),  -- NONE|MEDIA|ALTA|CRITICA
  sentinel_alert_level_numeric  INT,          -- 0=none, 1=media, 2=alta, 3=critica
  sentinel_alerts_30d           INT,          -- número de alertas en 30 días
  sentinel_critical_streak_days INT,          -- días consecutivos en alerta crítica

  -- ══════════════════════════════════════════════════
  -- GRUPO N — GUARDIAN (intervenciones preventivas)
  -- ══════════════════════════════════════════════════
  guardian_interventions_count  INT,          -- total de intervenciones
  guardian_last_intervention_days INT,        -- días desde última intervención
  guardian_last_intervention_type VARCHAR(5), -- A | B | C
  guardian_responded_last       BOOLEAN,      -- ¿respondió al último mensaje?
  guardian_conversion_rate      FLOAT,        -- % veces que GUARDIAN evitó el TBC
  guardian_messages_unanswered  INT,          -- mensajes sin respuesta consecutivos

  -- ══════════════════════════════════════════════════
  -- GRUPO O — RESCUE (intervenciones de retención)
  -- ══════════════════════════════════════════════════
  rescue_calls_count            INT,          -- veces que RESCUE llamó
  rescue_last_outcome           VARCHAR(50),  -- outcome del último RESCUE
  rescue_retained_before        BOOLEAN,      -- ¿fue retenido por RESCUE antes?
  rescue_retained_then_churned  BOOLEAN,      -- ¿fue retenido pero igual churneó?
  rescue_days_since_last_call   INT,
  rescue_is_currently_tbc       BOOLEAN,

  -- ══════════════════════════════════════════════════
  -- GRUPO P — ECHO (causa clasificada)
  -- ══════════════════════════════════════════════════
  echo_causa_primaria           VARCHAR(50),  -- causa actual más reciente
  echo_causa_codigo             INT,          -- 1-8 (para encoding)
  echo_subtipo                  VARCHAR(50),
  echo_confianza                FLOAT,
  echo_causa_changed_30d        BOOLEAN,      -- ¿cambió la causa en 30 días?
  echo_causas_distintas_count   INT,          -- número de causas distintas históricas

  -- ══════════════════════════════════════════════════
  -- GRUPO Q — ALPHA (predicción del modelo actual)
  -- ══════════════════════════════════════════════════
  alpha_p_hat_current           FLOAT,        -- predicción de retención del modelo
  alpha_theta_cell              FLOAT,        -- θ de la celda (causa × fase × tier)
  alpha_theta_confidence        VARCHAR(10),  -- low | medium | high
  alpha_cell_trend              VARCHAR(20),  -- ascending | stable | descending
  alpha_consecutive_neg_weeks   INT,          -- semanas con α negativo consecutivo

  PRIMARY KEY (account_id, snapshot_date)
);
```

## Tabla 7 — churn_features_billing

Señales financieras y de ciclo de facturación.

```sql
CREATE TABLE churn_features_billing (
  account_id                    UUID NOT NULL,
  snapshot_date                 DATE NOT NULL,

  -- ══════════════════════════════════════════════════
  -- GRUPO R — Facturación (fuente: ChartMogul + Stripe via IAM)
  -- ══════════════════════════════════════════════════
  mrr_usd                       DECIMAL(10,2),
  mrr_delta_mom                 FLOAT,        -- % cambio MRR MoM
  plan_changes_6m               INT,          -- cambios de plan en 6 meses
  downgraded_before             BOOLEAN,      -- ¿ha bajado de plan antes?
  upgraded_before               BOOLEAN,
  days_to_renewal               INT,          -- días hasta próxima renovación
  is_past_due                   BOOLEAN,
  past_due_days                 INT,          -- días en past_due (0 si no aplica)
  cancel_at_period_end          BOOLEAN,      -- stripe cancel_at_period_end
  payment_failures_90d          INT,          -- fallos de cobro en 90 días
  ltv_estimated                 FLOAT,        -- LTV estimado (mrr × avg_lifetime)
  months_active                 INT,          -- meses de vida de la cuenta

  -- ══════════════════════════════════════════════════
  -- GRUPO S — Créditos adicionales (fuente: IAM usage)
  -- ══════════════════════════════════════════════════
  extra_credits_purchased_90d   INT,          -- créditos adicionales comprados
  credits_remaining_current     INT,          -- créditos disponibles ahora
  credits_pct_remaining         FLOAT,        -- remaining / capacity

  PRIMARY KEY (account_id, snapshot_date)
);
```

## Vista Analítica Principal — churn_prediction_wide

La vista que el data scientist usa directamente. Unión de todas las tablas en una sola fila por cuenta-semana:

```sql
CREATE VIEW churn_prediction_wide AS
SELECT
  -- IDENTIFICADORES
  m.row_id,
  m.account_id,
  m.workspace_id,
  m.snapshot_date,
  m.snapshot_week,
  m.snapshot_year,

  -- TARGET (NULL en producción, lleno en training)
  m.churn_next_30d,
  m.churn_next_60d,
  m.days_to_churn,
  m.churned_ever,
  m.churn_date,
  m.churn_cause_echo,
  m.is_tbc_at_snapshot,
  m.is_past_due_at_snapshot,

  -- FEATURES: IDENTITY
  i.*,

  -- FEATURES: USAGE
  u.*,

  -- FEATURES: ROI
  r.*,

  -- FEATURES: SUPPORT
  s.*,

  -- FEATURES: SQUAD
  sq.*,

  -- FEATURES: BILLING
  b.*

FROM churn_prediction_master m
LEFT JOIN churn_features_identity  i  ON i.account_id  = m.account_id AND i.snapshot_date  = m.snapshot_date
LEFT JOIN churn_features_usage     u  ON u.account_id  = m.account_id AND u.snapshot_date  = m.snapshot_date
LEFT JOIN churn_features_roi       r  ON r.account_id  = m.account_id AND r.snapshot_date  = m.snapshot_date
LEFT JOIN churn_features_support   s  ON s.account_id  = m.account_id AND s.snapshot_date  = m.snapshot_date
LEFT JOIN churn_features_squad     sq ON sq.account_id = m.account_id AND sq.snapshot_date = m.snapshot_date
LEFT JOIN churn_features_billing   b  ON b.account_id  = m.account_id AND b.snapshot_date  = m.snapshot_date;
```

## Catálogo de Features — Referencia para el Data Scientist

### Tabla de features ordenadas por importancia esperada

| Grupo | Feature | Tipo | Fuente | Importancia esperada |
|---|---|---|---|---|
| D | days_since_last_activity | INT | Legacy | ⭐⭐⭐⭐⭐ El predictor #1 |
| D | credits_pct_of_baseline_7d | FLOAT [0-∞] | Legacy | ⭐⭐⭐⭐⭐ |
| D | weeks_below_20pct_baseline | INT | Legacy | ⭐⭐⭐⭐⭐ |
| D | credits_trend_slope | FLOAT [neg-pos] | Legacy | ⭐⭐⭐⭐⭐ |
| H | attainment_current | FLOAT [0-∞] | DR. ROI | ⭐⭐⭐⭐⭐ |
| H | weeks_no_cumple_consecutive | INT | DR. ROI | ⭐⭐⭐⭐⭐ |
| H | attainment_vs_best | FLOAT [0-1] | DR. ROI | ⭐⭐⭐⭐ |
| S | cancel_at_period_end | BOOLEAN | Stripe | ⭐⭐⭐⭐⭐ (observable) |
| M | sentinel_alert_level_numeric | INT [0-3] | SENTINEL | ⭐⭐⭐⭐ |
| M | sentinel_critical_streak_days | INT | SENTINEL | ⭐⭐⭐⭐ |
| N | guardian_messages_unanswered | INT | GUARDIAN | ⭐⭐⭐⭐ |
| N | guardian_responded_last | BOOLEAN | GUARDIAN | ⭐⭐⭐⭐ |
| K | ticket_sentiment_avg | FLOAT [-1 a 1] | Intercom | ⭐⭐⭐⭐ |
| K | tickets_unresolved_14d | INT | Intercom | ⭐⭐⭐ |
| D | consecutive_zero_days | INT | Legacy | ⭐⭐⭐⭐ |
| P | echo_causa_codigo | INT [1-8] | ECHO | ⭐⭐⭐⭐ (causa ya conocida) |
| Q | alpha_p_hat_current | FLOAT [0-1] | ALPHA | ⭐⭐⭐⭐ (meta-feature) |
| F | connection_rate_delta_wow | FLOAT | Legacy | ⭐⭐⭐ |
| F | pct_voicemail_30d | FLOAT | Legacy | ⭐⭐⭐ |
| G | flows_deleted_30d | INT | Legacy | ⭐⭐⭐ (at_risk signal) |
| E | total_agents_deleted_30d | INT | Legacy | ⭐⭐⭐ |
| B | lifecycle_phase | ENUM | Orbit | ⭐⭐⭐ (moderador) |
| A | plan_price_usd | FLOAT | IAM | ⭐⭐ |
| L | days_since_last_human_contact | INT | HubSpot | ⭐⭐⭐ |
| O | rescue_retained_then_churned | BOOLEAN | RESCUE | ⭐⭐⭐ (recidiva) |
| R | days_to_renewal | INT | Stripe | ⭐⭐ (temporal) |
| R | payment_failures_90d | INT | Stripe | ⭐⭐⭐ |
| C | kpi_objetivo_registrado | BOOLEAN | DON DEAL | ⭐⭐⭐ (ausencia = riesgo) |
| I | cost_per_outcome_trend | FLOAT | DR. ROI | ⭐⭐ |
| A | industry_super_category | ENUM | ECHO/IAM | ⭐⭐ (moderador) |

## Tablas de Soporte para el Modelo

### Tabla de codificación de variables categóricas

```sql
CREATE TABLE churn_encoding_catalog (
  feature_name      VARCHAR(100) NOT NULL,
  original_value    VARCHAR(100) NOT NULL,
  encoded_value     INT NOT NULL,
  notes             TEXT,
  PRIMARY KEY (feature_name, original_value)
);

-- Populate:
INSERT INTO churn_encoding_catalog VALUES
  -- lifecycle_phase
  ('lifecycle_phase', 'Onboarding',  0, 'Sin go-live confirmado'),
  ('lifecycle_phase', 'Ramp',        1, 'Días 30-59 post go-live'),
  ('lifecycle_phase', 'Established', 2, 'Días 60+ post go-live'),
  -- echo_causa_codigo
  ('echo_causa_codigo', 'Lack of Use',       1, 'Mayor volumen histórico'),
  ('echo_causa_codigo', 'Cost/Outcomes',     2, ''),
  ('echo_causa_codigo', 'Precio',            3, ''),
  ('echo_causa_codigo', 'Support',           4, ''),
  ('echo_causa_codigo', 'Competidor',        5, 'Peor pronóstico de retención'),
  ('echo_causa_codigo', 'Producto',          6, ''),
  ('echo_causa_codigo', 'Cambio Interno',    7, ''),
  ('echo_causa_codigo', 'No Declarada',      8, 'Alta incertidumbre'),
  -- plan
  ('plan', 'Pro',         1, 'Tier Low'),
  ('plan', 'Business',    2, 'Tier Medium'),
  ('plan', 'Scale-Up',    3, 'Tier Medium'),
  ('plan', 'Prime',       4, 'Tier High'),
  ('plan', 'Enterprise',  5, 'Tier High'),
  -- sentinel_alert_level
  ('sentinel_alert_level', 'NONE',     0, ''),
  ('sentinel_alert_level', 'MEDIA',    1, ''),
  ('sentinel_alert_level', 'ALTA',     2, ''),
  ('sentinel_alert_level', 'CRITICA',  3, '');
```

### Tabla de segmentos para evaluación del modelo

```sql
CREATE TABLE churn_evaluation_segments (
  segment_name      VARCHAR(50) NOT NULL,
  filter_sql        TEXT NOT NULL,
  description       TEXT,
  -- el data scientist evalúa el modelo por segmento, no solo globalmente
  PRIMARY KEY (segment_name)
);

INSERT INTO churn_evaluation_segments VALUES
  ('tier_high',
   'plan IN (''Prime'', ''Enterprise'')',
   'High value accounts — FP más costoso aquí'),
  ('tier_medium',
   'plan IN (''Scale-Up'', ''Business'')',
   'Volumen principal de la cartera'),
  ('phase_ramp',
   'lifecycle_phase = ''Ramp''',
   'Más volátil — modelo puede ser menos preciso'),
  ('phase_established',
   'lifecycle_phase = ''Established''',
   'Señales más estables — mejor precisión esperada'),
  ('causa_known',
   'echo_causa_codigo IS NOT NULL AND echo_causa_codigo != 8',
   'Causa identificada — mayor contexto para el modelo'),
  ('high_attainment',
   'attainment_current >= 0.8',
   'Clientes que cumplen KPI — churn sorpresivo aquí'),
  ('zero_activity',
   'days_since_last_activity >= 7',
   'Clientes sin actividad — fácil de detectar'),
  ('tbc_already',
   'is_tbc_at_snapshot = true',
   'Ya canceló — evaluar supervivencia y RESCUE efectividad');
```

## ETL Pipeline — Frecuencia de Actualización

```
┌──────────────────────────────────────────────────────────────────────┐
│  PIPELINE DE ACTUALIZACIÓN                                           │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  DIARIO (6am COT) — tablas que cambian rápido:                      │
│    → churn_features_usage      (créditos, llamadas, días sin uso)   │
│    → churn_features_billing    (past_due, days_to_renewal)          │
│    → churn_features_squad.sentinel                                  │
│    → churn_features_support    (tickets)                            │
│                                                                      │
│  SEMANAL (miércoles — después de DR. ROI):                          │
│    → churn_features_roi        (attainment, costo por outcome)      │
│    → churn_features_squad.guardian + rescue + echo                  │
│                                                                      │
│  SEMANAL (viernes — después de ALPHA):                              │
│    → churn_features_squad.alpha (p̂ actualizado)                    │
│    → churn_prediction_master   (scores del modelo actualizados)     │
│                                                                      │
│  MENSUAL:                                                           │
│    → churn_features_identity   (plan, industry, company_size)       │
│                                                                      │
│  EN CADA EVENTO (trigger):                                          │
│    → churn_prediction_master.churn_next_30d  (label — training)    │
│    → Cuando una cuenta cancela: backfill de los snapshots previos   │
│      con churn_next_30d = true si el snapshot era <= 30 días antes  │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

## Guía de Uso para el Data Scientist

### Dataset de entrenamiento

```python
# Query base para entrenamiento
TRAINING_QUERY = """
SELECT *
FROM churn_prediction_wide
WHERE snapshot_date BETWEEN '2025-01-01' AND '2026-04-30'
  AND churn_next_30d IS NOT NULL       -- solo snapshots con label conocido
  AND lifecycle_phase IN ('Ramp', 'Established')  -- excluir onboarding
  AND plan IS NOT NULL
ORDER BY account_id, snapshot_date
"""

# Nota para el data scientist:
# - Usar GroupShuffleSplit por account_id (no dividir temporalmente por row)
#   para evitar data leakage entre snapshots del mismo cliente
# - Alternativa: time-based split — train en snapshots antes de X,
#   test en snapshots después de X (más realista para producción)
# - La columna alpha_p_hat_current es un meta-feature —
#   considerar usarla como feature o como baseline de comparación
```

### Features a excluir del modelo (riesgo de leakage)

**EXCLUIR EN ENTRENAMIENTO:**
- ✗ `churn_date` — es el futuro
- ✗ `churn_cause_echo` — se conoce después del churn
- ✗ `rescue_last_outcome` — si RESCUE ya llamó, el evento ya pasó
- ✗ `is_tbc_at_snapshot` — si ya es TBC, el churn es casi cierto
  → incluir solo como segmento de evaluación, no como feature del modelo predictivo pre-TBC

**USAR CON CUIDADO (posible leakage según el horizonte):**
- ⚠️ `echo_causa_primaria` — ECHO solo clasifica en T-0, no antes
- ⚠️ `guardian_responded_last` — refleja intervención, no estado puro
- ⚠️ `rescue_calls_count` — indica que ya fue detectado como riesgo

### Modelos sugeridos por objetivo

**OBJETIVO 1 — Scoring semanal para priorizar GUARDIAN:**
- Modelo: XGBoost o LightGBM (binario: churn_next_30d)
- Features: todos excepto los de leakage
- Métrica principal: Precision@K (top 50 cuentas de mayor riesgo)
- Output: risk_score → alimenta la cola de GUARDIAN

**OBJETIVO 2 — Predicción de tiempo hasta churn:**
- Modelo: Cox Proportional Hazards o Survival Forest
- Target: days_to_churn (tiempo hasta evento)
- Utilidad: saber si el cliente cancela en 7 días o en 45 días
  → cambia la urgencia de la intervención

**OBJETIVO 3 — Calibrar p̂ de ALPHA con ML:**
- Modelo: Logistic Regression o CalibratedClassifierCV
- Target: churn_next_30d por celda (causa × fase × tier)
- Output: reemplaza la θ manual de ALPHA por una predicción de ML
  que converge más rápido con menos observaciones

**OBJETIVO 4 — Identificar causa probable antes de ECHO:**
- Modelo: Clasificación multi-clase (causa 1-8)
- Features: solo features de comportamiento (sin ECHO)
- Target: churn_cause_echo
- Utilidad: GUARDIAN actúa con la causa probable antes de que
  RESCUE capture la causa declarada
