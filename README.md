# Experimento de trazabilidad de agentes

Mismo agente, mismas corridas, dos herramientas de trazabilidad encima:
Langfuse y MLflow, con OpenTelemetry como capa única de instrumentación. La idea es comparar qué se ve en cada una, cuánto
cuesta montarlas y dónde se queda corta cada quien.

**El agente.** LangGraph con tres herramientas sobre un documento
público local (`data/document.md`): búsqueda con RAG real, calculadora
y un juez que revisa que las cifras de la respuesta tengan respaldo.
El RAG parte el documento en chunks por oración y los busca con
embeddings locales de model2vec (`potion-multilingual-128M`, sin API
key, se descarga una vez) e índice NumPy por similitud coseno. Cada
búsqueda deja un span `retrieval search_document` con los fragmentos
recuperados y sus scores. Las preguntas de prueba incluyen tramposas
sin respuesta en el documento, para que las trazas muestren fallas
reales.

**El modelo.** Groq `openai/gpt-oss-120b` en su tier gratis. Aun así
se registran tokens por corrida y el costo estimado a precio de lista
($0.33 entrada / $0.71 salida por millón de tokens, diciembre 2026),
que es el número que importa en producción.

## Arranque local exacto

Requisitos: Docker con Compose y `uv`. Langfuse v4 levanta 7 servicios
(web, worker, Postgres, ClickHouse, Redis, MinIO) más MLflow y el
collector de OpenTelemetry.

```bash
make up            # docker compose up -d, tarda unos minutos la 1a vez
# Langfuse:  http://localhost:3000  (local@example.com / local-password)
# MLflow:    http://localhost:5000
# Collector: localhost:4318 (OTLP/HTTP)
make simulate      # modelo falso, sin API key, trazas completas
make evals         # evals JSON, simulado sin API key
make down          # apaga el stack
```

El proyecto de Langfuse y sus claves (`pk-lf-local` / `sk-lf-local`) se
crean solos con headless initialization, no hay que registrarse. Las
mismas trazas llegan a Langfuse y a MLflow porque el collector hace
fan-out por OTLP a los dos. Sin Docker, `make simulate` igual deja las
trazas en `traces.jsonl` y las métricas en MLflow local.

## Evals en JSON

El dataset vive en `evals/dataset.json` con casos
`{id, input, expected_output, type, trick, checks}` y la corrida
escribe `evals/results.json` con input, output del agente, esperado,
score, costo y latencia por caso, más métricas agregadas (exactitud,
tasa de rechazo correcto en tramposas, costo total, latencia media).
El mismo JSON se registra como artefacto y métricas en MLflow, y cada
score viaja en la traza OTel como atributo `eval.score`; si
`LANGFUSE_PUBLIC_KEY` y `LANGFUSE_SECRET_KEY` están en el entorno,
también se publica en la API de scores de Langfuse. Sin
`GROQ_API_KEY` corre simulado con el modelo falso.

## Corrida real con Groq

```bash
export GROQ_API_KEY=...   # tier gratis de Groq
make run                  # las 7 preguntas con gpt-oss-120b
```

## Archivos

| Archivo | Qué es |
|---|---|
| `agent.py` | Grafo LangGraph y modelo Groq |
| `tools.py` | Búsqueda RAG, calculadora y juez |
| `rag.py` | Chunks, embeddings locales e índice coseno |
| `run_evals.py` | Evals JSON con métricas a MLflow y scores a Langfuse |
| `evals/dataset.json` | Casos con input y expected_output |
| `evals/results.json` | Resultados por caso y métricas agregadas |
| `otel_setup.py` | OpenTelemetry: exporters OTLP y archivo local |
| `fake_model.py` | Modelo falso determinista para simular |
| `run_simulated.py` | Corrida simulada sin API key |
| `docker-compose.yml` | Langfuse v4 + MLflow + collector |
| `otel-collector-config.yaml` | Fan-out OTLP a Langfuse y MLflow |
| `costs.py` | Tokens y costo a precio de lista |
| `questions.py` | Preguntas de prueba, con tramposas |
| `run_experiment.py` | Corre todo y escribe `results.json` |
| `smoke_test.py` | Verificación sin claves |
