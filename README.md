# Experimento de trazabilidad de agentes

Mismo agente, mismas corridas, dos herramientas de trazabilidad encima:
Langfuse y MLflow, con OpenTelemetry como capa única de instrumentación. La idea es comparar qué se ve en cada una, cuánto
cuesta montarlas y dónde se queda corta cada quien.

**El agente.** LangGraph con tres herramientas sobre el Informe Anual
Integrado 2024 de FEMSA, documento público oficial: búsqueda con RAG
real, calculadora y un juez que revisa que las cifras de la respuesta
tengan respaldo. El PDF (18.8 MB) se descarga de
annualreport.femsa.com y se convierte a Markdown con pymupdf4llm
(`make download`); el Markdown resultante tiene unos 382 mil
caracteres y no va en git por tamaño, se regenera con ese comando.
La edición en español devolvía 404 al escribir esto, así que se usa
la edición en inglés; las cifras son las mismas y el modelo de
embeddings es multilingüe. El RAG parte el documento en unos 1,160
chunks de ~500 caracteres con solape, los busca con embeddings
locales de model2vec (`potion-multilingual-128M`, sin API key, se
descarga una vez) e índice NumPy por similitud coseno con refuerzo
léxico y sinónimos español-inglés, y cachea la matriz de embeddings
en disco. Cada búsqueda deja un span `retrieval search_document` con
los fragmentos recuperados y sus scores. Las preguntas de prueba
incluyen tramposas sin respuesta en el informe, para que las trazas
muestren fallas reales.

**El modelo y los costos por paso.** Groq `openai/gpt-oss-120b` en su
tier gratis. Aun así cada span de llamada LLM lleva tokens de
entrada, salida y total (`gen_ai.usage.*`) y el costo desagregado
`cost.input_usd`, `cost.output_usd` y `cost.total_usd` a precio de
lista ($0.33 entrada / $0.71 salida por millón de tokens, diciembre
2026), que es el número que importa en producción. Los embeddings
del RAG son locales y cuestan cero, pero el span de retrieval
registra los caracteres y tokens estimados de la consulta
(`rag.embedding_tokens`) y su costo a precio de lista de un modelo
de referencia, OpenAI `text-embedding-3-small` a $0.02 por millón de
tokens (precio verificado en la página de OpenAI, diciembre 2026),
como `cost.embedding_usd`. Indexar el documento completo una vez
serían unos 95,500 tokens estimados, unos $0.0019 a ese precio de
referencia; en local, cero.

## Arranque local exacto

Requisitos: Docker con Compose y `uv`. Langfuse v4 levanta 7 servicios
(web, worker, Postgres, ClickHouse, Redis, MinIO) más MLflow y el
collector de OpenTelemetry. MLflow corre con backend PostgreSQL
propio (`mlflow-postgres`, volumen persistente) y artefactos en
volumen local, nada de SQLite en el stack.

```bash
make download      # descarga el informe FEMSA 2024 y lo convierte a md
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

El dataset vive en `evals/dataset.json` con 59 casos sobre FEMSA
2024 (32 de cifra exacta, 8 de comparación, 6 de cálculo, 6
tramposas sin respuesta y 7 de síntesis), cada uno
`{id, input, expected_output, type, trick, checks, evidence}`. El
campo `evidence` son textos que deben aparecer literalmente en el
Markdown convertido; `make verify` lo comprueba y falla si falta
alguno. La corrida escribe `evals/results.json` con input, output
del agente, esperado, score, latencia y el desglose completo por
caso (tokens input/output/embeddings/total y costo
input/output/embeddings/total), más métricas agregadas con el mismo
desglose y la estimación del costo único de indexación.
El mismo JSON se registra como artefacto y métricas en MLflow, y cada
score viaja en la traza OTel como atributo `eval.score`; si
`LANGFUSE_PUBLIC_KEY` y `LANGFUSE_SECRET_KEY` están en el entorno,
también se publica en la API de scores de Langfuse. Sin
`GROQ_API_KEY` corre simulado con el modelo falso.

## Corrida real con Groq

```bash
export GROQ_API_KEY=...   # tier gratis de Groq
make run                  # las preguntas de prueba con gpt-oss-120b
```

## Archivos

| Archivo | Qué es |
|---|---|
| `agent.py` | Grafo LangGraph y modelo Groq |
| `tools.py` | Búsqueda RAG, calculadora y juez |
| `rag.py` | Chunks del informe, embeddings locales, índice coseno + léxico |
| `download_document.py` | Descarga el PDF oficial de FEMSA 2024 y lo convierte a md |
| `verify_evals.py` | Verifica que la evidencia de cada eval esté en el documento |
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
