IMAGE ?= cpu-llm-guardrail:dev
TEST_IMAGE ?= cpu-llm-guardrail-tests:dev
MODEL_DIR ?= $(PWD)/.cache/guardrail-models
PORT ?= 8081

.PHONY: help build test preload run-mock bench bench-accuracy bench-perf bench-holdout check

help:
	@echo "cpu-llm-guardrail — standalone CPU LLM guardrail engine"
	@echo "  make build           Build stateless service image ($(IMAGE))"
	@echo "  make test            Run containerized unit & API tests (mock semantic mode)"
	@echo "  make preload         Preload offline Apache-2.0 ONNX models to MODEL_DIR"
	@echo "  make run-mock        Run service locally on :$(PORT) in mock mode"
	@echo "  make bench           Run full offline benchmark (accuracy + performance)"
	@echo "  make bench-accuracy  Run offline accuracy suite (78-case + split-harm & variable-substitution)"
	@echo "  make bench-perf      Run offline speed/performance suite (ReDoS + latency + concurrency)"
	@echo "  make bench-holdout   Run unseen blind holdout evaluation suite (15 unbiased OOD cases)"
	@echo "  make check           Check Python syntax across src/, tests/, tools/"

build:
	@docker build -q -t $(IMAGE) .

test:
	@docker build -q -f Dockerfile.test -t $(TEST_IMAGE) .
	@docker run --rm $(TEST_IMAGE)

preload: build
	@mkdir -p $(MODEL_DIR)
	@docker run --rm \
		--user $$(id -u):$$(id -g) \
		-v $(MODEL_DIR):/models \
		-e HOME=/tmp \
		-e GUARDRAIL_MODEL_DIR=/models \
		-e HF_HOME=/models \
		-e GUARDRAIL_EMBEDDING_MODEL="$${GUARDRAIL_EMBEDDING_MODEL:-}" \
		$(IMAGE) python -m guardrail_service.preload_models

run-mock: build
	@docker run --rm -p $(PORT):8081 \
		-e GUARDRAIL_SEMANTIC_MODE=mock \
		$(IMAGE)

BENCH_MODE ?= all
BENCH_CPUS ?= 8

bench: build
	@test -d "$(MODEL_DIR)" || (echo "MODEL_DIR missing: $(MODEL_DIR) — run make preload or pass MODEL_DIR=..." && exit 1)
	@docker build -q -f Dockerfile.test -t $(TEST_IMAGE) .
	@mkdir -p artifacts
	@docker network inspect guardrail-offline >/dev/null 2>&1 || docker network create --internal guardrail-offline >/dev/null
	@docker rm -f guardrail-bench-svc >/dev/null 2>&1 || true
	@docker run -d --name guardrail-bench-svc \
		--network guardrail-offline \
		--read-only --tmpfs /tmp \
		--cpus=$(BENCH_CPUS) --memory=6g \
		-e GUARDRAIL_OFFLINE=true \
		-e GUARDRAIL_SEMANTIC_MODE=onnx \
		-e GUARDRAIL_MODEL_DIR=/models \
		-e GUARDRAIL_EMBEDDING_MODEL="$${GUARDRAIL_EMBEDDING_MODEL:-}" \
		-e GUARDRAIL_INTRA_THREADS=2 \
		-e GUARDRAIL_POOL_WORKERS=4 \
		-e GUARDRAIL_MAX_CONCURRENCY=8 \
		-v $(MODEL_DIR):/models:ro \
		$(IMAGE) >/dev/null
	@set -e; \
	trap 'docker rm -f guardrail-bench-svc >/dev/null 2>&1 || true' EXIT; \
	printf "waiting for offline guardrail /readyz"; \
	for i in $$(seq 1 60); do \
		docker run --rm --network guardrail-offline $(TEST_IMAGE) \
			python -c "import httpx,sys; sys.exit(0 if httpx.get('http://guardrail-bench-svc:8081/readyz', timeout=2).status_code==200 else 1)" \
			>/dev/null 2>&1 && break; \
		printf "."; sleep 1; \
	done; echo; \
	docker run --rm --network guardrail-offline \
		-e GUARDRAIL_URL=http://guardrail-bench-svc:8081 \
		-e BENCH_MODE=$(BENCH_MODE) \
		-e BENCH_REPORT=/app/artifacts/guardrail-cpu-bench-$(BENCH_MODE).json \
		-v $(PWD)/artifacts:/app/artifacts \
		$(TEST_IMAGE) python /app/tools/bench_cpu.py --mode $(BENCH_MODE)

bench-accuracy:
	@$(MAKE) bench BENCH_MODE=accuracy MODEL_DIR=$(MODEL_DIR) BENCH_CPUS=$(BENCH_CPUS)

bench-perf:
	@$(MAKE) bench BENCH_MODE=perf MODEL_DIR=$(MODEL_DIR) BENCH_CPUS=$(BENCH_CPUS)

bench-holdout: build
	@test -d "$(MODEL_DIR)" || (echo "MODEL_DIR missing: $(MODEL_DIR) — run make preload or pass MODEL_DIR=..." && exit 1)
	@docker build -q -f Dockerfile.test -t $(TEST_IMAGE) .
	@mkdir -p artifacts
	@docker network inspect guardrail-offline >/dev/null 2>&1 || docker network create --internal guardrail-offline >/dev/null
	@docker rm -f guardrail-bench-svc >/dev/null 2>&1 || true
	@docker run -d --name guardrail-bench-svc \
		--network guardrail-offline \
		--read-only --tmpfs /tmp \
		--cpus=$(BENCH_CPUS) --memory=6g \
		-e GUARDRAIL_OFFLINE=true \
		-e GUARDRAIL_SEMANTIC_MODE=onnx \
		-e GUARDRAIL_MODEL_DIR=/models \
		-e GUARDRAIL_EMBEDDING_MODEL="$${GUARDRAIL_EMBEDDING_MODEL:-}" \
		-e GUARDRAIL_INTRA_THREADS=2 \
		-e GUARDRAIL_POOL_WORKERS=4 \
		-e GUARDRAIL_MAX_CONCURRENCY=8 \
		-e GUARDRAIL_SEMANTIC_TIMEOUT_MS=$${GUARDRAIL_SEMANTIC_TIMEOUT_MS:-240} \
		-v $(MODEL_DIR):/models:ro \
		$(IMAGE) >/dev/null
	@set -e; \
	trap 'docker rm -f guardrail-bench-svc >/dev/null 2>&1 || true' EXIT; \
	printf "waiting for offline guardrail /readyz"; \
	for i in $$(seq 1 60); do \
		docker run --rm --network guardrail-offline $(TEST_IMAGE) \
			python -c "import httpx,sys; sys.exit(0 if httpx.get('http://guardrail-bench-svc:8081/readyz', timeout=2).status_code==200 else 1)" \
			>/dev/null 2>&1 && break; \
		printf "."; sleep 1; \
	done; echo; \
	docker run --rm --network guardrail-offline \
		-e GUARDRAIL_URL=http://guardrail-bench-svc:8081 \
		-e HOLDOUT_REPORT=/app/artifacts/guardrail-holdout.json \
		-v $(PWD)/artifacts:/app/artifacts \
		$(TEST_IMAGE) python /app/tools/holdout_eval.py

check:
	@docker build -q -f Dockerfile.test -t $(TEST_IMAGE) .
	@docker run --rm $(TEST_IMAGE) python -m compileall -q src tests tools

