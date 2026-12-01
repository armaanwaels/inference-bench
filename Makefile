.PHONY: loadgen matrix smoke bench report mock test lint

loadgen:           ## build the load generator for the Modal container
	GOOS=linux GOARCH=amd64 go build -o build/loadgen-linux-amd64 ./cmd/loadgen

matrix:            ## print the run matrix and the cost estimate, spends nothing
	uv run python bench/matrix.py

smoke: loadgen     ## build every Modal image and check it on CPU, about one cent
	uv run modal run bench/modal_app.py::smoke

bench: loadgen     ## run the whole matrix on Modal, then write the report
	uv run modal run bench/modal_app.py::main --confirm
	$(MAKE) report

report:            ## regenerate results/summary.md and the chart from results/
	uv run python bench/report.py

mock:              ## start the scripted mock server on 127.0.0.1:8000, MOCK_ARGS="--script FILE" adds a script
	uv run python bench/mock_server.py $(MOCK_ARGS)

test:
	go test ./...
	uv run pytest -q

lint:
	go vet ./...
	gofmt -l cmd internal
	uv run ruff check .
	uv run ruff format --check .
