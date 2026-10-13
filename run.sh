#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

IMAGE="iris-flask-ml:latest"
PORT=5000
PY="${PY:-python}"

case "${1:-help}" in

  train)
    (cd kod && "$PY" train_model.py)
    ;;

  test)
    (cd kod && "$PY" -m pytest test_ml.py test_api.py -q)
    ;;

  build)
    docker build -t "$IMAGE" .
    ;;

  up)
    docker rm -f iris-ml >/dev/null 2>&1 || true
    docker run -d --name iris-ml -p ${PORT}:5000 "$IMAGE"
    sleep 2
    docker logs iris-ml
    ;;

  smoke)
    curl -s http://127.0.0.1:${PORT}/health; echo
    curl -s -X POST http://127.0.0.1:${PORT}/api/predict \
      -H "Content-Type: application/json" \
      -d '{"features": [5.1, 3.5, 1.4, 0.2]}'; echo
    ;;

  stop)
    docker rm -f iris-ml >/dev/null 2>&1 || true
    ;;

  compose)
    docker compose up --build -d
    sleep 3
    docker compose logs
    ;;

  all)
    bash run.sh train
    bash run.sh test
    bash run.sh build
    bash run.sh up
    bash run.sh smoke
    ;;

  *)
    echo "Uzycie: bash run.sh {train|test|build|up|smoke|stop|compose|all}"
    ;;
esac
