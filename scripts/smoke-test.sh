#!/usr/bin/env bash
# Smoke test an engine image on a DGX Spark. Needs a GPU, so this does not run
# in GitHub CI; run it by hand (or from a self-hosted runner) after a build.
#
#   scripts/smoke-test.sh engines/vllm  [IMAGE_REF] [MODEL]
#   scripts/smoke-test.sh engines/sglang [IMAGE_REF] [MODEL]
#   scripts/smoke-test.sh engines/vllm-omni [IMAGE_REF] [MODEL]
#
# Starts an idle container the way Spark Pulse does, execs the engine's serve
# command with a small model, waits for the readiness endpoint, hits
# /v1/models and one request of the kind the engine serves (a chat completion,
# or one picture for an engine whose `capabilities.serves` says image), then
# tears down. An engine that serves both pictures and video is asked for a
# picture; SMOKE_KIND=video asks it for a short clip instead (create, poll,
# fetch), which takes minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
TOOL="${CONTAINER_TOOL:-$(command -v docker >/dev/null 2>&1 && echo docker || echo podman)}"

ENGINE_DIR="${1:?engine dir}"
YAML="$ENGINE_DIR/engine.yaml"
IMAGE="${2:-$(python3 scripts/build_args.py "$YAML" --get tag)}"
NAME="spark-pulse-smoke-$$"
TIMEOUT="${TIMEOUT:-900}"

py() { python3 -c "import yaml,sys; e=yaml.safe_load(open('$YAML')); print($1)"; }
# What the engine is launched for. Unsaid is chat, as Spark Pulse reads it,
# and it decides both the default model and the request sent at the end: a
# chat completion against a diffusion server is a 404, not a smoke test.
SERVES=$(py '" ".join(e.get("capabilities",{}).get("serves") or ["chat"])')
case " $SERVES " in
  *" chat "*) KIND=chat ;;
  *" image "*) KIND=image ;;
  *" video "*) KIND=video ;;
  *) KIND=none ;;
esac
# The caller may pick among the kinds the engine claims, and only those.
if [ -n "${SMOKE_KIND:-}" ]; then
  case " $SERVES " in
    *" $SMOKE_KIND "*) KIND=$SMOKE_KIND ;;
    *) echo "this engine serves $SERVES, not $SMOKE_KIND"; exit 2 ;;
  esac
fi
case "$KIND" in
  chat) DEFAULT_MODEL=Qwen/Qwen2.5-0.5B-Instruct ;;
  image) DEFAULT_MODEL=black-forest-labs/FLUX.2-klein-4B ;;
  video) DEFAULT_MODEL=Wan-AI/Wan2.2-TI2V-5B-Diffusers ;;
  *) DEFAULT_MODEL= ;;
esac
MODEL="${3:-${DEFAULT_MODEL:?this engine serves $SERVES: name a model}}"
SERVE=$(py 'e["runtime"]["serve"]')
MODEL_ARG=$(py 'e["runtime"].get("model_arg","positional")')
READY=$(py 'e["runtime"]["readiness"]')
# The engine's own port, unless the caller names another: the machine worth
# smoke testing on is usually a Spark that is already serving something, and
# --network host means one busy port is the difference between a test and an
# outage.
PORT="${PORT:-$(py 'e["runtime"]["ports"]["api"]')}"
PRIV=$(py 'str(e["runtime"].get("container",{}).get("privileged",False)).lower()')
KEEP=$(py 'e["runtime"].get("container",{}).get("keepalive","sleep infinity")')
PORT_FLAG=$(py 'e["runtime"].get("param_flags",{}).get("port","--port")')
# An engine that declares no host flag has none: `max serve` binds every
# interface itself and refuses `--host` outright. Defaulting to "--host" here
# invented a flag and failed the launch before the engine was tested at all.
HOST_FLAG=$(py 'e["runtime"].get("param_flags",{}).get("host","")')
# Fixed args the spec wants after the model (`vllm serve <model> --omni`).
SPEC_ARGS=$(py '" ".join(e["runtime"].get("extra_args",[]))')

RUN=("$TOOL" run -d --rm --name "$NAME" --gpus all --network host --ipc=host --entrypoint= \
     -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface")
# Only when there is one. An empty HF_TOKEN is not the same as no token: it
# becomes an `Authorization: Bearer ` header, and the Hub answers 401 to a
# public repository that anonymous access would have served. llama.cpp's
# downloader hits this and reports it as "Invalid username or password", which
# sends you looking for a credential problem that does not exist.
[ -n "${HF_TOKEN:-}" ] && RUN+=(-e "HF_TOKEN=$HF_TOKEN")
if [ "$PRIV" = true ]; then RUN+=(--privileged --ulimit nofile=1048576:1048576)
else RUN+=(--device=/dev/infiniband --ulimit memlock=-1 --shm-size=32g); fi
for m in $(py '" ".join(e["runtime"].get("cache_mounts",[]))'); do
  host="${m/#\~/$HOME}"; mkdir -p "$host"; RUN+=(-v "$host:${m/#\~//root}")
done
for kv in $(py '" ".join(f"{k}={v}" for k,v in e["runtime"].get("env",{}).items())'); do RUN+=(-e "$kv"); done

cleanup() { "$TOOL" rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "== starting idle container from $IMAGE"
"${RUN[@]}" "$IMAGE" $KEEP >/dev/null
"$TOOL" exec "$NAME" cat /workspace/build-metadata.yaml || true

if [ "$MODEL_ARG" = positional ]; then CMD="$SERVE $MODEL"; else CMD="$SERVE $MODEL_ARG $MODEL"; fi
[ -n "$HOST_FLAG" ] && CMD="$CMD $HOST_FLAG 0.0.0.0"
CMD="$CMD $PORT_FLAG $PORT $SPEC_ARGS ${EXTRA_ARGS:-}"
echo "== exec: $CMD"
"$TOOL" exec -d "$NAME" bash -c "$CMD >> /proc/1/fd/1 2>&1"

echo "== waiting for http://127.0.0.1:$PORT$READY (timeout ${TIMEOUT}s)"
for ((i=0; i<TIMEOUT; i+=5)); do
  if curl -fsS "http://127.0.0.1:$PORT$READY" >/dev/null 2>&1; then echo "ready after ${i}s"; break; fi
  if ! "$TOOL" ps -q -f "name=$NAME" | grep -q .; then echo "container died"; "$TOOL" logs "$NAME" | tail -50; exit 1; fi
  sleep 5
done
curl -fsS "http://127.0.0.1:$PORT$READY" >/dev/null || { echo "timeout"; "$TOOL" logs "$NAME" | tail -100; exit 1; }

echo "== /v1/models"
curl -fsS "http://127.0.0.1:$PORT/v1/models" | python3 -m json.tool | head -20
case "$KIND" in
chat)
  echo "== chat completion"
  curl -fsS "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi in three words.\"}],\"max_tokens\":16}" \
    | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["choices"][0]["message"]["content"])'
  ;;
image)
  # The name the server answers to, as it lists it, rather than a guess at
  # what it calls a model nobody named.
  SERVED=$(curl -fsS "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  echo "== image generation ($SERVED)"
  curl -fsS "http://127.0.0.1:$PORT/v1/images/generations" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"A red fox on a wooden bench in the snow\",\"size\":\"1024x1024\",\"response_format\":\"b64_json\"}" \
    | python3 -c 'import json,sys; r=json.load(sys.stdin); print(len(r["data"][0]["b64_json"]), "base64 characters of picture")'
  ;;
video)
  # Three calls: a job is made, polled until it is done, and its mp4 fetched.
  # A form, not JSON, and the same fields on both engines that serve video.
  # 3 s at 20 steps is the shortest clip that was measured: 166 s on a GB10
  # with the default model on vllm-omni. Run on a GB10 for both engines: an mp4
  # after 200 s on vllm-omni and 240 s on sglang-diffusion.
  SERVED=$(curl -fsS "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  echo "== video generation ($SERVED)"
  JOB=$(curl -fsS "http://127.0.0.1:$PORT/v1/videos" --form-string "model=$SERVED" \
    --form-string "prompt=A red fox running across a snowy park toward the camera" \
    -F size=1280x704 -F seconds=3 -F num_inference_steps=20 \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
  echo "job $JOB"
  STATUS=queued
  for ((i=0; i<${VIDEO_TIMEOUT:-1800}; i+=10)); do
    STATUS=$(curl -fsS "http://127.0.0.1:$PORT/v1/videos/$JOB" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("status"))')
    case "$STATUS" in queued|in_progress) sleep 10 ;; *) break ;; esac
  done
  [ "$STATUS" = completed ] || { echo "video job ended as: $STATUS"; "$TOOL" logs "$NAME" | tail -50; exit 1; }
  CLIP=$(mktemp --suffix=.mp4)
  curl -fsS -o "$CLIP" "http://127.0.0.1:$PORT/v1/videos/$JOB/content"
  echo "$(stat -c %s "$CLIP") bytes of mp4 after ${i}s"; rm -f "$CLIP"
  ;;
*)
  echo "== no request sent: this script has none for an engine that serves $SERVES"
  ;;
esac
echo "== PASS $IMAGE"
