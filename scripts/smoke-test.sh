#!/usr/bin/env bash
# Smoke test an engine image on a DGX Spark. Needs a GPU, so this does not run
# in GitHub CI; run it by hand (or from a self-hosted runner) after a build.
#
#   scripts/smoke-test.sh engines/vllm  [IMAGE_REF] [MODEL]
#   scripts/smoke-test.sh engines/sglang [IMAGE_REF] [MODEL]
#   scripts/smoke-test.sh engines/vllm-omni [IMAGE_REF] [MODEL]
#   SMOKE_KIND=speech scripts/smoke-test.sh engines/vllm-omni
#   scripts/smoke-test.sh engines/ace-step [IMAGE_REF]
#   scripts/smoke-test.sh engines/sglang-clef [IMAGE_REF]
#   scripts/smoke-test.sh engines/laya [IMAGE_REF]
#
# Starts an idle container the way Spark Pulse does, execs the engine's serve
# command with a small model, waits for the readiness endpoint, hits
# /v1/models and one request of the kind the engine serves (a chat completion,
# or one picture for an engine whose `capabilities.serves` says image), then
# tears down. An engine that serves both pictures and video is asked for a
# picture; SMOKE_KIND=video asks it for a short clip instead (create, poll,
# fetch), which takes minutes. SMOKE_KIND=speech, transcription or music asks
# an engine that claims the kind for a sentence spoken, a recording written
# down, or a short instrumental; an engine that claims nothing else is asked
# for its own kind without SMOKE_KIND. An engine that serves `decision` is
# asked one choice and one yes/no question about one state at /v1/systemone.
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
  *" speech "*) KIND=speech ;;
  *" transcription "*) KIND=transcription ;;
  *" music "*) KIND=music ;;
  *" decision "*) KIND=decision ;;
  *) KIND=none ;;
esac
ENGINE=$(py 'e["engine"]')
VARIANT=$(py 'e["variant"]')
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
  speech) DEFAULT_MODEL=Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
          [ "$VARIANT" = voxcpm ] && DEFAULT_MODEL=openbmb/VoxCPM2 ;;
  transcription) DEFAULT_MODEL=openai/whisper-large-v3-turbo ;;
  music) DEFAULT_MODEL=MiniMaxAI/MiniMax-Music3
         [ "$ENGINE" = ace-step ] && DEFAULT_MODEL=ACE-Music/Ace-Step1.5 ;;
  decision) DEFAULT_MODEL=Cloudflare/clef-flash
            [ "$ENGINE" = laya ] && DEFAULT_MODEL=convaiinnovations/laya ;;
  *) DEFAULT_MODEL= ;;
esac
# vLLM-Omni's speech and music models run as two stages, and each takes its
# share of the GPU from the model's deploy file: 0.3 and 0.3 for Qwen3-TTS,
# about 72 GB of a GB10 for a 1.7B model. The defaults below are the shares the
# runs in engines/vllm-omni/engine.yaml used; EXTRA_ARGS replaces them. The
# JSON is single-quoted because the command line is run by `bash -c`.
if [ -z "${EXTRA_ARGS+x}" ] && [ "$ENGINE" = vllm-omni ]; then
  case "${3:-$DEFAULT_MODEL}" in
    Qwen/Qwen3-TTS-*) EXTRA_ARGS="--stage-overrides '{\"0\":{\"gpu_memory_utilization\":0.08},\"1\":{\"gpu_memory_utilization\":0.08}}'" ;;
    MiniMaxAI/MiniMax-Music3) EXTRA_ARGS="--stage-overrides '{\"0\":{\"gpu_memory_utilization\":0.35},\"1\":{\"gpu_memory_utilization\":0.25}}'" ;;
  esac
fi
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

# An engine that declares no models endpoint has none (laya-serve).
MODELS_PATH=$(py 'e["runtime"].get("models_endpoint","")')
if [ -n "$MODELS_PATH" ]; then
  echo "== $MODELS_PATH"
  curl -fsS "http://127.0.0.1:$PORT$MODELS_PATH" | python3 -m json.tool | head -20
fi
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
speech)
  # One sentence as WAV. A model with named voices lists them, and the first
  # is used; one without answers that list empty and takes no voice.
  SERVED=$(curl -fsS "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  VOICE=$(curl -fsS "http://127.0.0.1:$PORT/v1/audio/voices" 2>/dev/null | python3 -c 'import json,sys
try:
    v = json.load(sys.stdin).get("voices") or []
    print(v[0] if isinstance(v[0], str) else v[0].get("name", ""))
except Exception:
    print("")' || true)
  echo "== speech ($SERVED${VOICE:+, voice $VOICE})"
  WAV=$(mktemp --suffix=.wav)
  curl -fsS -o "$WAV" "http://127.0.0.1:$PORT/v1/audio/speech" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"input\":\"A red fox sat on a wooden bench in the snow.\",\"response_format\":\"wav\"${VOICE:+,\"voice\":\"$VOICE\"}}"
  [ "$(head -c 4 "$WAV")" = RIFF ] || { echo "not a WAV"; head -c 300 "$WAV"; exit 1; }
  echo "$(stat -c %s "$WAV") bytes of WAV"; rm -f "$WAV"
  ;;
transcription)
  # A recording to write down: SMOKE_AUDIO if given, else three seconds of a
  # tone made here, which checks the request path and the decoder rather than
  # the words (the text may well be empty).
  SERVED=$(curl -fsS "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  AUDIO="${SMOKE_AUDIO:-}"
  if [ -z "$AUDIO" ]; then
    AUDIO=$(mktemp --suffix=.wav)
    python3 - "$AUDIO" <<'PY'
import math, struct, sys, wave
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
    w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / 16000))) for i in range(48000)))
PY
  fi
  echo "== transcription ($SERVED, $(basename "$AUDIO"))"
  curl -fsS "http://127.0.0.1:$PORT/v1/audio/transcriptions" -F "file=@$AUDIO" --form-string "model=$SERVED" \
    | python3 -c 'import json,sys; r=json.load(sys.stdin); print("text:", repr(r["text"][:200]))'
  ;;
music)
  T0=$SECONDS
  if [ "$ENGINE" = ace-step ]; then
    # A job: release, poll, fetch. The first request also loads the models,
    # about 80 s on a GB10 before the 10 s of music are made.
    echo "== music (ACE-Step job)"
    TASK=$(curl -fsS "http://127.0.0.1:$PORT/release_task" -H 'Content-Type: application/json' \
      -d '{"prompt":"calm acoustic guitar, warm, slow","lyrics":"[Instrumental]","audio_duration":10,"inference_steps":8,"thinking":false,"audio_format":"wav","batch_size":1}' \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["task_id"])')
    echo "task $TASK"
    for ((i=0; i<${MUSIC_TIMEOUT:-900}; i+=5)); do
      ITEM=$(curl -fsS "http://127.0.0.1:$PORT/query_result" -H 'Content-Type: application/json' -d "{\"task_id_list\":[\"$TASK\"]}")
      STATUS=$(echo "$ITEM" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["status"])')
      [ "$STATUS" = 1 ] || [ "$STATUS" = 2 ] && break
      sleep 5
    done
    [ "$STATUS" = 1 ] || { echo "music job ended as: $STATUS"; echo "$ITEM" | head -c 600; "$TOOL" logs "$NAME" | tail -50; exit 1; }
    FILE=$(echo "$ITEM" | python3 -c 'import json,sys; print(json.loads(json.load(sys.stdin)["data"][0]["result"])[0]["file"])')
    WAV=$(mktemp --suffix=.wav)
    case "$FILE" in http*) URL="$FILE" ;; *) URL="http://127.0.0.1:$PORT$FILE" ;; esac
    curl -fsS -o "$WAV" "$URL"
  else
    # One request, the song whole when it is done: the lyrics are `input`,
    # the description `instructions`. A short instrumental.
    SERVED=$(curl -fsS "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
    echo "== music ($SERVED)"
    WAV=$(mktemp --suffix=.wav)
    curl -fsS -o "$WAV" --max-time "${MUSIC_TIMEOUT:-900}" "http://127.0.0.1:$PORT/v1/audio/speech" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$SERVED\",\"input\":\"[Instrumental]\",\"instructions\":\"calm acoustic guitar, warm, slow\",\"response_format\":\"wav\",\"max_new_tokens\":300}"
  fi
  [ "$(head -c 4 "$WAV")" = RIFF ] || { echo "not a WAV"; head -c 300 "$WAV"; exit 1; }
  echo "$(stat -c %s "$WAV") bytes of WAV after $((SECONDS - T0))s"; rm -f "$WAV"
  ;;
decision)
  # One state, two questions in one request: a choice among three and a
  # yes/no statement. The answer is probabilities, nothing generated.
  echo "== decision ($MODEL)"
  curl -fsS "http://127.0.0.1:$PORT/v1/systemone" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL\",\"state\":\"I loved this film, a joy from start to finish.\",\"questions\":{\"kind\":{\"type\":\"choice\",\"instructions\":\"What is this text?\",\"criteria\":{\"review\":\"a film review\",\"recipe\":\"a recipe\",\"news\":\"a news report\"}},\"positive\":{\"type\":\"noul\",\"instructions\":\"The review is positive.\"}}}" \
    | python3 -c 'import json,sys; a=json.load(sys.stdin)["answers"]; print("choice:", a["kind"]["choice"], a["kind"]["probabilities"]); print("noul:", a["positive"]["noul"])'
  ;;
*)
  echo "== no request sent: this script has none for an engine that serves $SERVES"
  ;;
esac
echo "== PASS $IMAGE"
