"""Start the frozen server on a model and check what Spark Pulse relies on.

    python smoke_test.py <program> <model id in the local cache>
"""

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

PORT = 18097


def ask(path, body=None):
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            return reply.status, reply.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()
    except OSError:
        return 0, ""


def chat(model, **more):
    messages = [{"role": "user", "content": "Name a planet."}]
    return ask(
        "/v1/chat/completions",
        {"model": model, "messages": messages, "max_tokens": 16, **more},
    )


def main(program, model):
    argv = [program, "--host", "127.0.0.1", "--port", str(PORT), "--model"]

    absent = subprocess.run([*argv, "nobody/no-such-model"], timeout=120)
    assert absent.returncode == 1, "a model that is not there must end the server"

    process = subprocess.Popen([*argv, model])
    try:
        seen, deadline = [], time.time() + 300
        while time.time() < deadline and process.poll() is None:
            status = ask("/health")[0]
            if status not in seen:
                seen.append(status)
            if status == 200:
                break
            time.sleep(0.02)
        print("health:", seen)
        assert seen[-1] == 200, "never became healthy"
        started = time.time()
        status, body = chat(model)
        assert status == 200 and json.loads(body)["usage"]["completion_tokens"] > 0
        print(f"first answer after {time.time() - started:.2f}s")

        listed = json.loads(ask("/v1/models")[1])["data"]
        assert [m["id"] for m in listed] == [model], listed
        for refused in (chat("mlx-community/other"), chat(model, adapters="/tmp/a")):
            assert refused[0] == 404 and "one model" in refused[1], refused
        assert chat("default_model")[0] == 200
        assert chat(model)[0] == 200, "its own model must outlive a refusal"
        assert "data: [DONE]" in chat(model, stream=True)[1]
    finally:
        process.terminate()
        process.wait(30)
    print("ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
