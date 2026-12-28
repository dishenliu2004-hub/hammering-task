"""奖励设计使用的 Responses API。"""

from contextlib import nullcontext
import json
import os
import socket
import sys
import time
import uuid

from openai import OpenAI


def _local_response(address, prompt, context, images, schema, name=None, validate_submission=None):
    """Serve one in-memory request over a private Linux abstract Unix socket."""
    import threading
    from jsonschema import ValidationError
    from jsonschema.validators import validator_for

    def encode(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()

    inputs = {b"prompt": prompt.encode(), b"context": encode(context), b"schema": encode(schema)}
    inputs.update({str(i).encode(): encode(img) for i, img in enumerate(images)})
    response_id = "local_" + uuid.uuid4().hex
    validator = validator_for(schema)(schema)
    seen = set()
    lock = vars(_local_response).setdefault("_lock", threading.Lock())
    with lock, socket.socket(socket.AF_UNIX) as listener:
        listener.bind("\0" + address)
        listener.listen()
        label = f" name={name}" if name else ""
        print(f"[local-vlm] {response_id}{label} context_bytes={len(inputs[b'context'])} "
              f"images={len(images)}", flush=True)
        while True:
            conn, _ = listener.accept()
            with conn:
                try:
                    with conn.makefile("rb") as stream:
                        key = stream.readline(64).strip()
                        if key == b"submit":
                            if seen != inputs.keys():
                                conn.sendall(b"Missing inputs")
                                continue
                            output = stream.read().decode()
                            try:
                                result = json.loads(output, parse_constant=lambda x: int(x))
                                validator.validate(result)
                                if validate_submission is not None:
                                    validate_submission(result)
                            except (ValueError, OverflowError, ValidationError) as exc:
                                conn.sendall(str(exc).encode())
                                continue
                            conn.sendall(b"accepted")
                            print(f"[local-vlm] {response_id} delivered={len(seen)}", flush=True)
                            return output, response_id
                        if key in inputs:
                            conn.sendall(inputs[key])
                            seen.add(key)
                        else:
                            conn.sendall(b"Unknown input")
                except (BrokenPipeError, ConnectionResetError):
                    continue


def design(config, prompt, context, images, *, schema, name, validate=None, request_retries=0,
           validate_submission=None):
    """本地提交校验失败时保留当前请求，交付后的 validate 失败时重新发起请求。"""
    address = os.environ.get("CODEX_VLM_SOCKET")
    with (nullcontext() if address else OpenAI(max_retries=request_retries)) as client:
        for attempt in range(1, 4):
            if address:
                output_text, response_id = _local_response(address, prompt, context, images, schema, name,
                                                           validate_submission=validate_submission)
                raw = dict(id=response_id, status="completed", output_text=output_text)
            else:
                response = client.responses.create(
                    model=config["model"],
                    max_output_tokens=config["max_output_tokens"],
                    input=[dict(role="system", content=prompt), dict(role="user", content=[
                        dict(type="input_text", text=json.dumps(context, ensure_ascii=False, separators=(",", ":"))), *images])],
                    text={"format": {
                        "type": "json_schema",
                        "name": name,
                        "strict": True,
                        "schema": schema,
                    }},
                )
                raw = response.model_dump(mode="json")
                output_text, response_id = response.output_text, response.id
            status = raw.get("status")
            details = raw.get("incomplete_details") or {}
            refusal = any(part.get("type") == "refusal"
                          for item in (raw.get("output") or [])
                          for part in (item.get("content") or []))
            try:
                if status not in (None, "completed") or raw.get("error") or refusal:
                    raise ValueError("响应未完成、被拒绝或包含服务端错误")
                result = json.loads(output_text)
                if not isinstance(result, dict):
                    raise ValueError("响应 JSON 必须是对象")
                if not address and validate_submission is not None:
                    validate_submission(result)
                if validate is not None:
                    validate(result)
                return result, response_id
            except (ValueError, TypeError, SyntaxError) as exc:
                model = (config or {}).get("model", "codex-local")
                message = (f"VLM 响应无法用作 JSON: model={model}, id={response_id}, "
                           f"status={status}, incomplete_details={details}, "
                           f"usage={raw.get('usage')}, output_text={(output_text or '')[:200]!r}")
                if details.get("reason") == "max_output_tokens":
                    raise RuntimeError(message + "; 输出预算耗尽，请增大 max_output_tokens 后续跑") from exc
                if attempt == 3 or refusal or status not in (None, "completed") or raw.get("error"):
                    raise RuntimeError(message) from exc
                print(f"{message}; 将重试 ({attempt}/2)", file=sys.stderr, flush=True)
                time.sleep(attempt)
