"""奖励设计使用的 Responses API。"""

import json
from pathlib import Path
import sys
import time

from openai import OpenAI


def design(config, prompt, context, images, *, schema, name, diagnostic_path=None, validate=None):
    with OpenAI(max_retries=0) as client:
        for attempt in range(1, 4):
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
            status = raw.get("status")
            details = raw.get("incomplete_details") or {}
            refusal = any(part.get("type") == "refusal"
                          for item in (raw.get("output") or [])
                          for part in (item.get("content") or []))
            try:
                if status not in (None, "completed") or raw.get("error") or refusal:
                    raise ValueError("响应未完成、被拒绝或包含服务端错误")
                result = json.loads(response.output_text)
                if not isinstance(result, dict):
                    raise ValueError("响应 JSON 必须是对象")
                if validate is not None:
                    validate(result)
                return result, response.id
            except (ValueError, TypeError, SyntaxError) as exc:
                message = (f"VLM 响应无法用作 JSON: model={config['model']}, id={response.id}, "
                           f"status={status}, incomplete_details={details}, "
                           f"usage={raw.get('usage')}, output_text={(response.output_text or '')[:200]!r}")
                if diagnostic_path is not None:
                    path = Path(diagnostic_path)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path = path.with_name(f"{path.stem}.attempt_{attempt}.{time.time_ns()}{path.suffix}")
                    path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    message += f"; 原始响应: {path}"
                if details.get("reason") == "max_output_tokens":
                    raise RuntimeError(message + "; 输出预算耗尽，请增大 max_output_tokens 后续跑") from exc
                if attempt == 3 or refusal or status not in (None, "completed") or raw.get("error"):
                    raise RuntimeError(message) from exc
                print(f"{message}; 将重试 ({attempt}/2)", file=sys.stderr, flush=True)
                time.sleep(attempt)
