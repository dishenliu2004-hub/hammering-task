"""读取全部 active 知识内容，供现有 VLM 请求判断适用性。"""

import argparse
import json
from pathlib import Path

from .schema import PRIOR_SCHEMA


def retrieve_priors(knowledge_file):
    """兼容旧五字段知识，不向下游传递内部管理字段。"""
    priors = []
    with Path(knowledge_file).open() as stream:
        for line in stream:
            prior = json.loads(line)
            if prior.get("status", "active") == "active":
                priors.append({key: prior[key] for key in PRIOR_SCHEMA["properties"] if key in prior})
    return dict(retrieved_priors=priors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(retrieve_priors(args.knowledge), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
