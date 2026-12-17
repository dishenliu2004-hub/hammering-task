"""读取全部 active 知识内容，供现有 VLM 请求判断适用性。"""

import argparse
import json
from pathlib import Path

from .schema import PRIOR_SCHEMA


def prior_content(prior):
    return {key: prior[key] for key in PRIOR_SCHEMA["properties"] if key in prior}


def read_priors(knowledge_file):
    """按类别展开集合，兼容旧版逐条记录。"""
    with Path(knowledge_file).open() as stream:
        for line in stream:
            row = json.loads(line)
            if "knowledge" in row:
                for item in row["knowledge"]:
                    yield dict(observed_pattern=row["observed_pattern"], **item)
            else:
                yield row


def retrieve_priors(knowledge_file):
    """仅返回有效知识的内容，保持下游列表接口。"""
    return dict(retrieved_priors=[prior_content(prior) for prior in read_priors(knowledge_file)
                                 if prior.get("status", "active") == "active"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knowledge", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(retrieve_priors(args.knowledge), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
