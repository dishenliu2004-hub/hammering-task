"""对离线 Episode 分组统计，复用 Responses API 追加结构化先验知识。"""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
import yaml

from vlm_reward.api_client import design
from vlm_reward.rgbd_context import image_input, rgbd_inputs

from .features import (extract_features, group_episodes, representative_episodes,
                       retrieval_features, statistics, validation_status)
from .schema import SCHEMA_VERSION, extraction_schema

ROOT = Path(__file__).resolve().parent


def visual_inputs(episodes, directory, max_images):
    images, evidence = [], []
    for episode in representative_episodes(episodes, len(episodes)):
        for item in episode["visual_evidence"]:
            if len(images) == max_images:
                return images, evidence
            if item["kind"] in ("stage", "initial_rgb"):
                with Image.open(directory / item["path"]) as photo:
                    images.append(image_input(photo.convert("RGB")))
                evidence.append(dict(episode_id=episode["episode_id"], image_index=len(images) - 1, **item))
            elif item["kind"] == "initial_depth":
                context_item = next(value for value in episode["visual_evidence"] if value["kind"] == "scene_context")
                context_path = directory / context_item["path"]
                scene = json.loads(context_path.read_text())
                depth = np.load(directory / item["path"])
                measured = depth[depth > 0]
                metadata, rgbd = rgbd_inputs(scene, context_path.parent,
                                             (float(measured.min()), float(measured.max())))
                images.append(rgbd[1])
                evidence.append(dict(episode_id=episode["episode_id"], image_index=len(images) - 1,
                                     depth_visualization=metadata["depth_visualization"], **item))
    return images, evidence


def assemble_prior(result, by_id, generation, prior_id):
    """每条知识的统计、覆盖工具及验证状态只根据其真实支持样本计算。"""
    support_ids = list(dict.fromkeys(result["supporting_episode_ids"]))
    counterexample_ids = list(dict.fromkeys(result["counterexample_episode_ids"]))
    supporting = [by_id[episode_id] for episode_id in support_ids]
    counters = [by_id[episode_id] for episode_id in counterexample_ids]
    counts = statistics(supporting)
    counts.update(supporting_count=len(supporting), counterexample_count=len(counters))
    evidence_tools = sorted({episode["tool"]["tool_id"] for episode in supporting})
    transferable = result["knowledge_level"] != "tool_instance"
    return dict(
        **{key: value for key, value in result.items() if key not in
           ("supporting_episode_ids", "counterexample_episode_ids", "task_family")},
        schema_version=SCHEMA_VERSION, prior_id=prior_id,
        task_family=supporting[0]["source"]["task_family"],
        supporting_episode_ids=support_ids, counterexample_episode_ids=counterexample_ids,
        statistics=counts, evidence_tool_ids=evidence_tools,
        validation_status=validation_status(supporting),
        transfer_status="hypothesis" if transferable and len(evidence_tools) == 1 else "supported",
        retrieval_features=retrieval_features(supporting), generation=generation,
    )


def extract(input_dir, config_file):
    config = yaml.safe_load(config_file.read_text())
    episodes = [json.loads(line) for line in (input_dir / "episodes.jsonl").read_text().splitlines()]
    for episode in episodes:
        episode["features"] = extract_features(episode, episode["tool"]["profile"])
    manifest_path = input_dir / "knowledge_manifest.json"
    analyzed = set(json.loads(manifest_path.read_text())["analyzed_episode_ids"]) if manifest_path.exists() else set()
    extraction_id = uuid4().hex
    prior_file = input_dir / "prior_knowledge.jsonl"
    prompt = (ROOT / config["prompt"]).read_text()
    with prior_file.open("a") as stream:
        for group_index, group in enumerate(group_episodes(episodes)):
            pending = [episode for episode in group if episode["episode_id"] not in analyzed]
            if not pending:
                continue
            historical = [episode for episode in group if episode["episode_id"] in analyzed]
            history_count = min(len(historical), config["batch_size"] // 2)
            history = representative_episodes(historical, history_count) if history_count else []
            ordered = representative_episodes(pending, len(pending))
            batch_size = config["batch_size"] - len(history)
            for first in range(0, len(ordered), batch_size):
                batch = history + ordered[first:first + batch_size]
                by_id = {episode["episode_id"]: episode for episode in batch}
                images, image_evidence = visual_inputs(batch, input_dir, config["max_images"])
                context = dict(
                    group_statistics=statistics(group), batch_statistics=statistics(batch),
                    profiles=list({episode["tool"]["profile_id"]: episode["tool"]["profile"]
                                   for episode in batch}.values()),
                    episodes=[dict(episode_id=episode["episode_id"],
                                   source=episode["source"], tool_id=episode["tool"]["tool_id"],
                                   geometry=episode["tool"]["geometry_features"],
                                   features=episode["features"], grasp=episode["grasp"],
                                   scene=episode["scene"], outcome=episode["outcome"])
                              for episode in batch], image_evidence=image_evidence,
                )
                result, response_id = design(config, prompt, context, images,
                    schema=extraction_schema(list(by_id)), name="tool_grasp_priors")
                generation = dict(model=config["model"], response_id=response_id,
                                  extraction_id=extraction_id, analyzed_episode_ids=list(by_id))
                for index, item in enumerate(result["priors"]):
                    prior_id = f"prior_{extraction_id}_{group_index}_{first}_{index}"
                    prior = assemble_prior(item, by_id, generation, prior_id)
                    stream.write(json.dumps(prior, ensure_ascii=False) + "\n")
                stream.flush()
                analyzed.update(by_id)
                print(f"Extracted group={group_index}, episodes={len(batch)}, priors={len(result['priors'])}", flush=True)
    priors = [json.loads(line) for line in prior_file.read_text().splitlines()]
    manifest = dict(
        schema_version=SCHEMA_VERSION, source_dataset=str((input_dir / "episodes.jsonl").resolve()),
        source_checkpoint=sorted({episode["source"]["checkpoint"] for episode in episodes}),
        tool_ids=sorted({episode["tool"]["tool_id"] for episode in episodes}),
        tool_families=sorted({episode["tool"]["tool_family"] for episode in episodes}),
        task_families=sorted({episode["source"]["task_family"] for episode in episodes}),
        episode_count=len(episodes), prior_count=len(priors),
        unique_tool_count=len({episode["tool"]["tool_id"] for episode in episodes}),
        validation_status=validation_status(episodes), analyzed_episode_ids=sorted(analyzed),
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Knowledge: {prior_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/prior.yaml")
    args = parser.parse_args()
    extract(args.input_dir, args.config)


if __name__ == "__main__":
    main()
