"""直接从 ContactPose 和训练缓存组装 VLM 映射输入，不写中间文件。"""

from pathlib import Path

import numpy as np
import yaml

from .contactpose_reader import read_records
from .mapping_encoder import prepare_evidence
from .omnipicker_adapter import gripper_description

ROOT = Path(__file__).resolve().parents[1]


def build_mapping_inputs(data_file, config=ROOT / "mapping/configs/mapping.yaml", gripper_xml=None):
    config = yaml.safe_load(Path(config).read_text())
    source = config["contactpose"]
    frames = yaml.safe_load((ROOT / config["tool_frames"]).read_text())
    record = next(read_records(ROOT / source["root"], source["object_name"],
                               [source["participant_id"]], source["intent"]))
    hand_index = record["hand_sides"].index(source["hand_side"])
    with np.load(data_file) as bank:
        handle_size = bank["handle_size"].mean(axis=0).tolist()
    xml = ROOT / config["gripper_xml"] if gripper_xml is None else Path(gripper_xml)
    return prepare_evidence(record, hand_index, gripper_description(xml),
                            handle_size, frames["contactpose"][source["object_name"]])
