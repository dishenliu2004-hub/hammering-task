"""VLM 自定义数学程序及仿生映射的 Structured Outputs 契约。"""

PROGRAM_VERSION = "3.0"


def _definitions(**fields):
    return {"type": "array", "items": {"type": "object", "additionalProperties": False,
            "required": list(fields), "properties": fields}}


def _recipe_schema(**fields):
    string = {"type": "string"}
    properties = {
        "operators": _definitions(name=string, parameters={"type": "array", "items": string}, expression=string),
        "metrics": _definitions(name=string, expression=string),
        "reward": string,
        "rationale": {"type": "string", "maxLength": 300},
        **fields,
    }
    return {"type": "object", "additionalProperties": False,
            "required": list(properties), "properties": properties}


def design_schema(gripper_keypoint_count):
    vector = {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}
    hand_joint = {"type": "integer", "enum": list(range(21))}
    mapping = {
        "type": "object", "additionalProperties": False,
        "required": ["load_bearing_joints", "joint_correspondences", "rotation_OG",
                     "base_pos_O_m", "u_sigma_RL"],
        "properties": {
            "load_bearing_joints": {"type": "array", "minItems": 1, "items": {
                "type": "object", "additionalProperties": False,
                "required": ["hand_joint_index", "role", "evidence"], "properties": {
                    "hand_joint_index": hand_joint,
                    "role": {"type": "string"}, "evidence": {"type": "string"},
                },
            }},
            "joint_correspondences": {"type": "array", "minItems": 1, "items": {
                "type": "object", "additionalProperties": False,
                "required": ["hand_joint_indices", "gripper_keypoint_index", "role"], "properties": {
                    "hand_joint_indices": {"type": "array", "minItems": 1, "items": hand_joint},
                    "gripper_keypoint_index": {"type": "integer", "enum": list(range(gripper_keypoint_count))},
                    "role": {"type": "string"},
                },
            }},
            "rotation_OG": {"type": "array", "minItems": 3, "maxItems": 3, "items": vector},
            "base_pos_O_m": vector,
            "u_sigma_RL": {"type": "number"},
        },
    }
    schema = _recipe_schema()
    schema["properties"] = {"bionic_mapping": mapping, **schema["properties"]}
    schema["required"].insert(0, "bionic_mapping")
    return schema


def reflection_schema():
    schema = _recipe_schema(mapping_prior={
        "type": "object", "additionalProperties": False,
        "required": ["u_mean_RL", "u_sigma_RL", "closing_axis_O"], "properties": {
            "u_mean_RL": {"type": "number"},
            "u_sigma_RL": {"type": "number"},
            "closing_axis_O": {"type": "array", "minItems": 3, "maxItems": 3,
                               "items": {"type": "number"}},
        },
    })
    schema["properties"] = {"evaluation": {
        "type": "object", "additionalProperties": False,
        "required": ["bionic", "task"], "properties": {
            name: {"type": "string", "maxLength": 300} for name in ("bionic", "task")},
    }, **schema["properties"]}
    schema["required"].insert(0, "evaluation")
    return schema
