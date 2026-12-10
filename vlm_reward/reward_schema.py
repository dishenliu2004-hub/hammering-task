"""VLM 自定义数学程序及仿生抓持引导的 Structured Outputs 契约。"""

PROGRAM_VERSION = "3.0"


def _definitions(**fields):
    return {"type": "array", "items": {"type": "object", "additionalProperties": False,
            "required": list(fields), "properties": fields}}


def _prior_schema():
    return {
        "type": "object", "additionalProperties": False,
        "required": ["u_mean_RL", "u_sigma_RL", "closing_axis_O"],
        "properties": {
            "u_mean_RL": {"type": "number"},
            "u_sigma_RL": {"type": "number"},
            "closing_axis_O": {"type": "array", "minItems": 3, "maxItems": 3,
                               "items": {"type": "number"}},
        },
    }


def _recipe_schema(**fields):
    string = {"type": "string"}
    properties = {
        **fields,
        "mapping_prior": _prior_schema(),
        "operators": _definitions(name=string, parameters={"type": "array", "items": string}, expression=string),
        "metrics": _definitions(name=string, expression=string),
        "reward": string,
        "rationale": {"type": "string", "maxLength": 1200},
    }
    return {"type": "object", "additionalProperties": False,
            "required": list(properties), "properties": properties}


def design_schema(_gripper_keypoint_count=None):
    return _recipe_schema(grasp_guidance={"type": "string", "maxLength": 1200})


def reflection_schema():
    return _recipe_schema(
        evaluation={
            "type": "object", "additionalProperties": False,
            "required": ["bionic", "task"],
            "properties": {name: {"type": "string", "maxLength": 1200} for name in ("bionic", "task")},
        },
        update_reward={"type": "boolean"},
    )
