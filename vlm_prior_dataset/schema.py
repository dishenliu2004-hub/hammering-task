"""数据字段契约和 Responses Structured Outputs；不增加运行时校验层。"""

SCHEMA_VERSION = "1.0"


def object_schema(**properties):
    return dict(type="object", additionalProperties=False,
                required=list(properties), properties=properties)


def array_schema(items, size=None):
    result = dict(type="array", items=items)
    if size is not None:
        result.update(minItems=size, maxItems=size)
    return result


NUMBER = {"type": "number"}
STRING = {"type": "string"}
VECTOR = array_schema(NUMBER, 3)
POSE = object_schema(position_m=VECTOR, quaternion_xyzw=array_schema(NUMBER, 4))
INTEGER = {"type": "integer"}
STRATEGY = object_schema(**{name: STRING for name in (
    "approach_direction_rule", "grasp_region_rule", "depth_adjustment_rule",
    "rotation_adjustment_rule", "candidate_selection_rule")})

# 物理结果完整保留，统一字段只对有单位的漂移和敲击力加上单位。
OUTCOME_FIELDS = (
    "capture", "lift_success", "grasp_before_swing", "hold_fraction", "wrap", "stability",
    "translation_drift_m", "rotation_drift_rad", "drop", "hit_progress", "task_success",
)

EPISODE_SCHEMA = object_schema(
    schema_version=STRING, episode_id=STRING,
    source=object_schema(
        collection_id=STRING, run_id=STRING, checkpoint=STRING, data_file=STRING,
        split=dict(type="string", enum=["train", "eval"]), stage=STRING,
        reward_recipe={"type": ["string", "null"]}, episode_index=INTEGER,
        source_type=STRING, trajectory_type=STRING, tool_id=STRING, tool_family=STRING, task_family=STRING),
    scene=object_schema(
        scene_id=INTEGER, tool_pose_world=POSE, support_pose_world=POSE, tool_pose_in_support_frame=POSE,
        support_geometry={"type": "object"}, camera_intrinsics=array_schema(NUMBER, 4), camera_pose_world=POSE),
    tool=object_schema(
        tool_id=STRING, tool_family=STRING, tool_subfamily=STRING, task_family=STRING, profile_id=STRING,
        graspable_part_type=STRING, functional_part_type=STRING, gripper_profile=STRING,
        geometry_features={"type": "object"}, tool_frame={"type": "object"}, profile={"type": "object"}),
    grasp=object_schema(
        anygrasp=object_schema(
            candidate_id=INTEGER, candidate_index=INTEGER, translations=VECTOR,
            rotations=array_schema(VECTOR, 3), depths=NUMBER, widths=NUMBER, scores=NUMBER,
            frame=STRING, extra_depth_m=NUMBER),
        seed_pos=VECTOR, seed_quat=array_schema(NUMBER, 4), final_pos=VECTOR,
        final_quat=array_schema(NUMBER, 4), pregrasp_pos=VECTOR, world_quaternion_order=STRING,
        seed_pose_tool=POSE, final_pose_tool=POSE, pregrasp_pose_tool=POSE,
        action_raw=array_schema(NUMBER, 6), anygrasp_depth_m=NUMBER, candidate_extra_depth_m=NUMBER,
        delta_translation_local_m=VECTOR, delta_rotation_axis_angle_local_rad=VECTOR,
        approach_axis_tool=VECTOR, closing_axis_tool=VECTOR, closing_axis_source=STRING,
        planned_seed_grasp_center_tool_m=VECTOR, planned_grasp_center_tool_m=VECTOR,
        planned_center_semantics=STRING, grasp_region_s=NUMBER,
        depth_adjustment_m=NUMBER, depth_adjustment_normalized=NUMBER),
    outcome=object_schema(**{key: NUMBER for key in OUTCOME_FIELDS},
                          strike_force_n=array_schema(NUMBER, 3)),
    episode_metrics={"type": "object"}, visual_evidence=array_schema({"type": "object"}),
    features={"type": "object"},
)


def extraction_schema(episode_ids=None):
    """VLM 只生成解释和证据引用；统计、检索特征及验证状态由 Python 写入。"""
    reference = STRING if episode_ids is None else dict(type="string", enum=episode_ids)
    prior = object_schema(
        knowledge_level=dict(type="string", enum=["tool_instance", "tool_family", "shared_geometry"]),
        task_family=STRING,
        required_tool_features=array_schema(STRING),
        scene_conditions=array_schema(STRING),
        grasp_strategy=STRATEGY,
        observed_pattern=STRING,
        physical_mechanism=STRING,
        transfer_hypothesis=STRING,
        applicability=array_schema(STRING),
        limitations=array_schema(STRING),
        supporting_episode_ids=dict(type="array", minItems=1, items=reference),
        counterexample_episode_ids=dict(type="array", items=reference),
    )
    return object_schema(priors=array_schema(prior))


PRIOR_SCHEMA = object_schema(
    **extraction_schema()["properties"]["priors"]["items"]["properties"],
    schema_version=STRING, prior_id=STRING, transfer_status=STRING, validation_status=STRING,
    statistics={"type": "object"}, evidence_tool_ids=array_schema(STRING),
    retrieval_features={"type": "object"}, generation={"type": "object"},
)
