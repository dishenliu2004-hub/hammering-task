"""数据字段契约和 Responses Structured Outputs；不增加运行时校验层。"""

SCHEMA_VERSION = "2.0"
PRIOR_SCHEMA_VERSION = "4.0"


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

# 物理结果完整保留，统一字段只对有单位的漂移和敲击力加上单位。
OUTCOME_FIELDS = (
    "capture", "lift_success", "grasp_before_swing", "hold_fraction", "wrap", "stability",
    "translation_drift_m", "rotation_drift_rad", "drop", "hit_progress", "task_success",
)

EPISODE_SCHEMA = object_schema(
    schema_version=STRING, episode_id=STRING,
    source=object_schema(
        collection_id=STRING, run_id=STRING, checkpoint=STRING, data_file=STRING,
        split=dict(type="string", enum=["train", "eval"]),
        collection_split=dict(type="string", enum=["train", "eval", "all"]),
        reward_recipe={"type": ["string", "null"]}, episode_index=INTEGER,
        source_type=STRING, trajectory_type=STRING, tool_id=STRING, tool_family=STRING, task_family=STRING),
    scene=object_schema(
        scene_id=INTEGER, tool_pose_world=POSE, support_pose_world=POSE,
        tool_pose_in_support_frame=POSE, support_geometry={"type": "object"},
        camera_intrinsics=array_schema(NUMBER, 4), camera_pose_world=POSE),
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
        seed_pose_tool=POSE, seed_pregrasp_pose_tool=POSE,
        seed_approach_axis_tool=VECTOR, seed_closing_axis_tool=VECTOR,
        final_pose_tool=POSE, pregrasp_pose_tool=POSE,
        action_raw=dict(array_schema(NUMBER), minItems=6, maxItems=7),
        anygrasp_depth_m=NUMBER, candidate_extra_depth_m=NUMBER,
        delta_translation_local_m=VECTOR, delta_rotation_axis_angle_local_rad=VECTOR,
        approach_axis_tool=VECTOR, closing_axis_tool=VECTOR, closing_axis_source=STRING,
        planned_seed_grasp_center_tool_m=VECTOR, planned_grasp_center_tool_m=VECTOR,
        planned_center_semantics=STRING, grasp_region_s=NUMBER,
        depth_adjustment_m=NUMBER, depth_adjustment_normalized=NUMBER),
    outcome=object_schema(**{key: NUMBER for key in OUTCOME_FIELDS},
                          strike_force_n=array_schema(NUMBER, 3)),
    visual_evidence=array_schema({"type": "object"}),
    episode_metrics={"type": "object"},
    features={"type": "object"},
)


OBSERVED_PATTERNS = [
    "scene_suitability", "exposed_region", "approach_path", "grip_position", "section_center",
    "closure_orientation", "closure_span", "enclosure_depth", "palm_support", "lift_clearance",
    "transport_hold", "swing_retention", "rotational_stability", "impact_alignment",
    "recoil_retention", "terminal_retention", "strike_quality",
]

PRIOR_SCHEMA = object_schema(
    observed_pattern=dict(type="string", enum=OBSERVED_PATTERNS),
    grasp_strategy=STRING,
    target_metrics=array_schema(STRING),
    applicability=array_schema(STRING),
    limitations=array_schema(STRING),
    confidence=dict(type="string", enum=["low", "medium", "high"]),
)


def extraction_schema(scene_ids, prior_max_items=20, expected_scene_count=300):
    """同一请求完成全部场景评价、新知识提炼和历史知识协调。"""
    # 场景证据仅参与本轮判读。
    review = object_schema(**PRIOR_SCHEMA["properties"], supporting_scene_ids=array_schema(INTEGER),
                           counterexample_scene_ids=array_schema(INTEGER))
    prior = object_schema(proposal_id=STRING, **review["properties"])
    assessment = object_schema(
        scene_id=dict(type="integer", enum=scene_ids),
        placement_suitability=dict(type="string", enum=["good", "conditional", "poor"]),
        confidence=dict(type="string", enum=["low", "medium", "high"]),
        placement_reasons=array_schema(STRING),
        top_candidate_feasibility=dict(type="string", enum=["feasible", "conditional", "infeasible"]),
        candidate_reasons=array_schema(STRING), visual_limitations=array_schema(STRING))
    action = object_schema(
        proposal_id=STRING,
        decision=dict(type="string", enum=["add", "update", "merge", "retain", "conflict", "supersede"]),
        target_knowledge_ids=array_schema(STRING), rationale=STRING,
        updated_prior=dict(anyOf=[review, {"type": "null"}]))
    return object_schema(
        priors=dict(type="array", maxItems=prior_max_items, items=prior),
        knowledge_actions=dict(type="array", maxItems=prior_max_items, items=action),
        placement_assessments=array_schema(assessment, expected_scene_count))
