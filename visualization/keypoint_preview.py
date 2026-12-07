"""绘制 ContactPose 热力图输入和 VLM 人手与夹爪关节对应。"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image

LINK_COLOR = "#48586c"
LOOP_COLOR = "#8a96a5"
CONTACT_VIEWS = (("Oblique", 23, -63), ("Top", 90, -90), ("Opposite", 10, 117))


def draw_skeleton(axis, points, links):
    axis.add_collection3d(Line3DCollection(points[links], colors=LINK_COLOR, linewidths=2))
    axis.scatter(*points.T, c=LINK_COLOR, s=30, depthshade=False, edgecolors="white", linewidths=0.7)


def label_keypoints(axis, points, prefix=""):
    for index, point in enumerate(points):
        axis.text(*point, f"{prefix}{index}", fontsize=8)


def set_3d_view(axes, points):
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    radius = 0.56 * np.ptp(points, axis=0).max()
    xlim, ylim, zlim = np.column_stack((center - radius, center + radius))
    for axis in axes:
        axis.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)", xlim=xlim, ylim=ylim, zlim=zlim)
        axis.tick_params(labelsize=9)
        for coordinate in (axis.xaxis, axis.yaxis, axis.zaxis):
            coordinate.set_major_locator(MultipleLocator(40))
        axis.set_box_aspect((1, 1, 1))
        axis.view_init(elev=23, azim=-63)


def contactpose_images(evidence, heatmap):
    """完整接触网格与编号骨架的三个视角，直接返回内存图像。"""
    points = np.asarray(evidence["hand_grasp"]["keypoints_O_m"]) * 1000
    vertices = heatmap["vertices_O_m"] * 1000
    images = []
    for name, elev, azim in CONTACT_VIEWS:
        figure = plt.figure(figsize=(8, 8), dpi=100)
        axis = figure.add_subplot(projection="3d", proj_type="ortho")
        heat = axis.scatter(*vertices.T, c=heatmap["intensity"], cmap="inferno", s=1,
                            vmin=0, vmax=1, alpha=0.6, depthshade=False)
        draw_skeleton(axis, points, evidence["hand_grasp"]["links"])
        label_keypoints(axis, points)
        set_3d_view((axis,), np.vstack((vertices, points)))
        axis.view_init(elev=elev, azim=azim)
        axis.set_title(f"ContactPose · {evidence['hand_grasp']['side']} hand · {name}")
        figure.colorbar(heat, ax=axis, shrink=0.55, label="Relative contact intensity")
        figure.canvas.draw()
        images.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())).convert("RGB"))
        plt.close(figure)
    return images


def create_preview(mapping):
    hand = mapping["hand_grasp"]
    gripper = mapping["gripper"]
    mapped = mapping["mapped_grasp"]
    pairs = mapped["joint_correspondences"]
    hand_points = np.asarray(hand["keypoints_O_m"]) * 1000
    rotation = np.asarray(mapped["rotation_OG"])
    gripper_points = (np.asarray(gripper["keypoints_G_m"]) @ rotation.T + mapped["base_pos_O_m"]) * 1000

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 7), subplot_kw={"projection": "3d", "proj_type": "ortho"})
    figure.subplots_adjust(left=0.035, right=0.93, bottom=0.22, top=0.91, wspace=0.12)
    draw_skeleton(left, hand_points, hand["links"])
    draw_skeleton(right, gripper_points, gripper["links"])
    label_keypoints(left, hand_points, "H")
    label_keypoints(right, gripper_points, "G")
    right.add_collection3d(Line3DCollection(gripper_points[gripper["loop_links"]], colors=LOOP_COLOR,
                                            linestyles="dashed", linewidths=1.5))
    set_3d_view((left, right), np.vstack((hand_points, gripper_points)))
    left.set_title("ContactPose · Human hand")
    right.set_title("OmniPicker · VLM reference pose")

    handles = []
    for index, pair in enumerate(pairs):
        color = plt.get_cmap("tab20")(index % 20)
        hand_indices = pair["hand_joint_indices"]
        gripper_index = pair["gripper_keypoint_index"]
        left.scatter(*hand_points[hand_indices].T, color=color, s=75, depthshade=False)
        right.scatter(*gripper_points[gripper_index], color=color, s=75, depthshade=False)
        label = f"H{hand_indices} ↔ G{gripper_index} {gripper['keypoint_names'][gripper_index]}"
        handles.append(Line2D([], [], marker="o", linestyle="none", color=color, label=label))
    bearing = [item["hand_joint_index"] for item in mapping["load_bearing_joints"]]
    left.scatter(*hand_points[bearing].T, facecolors="none", edgecolors="#bd2424", s=160,
                 linewidths=1.5, depthshade=False)
    handles.append(Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
                          color="#bd2424", label="VLM load-bearing joint"))
    handles.append(Line2D([], [], linestyle="dashed", color=LOOP_COLOR, label="Loop linkage"))
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncols=2, frameon=False,
                  fontsize=8)
    return figure


def save_preview(mapping, output):
    figure = create_preview(mapping)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="保存静态预览图")
    mode.add_argument("--show", action="store_true", help="打开可旋转的对照窗口")
    args = parser.parse_args()
    mapping = json.loads(args.mapping.read_text())
    if args.show:
        plt.switch_backend("TkAgg")
        figure = create_preview(mapping)
        left, right = figure.axes
        right.shareview(left)
        plt.show()
    else:
        save_preview(mapping, args.output)


if __name__ == "__main__":
    main()
