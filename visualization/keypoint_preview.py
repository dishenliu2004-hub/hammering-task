"""绘制 ContactPose 三视角接触热力图与编号人手骨架。"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image

LINK_COLOR = "#48586c"
CONTACT_VIEWS = (("Oblique", 23, -63), ("Top", 90, -90), ("Opposite", 10, 117))


def draw_skeleton(axis, points, links):
    axis.add_collection3d(Line3DCollection(points[links], colors=LINK_COLOR, linewidths=2))
    axis.scatter(*points.T, c=LINK_COLOR, s=30, depthshade=False, edgecolors="white", linewidths=0.7)


def label_keypoints(axis, points):
    for index, point in enumerate(points):
        axis.text(*point, f"{index}", fontsize=8)


def set_3d_view(axis, points):
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    radius = 0.56 * np.ptp(points, axis=0).max()
    xlim, ylim, zlim = np.column_stack((center - radius, center + radius))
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
        set_3d_view(axis, np.vstack((vertices, points)))
        axis.view_init(elev=elev, azim=azim)
        axis.set_title(f"ContactPose · {evidence['hand_grasp']['side']} hand · {name}")
        figure.colorbar(heat, ax=axis, shrink=0.55, label="Relative contact intensity")
        figure.canvas.draw()
        images.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())).convert("RGB"))
        plt.close(figure)
    return images
