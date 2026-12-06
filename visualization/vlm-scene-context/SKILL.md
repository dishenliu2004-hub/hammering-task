---
name: vlm-scene-context
description: 从本项目锤击任务的离线场景缓存提取完整决策前上下文，生成供 VLM 读取的结构化场景信息及 RGB、深度图像输入。用于场景理解和抓姿规划输入准备。
---

# 锤击场景 VLM 输入

使用项目现有 `hammer` 环境，从项目根目录运行：

```bash
MUJOCO_GL=osmesa MPLBACKEND=Agg python visualization/vlm-scene-context/scripts/export_scene.py \
  --data-file weight/hammer_rl/test_bank_v1_128.npz \
  --scene-id 0 \
  --output-dir weight/hammer_rl/scene_context
```

`--data-file` 和 `--output-dir` 必填，`--scene-id` 默认为 `0`。附加以下参数可读取全部五字段历史先验：

```bash
--knowledge data/prior_dataset/test_001/prior_knowledge.jsonl
```

按实际缓存与输出位置替换路径。脚本根据自身位置定位项目，输入、输出参数中的相对路径以当前工作目录为准。

## 读取输出

每个场景生成四个文件，编号使用实际 `scene_id`：

- `scene_0000.json`：相机、图像引用、深度色标和物理摘要。
- `scene_0000.rgb.png`：恢复该初态后渲染的 RGB。
- `scene_0000.depth.npy`：bank 中的原始米制深度。
- `scene_0000.input.json`：可供现有 VLM 客户端使用的 `context` 和 `images`。

读取 `input.json`，将 `context` 作为文本上下文、`images` 作为图像输入传给 `vlm_reward.api_client.design()`。两张图像按 RGB、深度伪彩图顺序排列，已经包含实际 PNG 编码，不需要远端模型读取本地图片路径。模型配置、任务提示词和输出 schema 由调用方提供；本脚本只导出输入。

`context` 保留现有 `tool`、`scene`、夹爪配置和全部 AnyGrasp 候选，补充任务说明、坐标约定、夹爪机构以及桌面、目标主体和端盖的碰撞几何。候选使用 `fields + rows`，每行按共用表头解释。提供知识文件时还包含按文件顺序读取的全部五字段先验。

## 解释约定

- 先读取 `context.conventions` 和 `context.visual`。相机旋转为光学相机到世界的 `wxyz`，各 `pose` 的四元数为 `xyzw`。
- AnyGrasp 原始抓姿位于世界系；`*_tool`、`pose_body`、`pose_support` 分别位于对应局部系。
- 原始 `depths` 与额外深入量分别解释；额外深入量已计入计划中心和 mount 位姿一次。
- 计划抓持中心、home 闭合轴及 home 指尖间距均为参考几何。`grasp_region_s` 是沿柄归一化位置，不是实际接触测量。
- 物体位姿与物理属性来自仿真缓存和模型，候选局部特征包含由这些真值派生的信息。图像提供当前相机视野的证据。
- 该输入描述决策前初态和执行规则；固定轨迹的实际位姿依赖后续抓持关系。抬升成功、掉落、各击力度等本回合执行结果不在输入中。

实现直接复用 `hammer_rl/vlm_grasp_selection.py` 中的 `scene_context()`、`hammer_rl.prepare.export_scene_context()`、现有几何/夹爪描述、图像编码及全量先验读取。导出过程中只恢复和渲染缓存初态，不执行抓取、生成候选、调用 VLM 或启动训练。
