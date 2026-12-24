"""两种夹爪的场景、标定关节和观测顺序。"""
from dataclasses import dataclass
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
PREGRASP_DURATIONS = (0.1, 0.1)
PREGRASP_DISTANCE = 0.10
OMNIPICKER = "omnipicker"
OP3 = "omnipicker-3"


@dataclass(frozen=True)
class Gripper:
    scene: Path
    xml: Path
    joints: tuple[str, ...]
    driver: str


GRIPPERS = {
    OMNIPICKER: Gripper(
        ASSETS / "scenes/scene.xml", ASSETS / "grippers/omnipicker/ominipicker.xml",
        tuple(f"hand_{side}{joint}_joint" for side in ("narrow", "wide")
              for joint in ("1", "2", "3", "_loop")),
        "hand_narrow1_joint",
    ),
    OP3: Gripper(
        ASSETS / "scenes/scene2.xml", ASSETS / "grippers/omnipicker-3/omnipicker-3.xml",
        tuple(f"joint{i}" for i in (1, 12, 22, 14, 16, 17, 24, 26, 27)),
        "joint1",
    ),
}


def add_gripper_argument(parser):
    parser.add_argument("--gripper", choices=GRIPPERS, default=OP3, help="运行夹爪，默认 omnipicker-3")
