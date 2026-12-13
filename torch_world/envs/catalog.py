"""Built-in recipes: distinct tasks, not duplicate difficulty aliases."""

import re

from torch_world.envs.minigolf import DIFFICULTY
from torch_world.envs.registry import EnvSpec, register_env

CATEGORIES = {
    "puzzles": "Planning puzzles",
    "games": "Games",
    "control": "Control",
    "navigation": "Navigation and locomotion",
    "manipulation": "Manipulation",
}
"""Built-in categories, in display order, mapped to their titles."""

_CATEGORY = {
    **dict.fromkeys((f"MiniGolf{hole.title()}" for hole in DIFFICULTY), "games"),
    **dict.fromkeys(
        (
            "Maze",
            "MazeMedium",
            "MazeHard",
            "MazeExpert",
            "KeyDoor",
            "KeyDoorHard",
            "Sokoban",
            "SokobanHard",
            "IceMaze",
            "IceMazeHard",
            "Checkpoints",
            "CheckpointsHard",
        ),
        "puzzles",
    ),
    **dict.fromkeys(
        ("CartpoleSwingup", "DoubleCartpole", "ReactionWheel", "BallPlate", "NewtonPendulum", "NewtonAcrobot"),
        "control",
    ),
    **dict.fromkeys(
        ("PointMass", "Macaw", "PlanarQuadrotor", "PayloadTransport", "DifferentialParking", "HurdleHopper"),
        "navigation",
    ),
}


OGBENCH = (
    ("pointmaze-medium-navigate-v0", "navigation", "Navigate a point mass through a medium maze"),
    ("antmaze-medium-navigate-v0", "navigation", "Navigate a quadruped ant through a medium maze"),
    ("visual-antmaze-medium-navigate-v0", "navigation", "Navigate the ant through a medium maze from pixels"),
    ("humanoidmaze-medium-navigate-v0", "navigation", "Navigate a humanoid through a medium maze"),
    ("antsoccer-arena-navigate-v0", "navigation", "Dribble a ball to a goal with the ant"),
    ("cube-single-play-v0", "manipulation", "Move one cube to a goal pose with a UR5e arm"),
    ("visual-cube-single-play-v0", "manipulation", "Move one cube to a goal pose from pixels"),
    ("cube-double-play-v0", "manipulation", "Rearrange two cubes into goal poses"),
    ("visual-cube-double-play-v0", "manipulation", "Rearrange two cubes into goal poses from pixels"),
    ("scene-play-v0", "manipulation", "Reach a goal configuration of a cube, drawer, window and buttons"),
    ("visual-scene-play-v0", "manipulation", "Reach a goal scene configuration from pixels"),
    ("puzzle-3x3-play-v0", "manipulation", "Solve a 3x3 lights-out button puzzle with the arm"),
    ("visual-puzzle-3x3-play-v0", "manipulation", "Solve the 3x3 button puzzle from pixels"),
)
"""OGBench tasks in the catalog, one per family and observation type, by dataset name; `OGBench` takes any other."""


ROBOCASA = {
    "atomic_seen": (
        "CloseBlenderLid", "CloseFridge", "CloseToasterOvenDoor", "CoffeeSetupMug", "NavigateKitchen", "OpenCabinet",
        "OpenDrawer", "OpenStandMixerHead", "PickPlaceCounterToCabinet", "PickPlaceCounterToStove",
        "PickPlaceDrawerToCounter", "PickPlaceSinkToCounter", "PickPlaceToasterToCounter", "SlideDishwasherRack",
        "TurnOffStove", "TurnOnElectricKettle", "TurnOnMicrowave", "TurnOnSinkFaucet",
    ),
    "composite_seen": (
        "DeliverStraw", "GetToastedBread", "KettleBoiling", "LoadDishwasher", "PackIdenticalLunches", "PreSoakPan",
        "PrepareCoffee", "RinseSinkBasin", "ScrubCuttingBoard", "SearingMeat", "SetUpCuttingStation",
        "StackBowlsCabinet", "SteamInMicrowave", "StirVegetables", "StoreLeftoversInBowl", "WashLettuce",
    ),
    "composite_unseen": (
        "ArrangeBreadBasket", "ArrangeTea", "BreadSelection", "CategorizeCondiments", "CuttingToolSelection",
        "GarnishPancake", "GatherTableware", "HeatKebabSandwich", "MakeIceLemonade", "PanTransfer", "PortionHotDogs",
        "RecycleBottlesByType", "SeparateFreezerRack", "WaffleReheat", "WashFruitColander", "WeighIngredients",
    ),
}  # fmt: skip
"""RoboCasa's 50 target tasks by task set, as its dataset registry names them; `RoboCasa` takes any other task."""


DMCONTROL = (
    ("acrobot-swingup", "control", "Swing up an underactuated two-link acrobot"),
    ("ball_in_cup-catch", "control", "Swing a ball on a string into a cup"),
    ("cartpole-balance", "control", "Keep a pole upright on a moving cart"),
    ("cartpole-balance_sparse", "control", "Keep a pole upright on a cart, with a sparse reward"),
    ("cartpole-swingup", "control", "Swing up and balance a pole on a cart"),
    ("cartpole-swingup_sparse", "control", "Swing up and balance a pole on a cart, with a sparse reward"),
    ("cheetah-run", "navigation", "Run forward with a planar cheetah"),
    ("finger-spin", "control", "Spin a hinged body with a two-link finger"),
    ("finger-turn_easy", "control", "Turn a hinged body to a wide target angle"),
    ("finger-turn_hard", "control", "Turn a hinged body to a narrow target angle"),
    ("hopper-hop", "navigation", "Hop forward with a planar one-legged hopper"),
    ("hopper-stand", "navigation", "Stand a planar one-legged hopper upright"),
    ("pendulum-swingup", "control", "Swing up a torque-limited pendulum"),
    ("quadruped-run", "navigation", "Run forward with a quadruped"),
    ("quadruped-walk", "navigation", "Walk forward with a quadruped"),
    ("reacher-easy", "control", "Reach a large target with a two-link arm"),
    ("reacher-hard", "control", "Reach a small target with a two-link arm"),
    ("walker-run", "navigation", "Run forward with a planar biped"),
    ("walker-stand", "navigation", "Stand a planar biped upright"),
    ("walker-walk", "navigation", "Walk forward with a planar biped"),
)
"""DMControl tasks in the catalog, DreamerV3's 20, as ``domain-task``; `DMControl` takes any other suite task."""


METAWORLD = (
    ("reach-v3", "Reach a goal position with the Sawyer arm"),
    ("push-v3", "Push a puck to a goal position"),
    ("pick-place-v3", "Pick up a puck and place it at a goal"),
    ("door-open-v3", "Open a door with a revolving joint"),
    ("drawer-open-v3", "Pull a drawer open"),
    ("drawer-close-v3", "Push a drawer closed"),
    ("button-press-topdown-v3", "Press a button from above"),
    ("peg-insert-side-v3", "Insert a peg sideways into a hole"),
    ("window-open-v3", "Slide a window open"),
    ("window-close-v3", "Slide a window closed"),
)
"""Meta-World tasks in the catalog, the MT10 set; `MetaWorld` takes any of the 50 v3 tasks."""


MANISKILL = (
    ("PickCube-v1", "Pick up a cube and move it to a goal position with a Panda"),
    ("PushCube-v1", "Push a cube to a goal region"),
    ("PullCube-v1", "Pull a cube back to a goal region"),
    ("PokeCube-v1", "Poke a cube to a goal with a peg held in the gripper"),
    ("StackCube-v1", "Stack one cube on another"),
    ("PlaceSphere-v1", "Place a sphere into a shallow bin"),
    ("RollBall-v1", "Roll a ball into a goal region"),
    ("LiftPegUpright-v1", "Lift a lying peg into an upright pose"),
    ("PullCubeTool-v1", "Use an L-shaped tool to pull a cube within reach"),
    ("PushT-v1", "Push a T-shaped block into a goal pose with a stick"),
    ("PegInsertionSide-v1", "Insert a peg sideways into a box's hole"),
    ("PlugCharger-v1", "Plug a charger into a wall receptacle"),
)
"""ManiSkill tabletop tasks in the catalog, none needing asset downloads; `ManiSkill` takes any other task."""


MYOSUITE = (
    ("myoFingerReachRandom-v0", "control", "Reach random targets with a muscle-driven finger"),
    ("myoFingerPoseRandom-v0", "control", "Hold random joint poses with a muscle-driven finger"),
    ("myoElbowPose1D6MRandom-v0", "control", "Hold random elbow angles with six muscles"),
    ("myoHandReachRandom-v0", "control", "Reach random fingertip targets with a 39-muscle hand"),
    ("myoHandPoseRandom-v0", "control", "Hold random hand poses with 39 muscles"),
    ("myoHandKeyTurnRandom-v0", "manipulation", "Turn a key between thumb and index finger"),
    ("myoHandObjHoldRandom-v0", "manipulation", "Hold an object of random shape and size"),
    ("myoHandPenTwirlRandom-v0", "manipulation", "Twirl a pen to random orientations in the hand"),
    ("myoHandReorient8-v0", "manipulation", "Reorient objects of eight shapes in the hand"),
    ("myoLegWalk-v0", "navigation", "Walk forward on a musculoskeletal leg model"),
)
"""MyoSuite tasks in the catalog, from finger to leg; `MyoSuite` takes any other registered environment."""


OCBENCH = (
    ("block-single-task1-v0", "Move a single block to a fixed target with a UR5e arm"),
    ("block-double-task1-v0", "Move two blocks to fixed targets with a UR5e arm"),
    ("block-double-task2-v0", "Stack two blocks anywhere on the table"),
    ("block-triple-task1-v0", "Move three blocks to fixed targets with a UR5e arm"),
    ("block-triple-task2-v0", "Stack three blocks anywhere on the table"),
    ("block-quadruple-task1-v0", "Move four blocks to fixed targets with a UR5e arm"),
    ("block-quadruple-task2-v0", "Stack four blocks anywhere on the table"),
    ("block-quadruple-task3-v0", "Arrange four blocks into a vertical 2x2 grid"),
    ("chamber-easy-task1-v0", "Open the drawer and window with one block on the table"),
    ("chamber-easy-task2-v0", "Place one block inside the drawer and open the window"),
    ("chamber-easy-task3-v0", "Take one block out of the drawer and close the chamber"),
    ("chamber-medium-task1-v0", "Place two blocks inside the drawer and open the window"),
    ("chamber-medium-task2-v0", "Retrieve and stack two blocks on the table and close the chamber"),
    ("chamber-hard-task1-v0", "Place three blocks inside the drawer and open the window"),
    ("chamber-hard-task2-v0", "Retrieve and stack three blocks on the table and close the chamber"),
    ("switch-3x3-task1-v0", "Match all buttons on a 3x3 lights-out grid"),
    ("switch-3x3-task2-v0", "Match active buttons on a 3x3 lights-out grid with missing buttons"),
    ("switch-4x4-task1-v0", "Match all buttons on a 4x4 lights-out grid"),
    ("switch-4x4-task2-v0", "Match active buttons on a 4x4 lights-out grid with missing buttons"),
    ("switch-5x5-task1-v0", "Match all buttons on a 5x5 lights-out grid"),
    ("switch-5x5-task2-v0", "Match active buttons on a 5x5 lights-out grid with missing buttons"),
    ("hanoi-single-task1-v0", "Move one disk to a goal peg on fixed pegs"),
    ("hanoi-single-task2-v0", "Move one disk to a goal peg on randomized pegs"),
    ("hanoi-double-task1-v0", "Solve a two-disk Tower of Hanoi on fixed pegs"),
    ("hanoi-double-task2-v0", "Solve a two-disk Tower of Hanoi on randomized pegs"),
    ("hanoi-triple-task1-v0", "Solve a three-disk Tower of Hanoi on fixed pegs"),
    ("hanoi-triple-task2-v0", "Solve a three-disk Tower of Hanoi on randomized pegs"),
    ("bowling-task1-v0", "Roll a ball with the UR5e arm to knock down ten pins"),
)


def _sentence(name):
    words = re.findall(r"[A-Z][a-z]*", name)
    return " ".join([words[0]] + [w.lower() for w in words[1:]])


def _add(id, entry, backend, description, tags, reference, **kwargs):
    category = _CATEGORY.get(id.removesuffix("-v0"), "manipulation")
    register_env(EnvSpec(id, f"torch_world.envs.{entry}", backend, description, tags, kwargs, reference, category))


def register_builtins():
    for name, environment, backend, description, options in (
        ("PointMass", "PointMass", "torch", "Move a point mass to a target in the unit square", {}),
        ("Macaw", "Macaw", "torch", "Fly the animated macaw to a target position", {}),
        ("PushT", "PushT", "mujoco", "Push a T-shaped block to a fixed target pose", {}),
        ("RobotCube", "RobotCube", "mujoco", "UR10e and Robotiq 2F-85 cube pick-and-place", {"robot": "ur10e"}),
        ("RobotCubeSO101", "RobotCube", "mujoco", "SO-101 cube pick-and-place", {"robot": "so101"}),
    ):
        _add(
            f"{name}-v0",
            "legacy:LegacyTask",
            backend,
            description,
            ("legacy", "goal"),
            "https://github.com/latent-horizon/pytorch-world/blob/main/docs/guides/environments.md",
            environment=environment,
            options=options,
        )
    puzzles = {
        "Maze": ("maze", "easy", 100, "Route around walls and dead ends", ("navigation", "planning")),
        "MazeMedium": (
            "maze",
            "medium",
            150,
            "Route through a 15x11 maze with a 54-step solution",
            ("navigation", "planning"),
        ),
        "MazeHard": (
            "maze",
            "hard",
            200,
            "Route through a 21x15 maze with loops and an 82-step solution",
            ("navigation", "planning"),
        ),
        "MazeExpert": (
            "maze",
            "expert",
            250,
            "Route through a 31x21 braided maze with a 94-step solution",
            ("navigation", "planning"),
        ),
        "KeyDoor": (
            "key_door",
            "easy",
            100,
            "Collect a key before crossing a locked door",
            ("planning", "prerequisites"),
        ),
        "KeyDoorHard": (
            "key_door",
            "hard",
            200,
            "Fetch a key from a dead end of a maze, then cross its locked door",
            ("planning", "prerequisites"),
        ),
        "Sokoban": ("sokoban", "easy", 100, "Push a box to a target without trapping it", ("planning", "irreversible")),
        "SokobanHard": (
            "sokoban",
            "hard",
            150,
            "Push a box around pillars to a target without trapping it",
            ("planning", "irreversible"),
        ),
        "IceMaze": ("ice", "easy", 100, "Slide until blocked; plan stopping positions", ("planning", "momentum")),
        "IceMazeHard": (
            "ice",
            "hard",
            100,
            "Slide across a wide rink of scattered blocks to a target",
            ("planning", "momentum"),
        ),
        "Checkpoints": (
            "checkpoints",
            "easy",
            100,
            "Visit two checkpoints in order before reaching the exit",
            ("planning", "sequence"),
        ),
        "CheckpointsHard": (
            "checkpoints",
            "hard",
            250,
            "Visit two checkpoints in distant dead ends of a maze, in order, then exit",
            ("planning", "sequence"),
        ),
    }
    for name, (task, difficulty, steps, description, tags) in puzzles.items():
        _add(
            f"{name}-v0",
            "puzzles:PlanningPuzzle",
            "torch",
            description,
            tags,
            "https://minigrid.farama.org/",
            task=task,
            difficulty=difficulty,
            max_episode_steps=steps,
        )
    golf = {
        "straight": "Putt along a straight lane",
        "uphill": "Putt up a slope that rolls short balls back",
        "valley": "Putt along a valley whose sides roll the ball back to the middle",
        "water": "Play around a pond that sends the ball back",
        "posts": "Thread a shot between round posts",
        "island": "Reach a cup ringed by water through one gap",
        "pinball": "Play through a field of bouncing posts",
        "dogleg": "Play around a corner in two shots",
        "sand": "Roll through a bunker that brakes the ball hard",
        "maze": "Route the ball through walled rooms",
        "spiral": "Follow a spiral into the cup in three shots",
        "zigzag": "Play down a switchback of three lanes",
        "bunkers": "Keep to a narrow fairway between bunkers",
    }
    for hole, difficulty in DIFFICULTY.items():
        _add(
            f"MiniGolf{hole.title()}-v0",
            "minigolf:MiniGolf",
            "torch",
            golf[hole],
            ("planning", "momentum", difficulty),
            "https://latent-horizon.github.io/pytorch-world/environments/#mini-golf",
            hole=hole,
            max_episode_steps={"easy": 4, "medium": 6, "hard": 8}[difficulty],
        )
    scenes = {
        "CartpoleSwingup": "Torque-limited cart-pole swing-up",
        "DoubleCartpole": "Underactuated double-pole stabilization",
        "ReactionWheel": "Reaction-wheel pendulum balance",
        "BallPlate": "Tilt a plate to position a constrained ball",
        "PlanarQuadrotor": "Differential-thrust planar flight",
        "PayloadTransport": "Transport a suspended payload without swing",
        "DifferentialParking": "Park a differential-drive robot between barriers",
        "HurdleHopper": "Hop a single articulated leg across a hurdle",
        "ObstacleArm": "Two-link arm positioning around an obstacle",
        "SpatialArm": "Three-axis spatial arm positioning",
        "PuckPush": "Contact-only planar object pushing",
        "PuckSlide": "Slide an object beyond the tool workspace by releasing momentum",
        "BoxGate": "Push a box through a narrow gate",
        "PegInsertion": "Insert a Cartesian peg into a clearance fixture",
        "DrawerOpen": "Contact a handle and pull a sliding drawer",
        "DoorOpen": "Push a hinged door open",
        "PickPlace": "Grasp and relocate a free cube with a Robotiq 2F-85",
        "BlockStack": "Stack a free cube on a raised block with a Robotiq 2F-85",
    }
    manipulation = {
        "ObstacleArm",
        "SpatialArm",
        "PuckPush",
        "PuckSlide",
        "BoxGate",
        "PegInsertion",
        "DrawerOpen",
        "DoorOpen",
        "PickPlace",
        "BlockStack",
    }
    for name, description in scenes.items():
        _add(
            f"{name}-v0",
            "physics_tasks:MujocoTask",
            "mujoco",
            description,
            ("manipulation" if name in manipulation else "control", "planning", "goal"),
            "https://mujoco.readthedocs.io/",
            task=name,
        )
    for name, links, actuated in (("Pendulum", 1, True), ("Acrobot", 2, False)):
        _add(
            f"Newton{name}-v0",
            "newton:NewtonPendulum",
            "newton",
            f"{'Torque-limited swing-up' if links == 1 else 'Underactuated two-link swing-up'} with Newton physics",
            ("control", "planning", "goal"),
            "https://newton-physics.github.io/newton/",
            links=links,
            fully_actuated=actuated,
            max_episode_steps=300,
        )
    for name, category, description in OGBENCH:
        register_env(
            EnvSpec(
                f"OGBench/{name}",
                "torch_world.envs.ogbench:OGBench",
                "ogbench",
                description,
                ("ogbench", "planning", "goal"),
                {"name": name},
                "https://github.com/seohongpark/ogbench",
                category,
            )
        )
    for task_set, tasks in ROBOCASA.items():
        kind, seen = task_set.split("_")
        for task in tasks:
            register_env(
                EnvSpec(
                    f"RoboCasa/{task}",
                    "torch_world.envs.robocasa:RoboCasa",
                    "robocasa",
                    f"{_sentence(task)} ({kind}, {seen} in pretraining)",
                    ("robocasa", kind, seen),
                    {"task": task},
                    "https://robocasa.ai",
                    "manipulation",
                )
            )
    for suite, count in (("spatial", 10), ("object", 10), ("goal", 10), ("10", 10), ("90", 90)):
        for task_id in range(count):
            _add(
                f"LIBERO/{suite}/{task_id}",
                "libero:LIBERO",
                "libero",
                f"LIBERO-{suite} task {task_id}",
                ("libero", suite),
                "https://libero-project.github.io/",
                suite=suite,
                task_id=task_id,
            )
    suites = (
        ("DMControl", "dmcontrol", "https://github.com/google-deepmind/dm_control", DMCONTROL),
        ("MetaWorld", "metaworld", "https://github.com/Farama-Foundation/Metaworld", METAWORLD),
        ("ManiSkill", "maniskill", "https://github.com/haosulab/ManiSkill", MANISKILL),
        ("MyoSuite", "myosuite", "https://github.com/MyoHub/myosuite", MYOSUITE),
        ("OCBench", "ocbench", "https://github.com/seohongpark/ocbench", OCBENCH),
    )
    for prefix, backend, reference, tasks in suites:
        for name, *category, description in tasks:
            register_env(
                EnvSpec(
                    f"{prefix}/{name}",
                    f"torch_world.envs.{backend}:{prefix}",
                    backend,
                    description,
                    (backend,),
                    {"name": name},
                    reference,
                    category[0] if category else "manipulation",
                )
            )
    for name, task, description in (
        ("FrankaObstacleReach", "reach", "Franka reaching around a tabletop barrier"),
        ("FrankaTablePush", "push", "Franka contact pushing on a tabletop"),
        ("FrankaCubeLift", "lift", "Franka grasping and lifting a free cube"),
    ):
        _add(
            f"{name}-v0",
            "isaaclab:IsaacLabEnv",
            "isaaclab",
            description,
            ("manipulation", "planning"),
            "https://isaac-sim.github.io/IsaacLab/",
            task=task,
        )
