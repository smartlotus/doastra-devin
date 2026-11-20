"""Phase decomposition analysis for CubePlace expert demonstrations.

Infers task phases from expert trajectories based on geometric features:
- Approach: gripper moving toward object, gripper open
- Grasp: gripper closes around object
- Lift: object z increases
- Transport: object moves horizontally toward goal
- Place: object z decreases toward goal
- Release: gripper opens at goal

Outputs phase boundaries, coverage statistics, and frame-level phase labels.
"""
import argparse
import json
import numpy as np
from pathlib import Path


def load_episode(dataset_root, episode_id):
    """Load action and state arrays for one episode."""
    ep_dir = dataset_root / "episodes" / episode_id[:20]
    action = np.load(ep_dir / "action.npy")
    state = np.load(ep_dir / "observation.state.npy")
    return action, state


def infer_phases(action, state, initial_object, initial_goal):
    """Infer phase labels for each frame using action delta patterns.
    
    CubePlace expert policy phases:
    0. Approach: moving toward object, gripper open (cmd=1.0)
    1. Grasp: gripper closes (cmd transitions 1.0 → -1.0)
    2. Lift: z-direction motion increases while gripper closed
    3. Transport: horizontal xy motion toward goal
    4. Place: z-direction motion decreases (lowering)
    5. Release: gripper opens (cmd transitions -1.0 → 1.0)
    
    Returns:
        phases: array of phase indices
        boundaries: list of (phase_name, start_frame, end_frame)
    """
    n = len(action)
    phases = np.zeros(n, dtype=int)
    
    # Action is [dx, dy, dz, gripper_cmd]
    gripper_cmd = action[:, 3]
    dz = action[:, 2]
    dxy = np.linalg.norm(action[:, :2], axis=1)
    
    # Detect gripper state changes
    # gripper_cmd: 1.0 = open, -1.0 = closed
    GRIPPER_OPEN = 0.5    # threshold for "open"
    GRIPPER_CLOSED = -0.5  # threshold for "closed"
    
    gripper_open = gripper_cmd > GRIPPER_OPEN
    gripper_closed = gripper_cmd < GRIPPER_CLOSED
    
    # Detect motion patterns
    LIFT_DZ_THRESHOLD = 0.001  # positive dz for lifting
    LOWER_DZ_THRESHOLD = -0.001  # negative dz for placing
    XY_MOTION_THRESHOLD = 0.0005  # horizontal motion
    
    # Simple phase assignment based on action patterns
    for i in range(n):
        is_open = gripper_open[i]
        is_closed = gripper_closed[i]
        z_motion = dz[i]
        xy_motion = dxy[i]
        
        # Determine phase
        if is_open:
            # Gripper open: approach or release
            if i > n // 2:  # second half likely release
                phases[i] = 5
            else:
                phases[i] = 0
        elif is_closed:
            # Gripper closed: grasp, lift, transport, or place
            if z_motion > LIFT_DZ_THRESHOLD:
                phases[i] = 2  # lift
            elif z_motion < LOWER_DZ_THRESHOLD:
                phases[i] = 4  # place
            elif xy_motion > XY_MOTION_THRESHOLD:
                phases[i] = 3  # transport
            else:
                phases[i] = 1  # grasp (stationary, closed)
        else:
            # Transition state
            if i > 0 and gripper_open[i-1] and not is_open:
                phases[i] = 1  # closing, start grasp
            elif i > 0 and gripper_closed[i-1] and not is_closed:
                phases[i] = 5  # opening, release
            else:
                phases[i] = phases[i-1] if i > 0 else 0
    
    # Smooth phases: remove single-frame noise
    smoothed = phases.copy()
    for i in range(1, n-1):
        if phases[i] != phases[i-1] and phases[i] != phases[i+1]:
            smoothed[i] = phases[i-1]
    phases = smoothed
    
    # Extract boundaries
    boundaries = []
    phase_names = ["approach", "grasp", "lift", "transport", "place", "release"]
    current_phase = phases[0]
    start = 0
    
    for i in range(1, n):
        if phases[i] != current_phase:
            boundaries.append((phase_names[current_phase], start, i))
            current_phase = phases[i]
            start = i
    boundaries.append((phase_names[current_phase], start, n))
    
    return phases, boundaries


def analyze_dataset(dataset_root, partition="train"):
    """Analyze all episodes in a partition."""
    bundle_path = dataset_root / "bundle.json"
    with open(bundle_path) as f:
        bundle = json.load(f)
    
    split_episodes = bundle["payload"]["splits"][partition]
    episodes = [ep for ep in bundle["payload"]["episodes"] if ep["id"] in split_episodes]
    
    print(f"Analyzing {len(episodes)} {partition} episodes...")
    
    all_phases = []
    all_boundaries = []
    phase_frame_counts = np.zeros(6, dtype=int)
    
    for ep in episodes:
        ep_id = ep["id"]
        action, state = load_episode(dataset_root, ep_id)
        
        initial_object = ep["initial_object"][:3]
        initial_goal = ep["initial_goal"][:3]
        
        phases, boundaries = infer_phases(action, state, initial_object, initial_goal)
        
        all_phases.append({
            "episode_id": ep_id,
            "frames": len(phases),
            "phases": phases.tolist(),
            "boundaries": boundaries
        })
        all_boundaries.extend(boundaries)
        
        for p in range(6):
            phase_frame_counts[p] += np.sum(phases == p)
    
    # Summary statistics
    total_frames = phase_frame_counts.sum()
    phase_names = ["approach", "grasp", "lift", "transport", "place", "release"]
    
    print(f"\n{partition.upper()} Phase Coverage:")
    print(f"{'Phase':<12} {'Frames':<10} {'%':<8}")
    print("-" * 30)
    for i, name in enumerate(phase_names):
        count = phase_frame_counts[i]
        pct = 100 * count / total_frames if total_frames > 0 else 0
        print(f"{name:<12} {count:<10} {pct:>6.2f}%")
    print(f"{'Total':<12} {total_frames:<10} 100.00%")
    
    return {
        "partition": partition,
        "episodes": len(episodes),
        "total_frames": int(total_frames),
        "phase_frame_counts": phase_frame_counts.tolist(),
        "phase_names": phase_names,
        "episode_phases": all_phases
    }


def main():
    parser = argparse.ArgumentParser(description="Phase decomposition analysis")
    parser.add_argument("--dataset", required=True, help="Dataset root directory")
    parser.add_argument("--partition", default="train", choices=["train", "validation", "test"])
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()
    
    dataset_root = Path(args.dataset)
    result = analyze_dataset(dataset_root, args.partition)
    
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    
    print(f"\nResults written to: {out_path}")


if __name__ == "__main__":
    main()
