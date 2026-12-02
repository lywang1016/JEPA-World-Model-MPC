# JEPA World Model MPC

A reproducible implementation of action-conditioned JEPA world modeling and model predictive control for navigation in an 8 × 8 grid world with static and moving obstacles.

The world model receives three grayscale observations and predicts future structured latent tokens. A separately trained, frozen physical decoder recovers occupancy and motion information. The planner combines a reverse-BFS static distance field with a shared future occupancy graph, exact layered dynamic programming, and selected-trajectory verification. It executes one action and replans. Reference search and retries are bounded; there is no exhaustive-search fallback or automatic horizon reduction.

The shared forecast assumes autonomous obstacle dynamics. Exact graph search is optimal for the given forecast and finite-horizon objective, not necessarily for the real full-horizon problem. Prediction errors or insufficient horizon can cause failures.

## Environment and navigation task

The experiments use a discrete, fully observable 2D grid world designed to study whether a learned world model can support safe, goal-directed navigation in the presence of moving obstacles. The environment is deliberately simple in its geometry and physics, but can produce challenging situations involving narrow passages, detours, temporary blockages, and precisely timed movements.

### Environment specification

| Component | Specification |
| --- | --- |
| Workspace | 8 × 8 grid; each cell corresponds to a 4 × 4 pixel region |
| Visual observation | 32 × 32 grayscale image, one channel; three consecutive frames form the model input |
| Robot | Occupies one grid cell; moves by one cell per time step or waits |
| Static obstacles | 2–4 randomly generated connected shapes, each occupying 1–4 cells; the free space is connected |
| Dynamic obstacles | 1–2 rigid objects, each occupying one cell or two edge-adjacent cells |
| Actions | `UP`, `DOWN`, `LEFT`, `RIGHT`, `WAIT` |
| Goal | A target grid cell supplied separately to the planner, not rendered in the model input |
| Action cost | 1.0 for a movement command (including a blocked command), 0.5 for `WAIT` |

The raw visual observations use four intensity levels: free space (0), static obstacles (85), dynamic obstacles (170), and the robot (255). The robot is rendered as a 3 × 3 marker within its cell. The interactive demo uses a separate color visualization for readability.

### Motion and collision rules

At each discrete time step, the robot and all dynamic obstacles advance simultaneously:

- **Robot motion:** the robot follows the commanded cardinal direction. A command into a static obstacle or outside the grid leaves it in its current cell. `WAIT` also leaves the robot stationary. Neither a blocked command nor waiting is itself a collision.
- **Dynamic obstacle motion:** each rigid object attempts to translate by one cell along its current cardinal heading, without changing shape or orientation. If the proposed footprint would cross the boundary, overlap a static obstacle, or enter another object's current footprint, the object reverses direction. If the reversed move is also blocked, it stays in place. Conflicting simultaneous proposals are resolved deterministically by reversing eligible objects or keeping them stationary. Obstacle motion is independent of the robot's position and action.
- **Vertex collision:** the robot's next cell overlaps any dynamic obstacle's next footprint.
- **Edge collision:** the robot and an individual cell of a moving obstacle exchange positions during the same time step. This counts as a collision even if their final occupied cells do not overlap.

A collision terminates the task as a failure. Reaching the goal without a collision terminates it as a success; collision takes precedence if both occur on the same step. An episode also ends when its step limit is reached. Generated navigation tasks are checked for reachability using an offline time-expanded graph, and exploration actions are sampled randomly rather than from an optimal policy.

### Why a world model is useful here

A static map alone cannot determine when a moving obstacle will block or clear a passage. The JEPA model learns action-conditioned latent transitions from visual histories and recorded actions, without physical-state labels or optimal-action supervision. A separately trained physical decoder recovers the robot position, obstacle occupancy, and motion information from the latent representation. Online MPC uses these decoded quantities, known robot kinematics, and the externally specified goal; it does not query the simulator's true future states.

Longer prediction horizons can reveal detours and safe passage opportunities that a short-horizon controller misses. In particular, repeatedly waiting near a periodically blocked passage can be locally optimal under a short-horizon objective, even when a globally feasible alternative route exists.

### Interactive demonstration

The interactive simulator provides a visual overview of the environment and the complete planning system. Users can create custom scenes, place static and moving obstacles, set the robot's initial position and goal, and adjust the prediction horizon during execution.

![Interactive overview of the JEPA world model and MPC simulator](assets/overview.gif)

*The interface displays the live environment and selected trajectory, the static BFS cost field, candidate action costs, and the predicted future occupancy and obstacle motion. The controller executes one action before replanning (E1).*

### Effect of the prediction horizon

The following recordings compare two prediction horizons in the same challenging dynamic environment (Task 367), using the same trained JEPA world model, physical decoder, planning objective, and one-step execution horizon. Only the prediction horizon is changed.

#### Short horizon (H = 5): repeated waiting

![Short-horizon MPC with H5 trapped in repeated waiting](assets/demo_H5.gif)

*With a five-step prediction horizon, the controller becomes trapped in repeated waiting and fails to reach the goal in this task. The short-horizon objective does not reveal the benefit of the longer detour.*

#### Long horizon (H = 15): successful navigation

![Long-horizon MPC with H15 successfully navigating to the goal](assets/demo_H15.gif)

*With a fifteen-step prediction horizon, the controller identifies an alternative route and successfully reaches the goal without retraining the model or changing the planning objective.*

This example illustrates how longer learned world-model forecasts can improve closed-loop navigation. It is a qualitative comparison in a selected challenging scene, not a guarantee that increasing the horizon always improves performance.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
# For CUDA, install the appropriate PyTorch build for your system first.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Reproduce from scratch

This is a source-only repository. Datasets, model checkpoints, and training caches are generated locally and are not distributed. No external dataset, pretrained checkpoint, or symbolic link to another project is required. Run the commands from the repository root in the activated environment.

### 1. Generate the dataset

```bash
python generate_dataset.py \
    --output-dir data --seed 42 \
    --train-maps 16384 --val-maps 256 --test-maps 512 \
    --episodes-per-map 8 --steps 32 --no-visualize
```

This creates `data/train.npz`, `data/val.npz`, and `data/test.npz` with 131,072, 2,048, and 4,096 episodes, respectively. Static maps are distinct across splits. Dataset generation includes physics and transition validation. The reference-scale dataset requires several GiB of RAM even though the compressed files are smaller. Reduce map counts for a smaller experiment.

### 2. Train the JEPA world model

The reference training configuration targets a 24 GB CUDA GPU (RTX 3090 Ti), with BF16 mixed precision when supported.

```bash
python train_jepa.py \
    --data-dir data --output-dir runs/jepa --device cuda \
    --epochs 100 --samples-per-epoch 32768 --horizon 10 \
    --batch-size 64 --accumulation 2 --target-batch-size 128 \
    --no-gradient-checkpointing --seed 42
```

This trains the encoder and action-conditioned predictor from scratch, with a momentum target encoder and visual auxiliary objective. The reference model uses 384-dimensional tokens, eight transformer blocks, and six attention heads. Use `runs/jepa/best_motion.pt` for subsequent steps.

Gradient checkpointing is enabled by default in the training script. The reference command disables it with `--no-gradient-checkpointing` to avoid recomputing transformer activations during backpropagation. This improves training throughput at the cost of higher GPU memory usage.

For a lower-memory GPU, omit `--no-gradient-checkpointing` to enable activation recomputation and try `--batch-size 16 --accumulation 8 --target-batch-size 32` instead. These settings preserve an effective optimizer batch of 128 without reducing model capacity, but may train more slowly and need not reproduce identical training dynamics. Reduce the batch size further if required; memory requirements depend on the hardware and software environment.

### 3. Train the physical decoder

```bash
python train_decoder.py \
    --data-dir data --checkpoint runs/jepa/best_motion.pt \
    --output-dir runs/decoder --device cuda --seed 42
```

The JEPA checkpoint is frozen. The decoder is trained on clean encoded histories and evaluated separately on clean and predicted latents. Outputs include `runs/decoder/best.pt` and a local latent cache. Allow tens of GiB of free disk space for the reference-scale cache and sufficient RAM for loading the dataset. Reduce `--batch-size` and `--encode-batch` if GPU memory is limited; `--max-episodes-per-split` can limit cache size for development experiments.

The decoder records the SHA-256 of the exact JEPA checkpoint used during training. Do not overwrite or re-save that world-model file after training its decoder. When training another world model, train a matching decoder in a different output directory. No cost network needs to be trained.

### 4. Interactive demo

```bash
python demo.py --device cuda --horizon 5 \
    --world-model runs/jepa/best_motion.pt \
    --decoder runs/decoder/best.pt
```

The example starts with a five-step prediction horizon (H5); use `--horizon 15` or `--horizon 20` to explore longer forecasts. The two model paths can be changed to select any matching locally trained checkpoint pair. The scene editor needs no offline dataset. `SPACE` toggles execution; `N` steps once; `+`/`-` change the prediction horizon; `[`/`]` page through the forecast. CPU inference is also supported (`--device cpu`); add `--headless --seed 42` for a non-GUI run. Use `--help` on each CLI for options.

### 5. Evaluate the trained system

```bash
python evaluate_jepa.py --device cuda --data-dir data \
    --world-model runs/jepa/best_motion.pt --horizon 20
python benchmark.py --data-dir data --split test --output benchmarks/tasks.csv
python evaluate_mpc.py --device cuda --data-dir data \
    --world-model runs/jepa/best_motion.pt --decoder runs/decoder/best.pt \
    --tasks benchmarks/tasks.csv --horizons 1 5 10 15 20
```

The benchmark generator uses the simulator solely for offline task selection and optimal-cost evaluation; online planning receives only observations and a goal. Results are written to `runs/`. Regenerate the task CSV whenever the dataset changes. A fixed seed supports reproducibility, but identical outcomes across hardware/software versions are not guaranteed. Strict replication of a historical run additionally requires its exact configurations and benchmark selection.

## Small CPU pipeline check

The following separate, intentionally tiny experiment checks the data/training/inference interfaces without requiring a GPU. Its models are not expected to learn useful navigation; use the reference-scale recipe for performance experiments.

```bash
python generate_dataset.py --output-dir data/smoke --run-dir runs/smoke/dataset \
    --train-maps 4 --val-maps 4 --test-maps 4 --episodes-per-map 2 \
    --steps 24 --seed 42 --no-visualize
python train_jepa.py --device cpu --data-dir data/smoke --output-dir runs/smoke/jepa \
    --epochs 1 --samples-per-epoch 8 --batch-size 4 --accumulation 1 \
    --target-batch-size 8 --val-samples 8 --horizon 3 \
    --embed-dim 24 --depth 1 --num-heads 4 --no-gradient-checkpointing
python train_decoder.py --device cpu --data-dir data/smoke \
    --checkpoint runs/smoke/jepa/best_motion.pt --output-dir runs/smoke/decoder \
    --epochs 1 --samples-per-epoch 8 --batch-size 4 --encode-batch 8 \
    --val-samples 8 --width 32 --depth 1 --num-heads 4
python demo.py --device cpu --headless --seed 42 --horizon 5 \
    --world-model runs/smoke/jepa/best_motion.pt --decoder runs/smoke/decoder/best.pt \
    --output-dir runs/smoke/demo
```

## Source files

| File | Purpose |
| --- | --- |
| `generate_dataset.py` | Dynamic grid physics, rendering, dataset generation and validation |
| `data.py` | Visual history loaders and benchmark state access |
| `models.py` | Structured encoder, action-conditioned predictor, EMA target |
| `train_jepa.py` | Visual-only JEPA training with motion weighting and an appearance auxiliary objective |
| `evaluate_jepa.py` | Raw rollout, teacher-forced and counterfactual evaluation |
| `decoder.py` | Physical decoder architecture and checkpoint loading |
| `train_decoder.py` | Clean-latent supervised decoder training and rollout evaluation |
| `planning.py` | Bounded reference search, shared forecast, collision checks, graph MPC |
| `benchmark.py` | Deterministic task selection and offline shortest-path oracles |
| `evaluate_mpc.py` | Closed-loop evaluation and metrics |
| `demo.py` | Pygame scene editor, visualization and headless demo |
| `utils.py` | Shared training and IO utilities |

Generated data, weights, and training outputs stay local. Only source code, documentation, tests, and selected small demonstration figures belong in the public repository.
