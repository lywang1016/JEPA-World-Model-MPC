# JEPA World Model MPC

A reproducible implementation of action-conditioned JEPA world modeling and model predictive control for navigation in an 8 × 8 grid world with static and moving obstacles.

The project is organized into four technical components followed by a complete reproduction guide: the dynamic environment, the JEPA world model, the Physical Decoder, and the model predictive controller (MPC). The world model and Decoder are trained separately; the controller combines their outputs with classical planning. All data and model weights can be generated locally from the source code.

## Table of Contents

- [1. Environment and Navigation Task](#environment-and-navigation-task)
  - [Environment Specification](#environment-specification)
  - [Motion and Collision Rules](#motion-and-collision-rules)
  - [Motivation](#motivation)
  - [Interactive Demonstration](#interactive-demonstration)

- [2. JEPA World Model](#jepa-world-model)
  - [What Is Learned?](#what-is-learned)
  - [Encoder and Predictor: Inputs and Outputs](#encoder-and-predictor-inputs-and-outputs)
  - [Multi-step Self-supervised Training](#multi-step-self-supervised-training)
  - [Auxiliary Appearance Head](#auxiliary-appearance-head-how-the-latent-becomes-visually-measurable)
  - [Independent World Model Evaluation](#evaluating-the-learned-world-model-independently)
    - [Evaluation Metrics](#evaluation-metrics)
    - [Evaluation Protocols and Quantitative Comparison](#evaluation-protocols-and-quantitative-comparison)
    - [Main Result: Long-horizon Raw Autoregressive Prediction](#main-result-long-horizon-raw-autoregressive-prediction)
    - [Why This Matters for Navigation](#why-this-matters-for-navigation)

- [3. Physical Decoder](#physical-decoder)
  - [From Latent Tokens to Physical State](#from-latent-tokens-to-physical-state)
  - [Supervised Training with a Frozen JEPA](#supervised-training-with-a-frozen-jepa)
  - [Recorded Decoder Results](#recorded-decoder-results)

- [4. Model Predictive Control (MPC)](#model-predictive-control-mpc)
  - [Architecture and Objective](#architecture-and-objective)
  - [Recorded Closed-loop Reference Benchmark](#recorded-closed-loop-reference-benchmark)
  - [Effect of the MPC Prediction Horizon](#effect-of-the-mpc-prediction-horizon)

- [5. Installation and Reproduction](#installation-and-reproduction)
  - [Installation](#installation)
  - [Reproduce from Scratch](#reproduce-from-scratch)
    - [Generate the Dataset](#1-generate-the-dataset)
    - [Train the JEPA World Model](#2-train-the-jepa-world-model)
    - [Train the Physical Decoder](#3-train-the-physical-decoder)
    - [Interactive Demo](#4-interactive-demo)
    - [Evaluate the Trained System](#5-evaluate-the-trained-system)
  - [Small CPU Pipeline Check](#small-cpu-pipeline-check)
  - [Source Files](#source-files)

---

## Environment and navigation task

The experiments use a discrete 2D grid world with full-workspace visual observations designed to study whether a learned world model can support safe, goal-directed navigation in the presence of moving obstacles. The environment is deliberately simple in its geometry and physics, but can produce challenging situations involving narrow passages, detours, temporary blockages, and precisely timed movements.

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

### Motivation

A static map alone cannot tell a robot when a moving obstacle will block or clear a passage. This environment provides a controlled setting for learning temporal dynamics from visual histories and testing whether the resulting predictions can support navigation. The visual input covers the entire workspace, but obstacle heading and actual displacement are not explicitly rendered and must be inferred from the history.

### Interactive demonstration

The interactive simulator provides a visual overview of the environment and the complete planning system. Users can create custom scenes, place static and moving obstacles, set the robot's initial position and goal, and adjust the prediction horizon during execution.

![Interactive overview of the JEPA world model and MPC simulator](assets/overview.gif)

*The interface displays the live environment and selected trajectory, the static BFS cost field, candidate action costs, and the predicted future occupancy and obstacle motion. The controller executes one action before replanning (E1).*

## JEPA world model

### What is learned?

JEPA stands for **Joint-Embedding Predictive Architecture**. Instead of predicting future images directly, a JEPA learns an embedding of the observed world and predicts how that embedding will evolve. In this project the transition model is conditioned on the robot's action, so it can answer a useful question for planning: given the current visual history and a candidate action, what is the next latent state likely to be?

This is a small, action-conditioned JEPA implementation designed for an autonomous dynamic grid world, not a reproduction of a particular large-scale JEPA model. It retains spatial and temporal tokens rather than compressing the entire scene into a single vector. The learned representation must preserve both the robot's controllable motion and the obstacles' autonomous motion. The goal, physical state labels, simulator dynamics, and optimal navigation actions are not inputs or training targets of the world model.

### Encoder and Predictor: inputs and outputs

![JEPA Encoder and action-conditioned Predictor architecture](assets/jepa_architecture.svg)

Let `X_t` denote the three most recent observations, and `Z_t` their structured latent representation. The batch dimension is denoted by `B`. All shapes below refer to the reference model.

| Module | Input | Output |
| --- | --- | --- |
| Online Encoder | Three grayscale frames `[B, 3, 1, 32, 32]` | Latent history `[B, 3, 64, 384]` |
| Predictor | Latent `[B, 3, 64, 384]` and discrete action IDs `[B]` | Predicted next latent `[B, 3, 64, 384]` |

**Encoder.** A convolutional patch embedding maps each non-overlapping 4 × 4 image patch to a 384-dimensional token. Each of the three frames contributes 64 tokens, aligned with the 8 × 8 grid. Learned spatial and temporal positional embeddings are added before joint self-attention across all 192 tokens. Eight Transformer blocks with six attention heads produce the structured embedding; there is no CLS token or global pooling. Retaining the token layout gives the downstream decoder access to local geometry and temporal information.

**Predictor.** The action ID is mapped to a learned 384-dimensional embedding. Each of the eight Transformer blocks receives both an additional action token (193 tokens during attention) and an additive action projection. A residual update and normalization produce the predicted next three-frame latent state with exactly the same shape as the input. The same Predictor can therefore be applied recursively:

$$
Z_t = E_\theta(X_t), \qquad \widehat Z_{t+1}=P_\phi(Z_t,a_t)
$$

$$
\widehat Z_{t+k+1}=P_\phi(\widehat Z_{t+k},a_{t+k}).
$$

The output represents the next **history window**, not just a single frame. During a raw rollout, predicted latents are passed directly into the Predictor. No rendered image, newly observed future frame, or decoded physical state is fed back into that rollout.

### Multi-step self-supervised training

![JEPA training with online encoder, EMA target encoder, and recursive latent prediction](assets/jepa_training.svg)

The reference training horizon is **10 transitions**. Each complete training sample contains 13 consecutive observations (three initial frames plus ten future frames) and ten recorded actions. A shorter valid sequence is masked after its terminal transition; padded future steps do not contribute to the prediction loss.

1. The online Encoder encodes the initial three-frame history. The Predictor recursively predicts the following latent histories using the recorded actions.
2. A separate target Encoder encodes the corresponding *actual* sliding windows of future observations. Its weights are an exponential moving average (EMA) of the online Encoder, updated after each optimizer step with momentum 0.99. Gradients do not flow through the target branch.
3. The predicted and target latents are compared at each valid rollout step. The online Encoder, Predictor, and auxiliary appearance head are optimized jointly; the target Encoder is updated only by EMA.

The central objective is a weighted token-wise mean squared error between predicted and target embeddings. Motion-relevant patches are emphasized because static background otherwise dominates the image. The default weights are 10 for patches containing a dynamic obstacle in either adjacent history, 2 for other changed patches, and 1 otherwise. The newest frame receives an additional factor of 4.

The total loss also contains three anti-collapse regularizers (variance, covariance, and separation) and a local visual appearance objective. The appearance head predicts the four grayscale classes for the 16 pixels of each patch from both clean and predicted tokens. Its labels are derived directly from the recorded images, not simulator state annotations. This auxiliary visual objective anchors the embeddings to meaningful scene content; latent prediction remains the primary transition mechanism.

#### Auxiliary appearance head: how the latent becomes visually measurable

The JEPA embedding has no predefined physical meaning in its 384 feature channels. We therefore train a lightweight **Appearance Head** jointly with the Encoder and Predictor, using only the original grayscale images as reconstruction targets. This is a visual readout, not the separately trained Physical Decoder introduced in the next section.

The head is shared across all spatial and temporal tokens. It applies `Linear(384, 256) → GELU → Linear(256, 64)` to each token, producing 16 × 4 logits: four grayscale-class logits for each pixel in its 4 × 4 patch. The same head is trained on clean Encoder latents and recursively predicted latents. The appearance objective averages their weighted pixel-class cross-entropy losses; gradients update the head and the corresponding online Encoder/Predictor computation paths.

At evaluation time, the Appearance Head reads only the newest 64 spatial tokens of each predicted history. Each token yields the four class scores for its 16 pixels. After pixel-wise argmax, a grid cell is marked as dynamically occupied if any pixel in its patch has class 2. The same mask extraction is applied to the actual future image.

![Appearance Head: from predicted JEPA tokens to a visual image, grid-level occupancy masks and IoU](assets/jepa_appearance_readout.svg)

*The example illustrates how a predicted latent becomes a measurable occupancy mask. The 50% IoU in the diagram is illustrative; the experimental IoU below aggregates intersections and unions across held-out histories.*

Thus IoU is measured in the observable grid space, **not directly in the latent space**. The appearance head does not predict object heading or actual displacement, and is not used by the MPC. Those quantities are the responsibility of the later Physical Decoder. No reconstructed image or decoded physical state is fed back into the Predictor.

The resulting model learns from visual histories and actions alone, using a latent prediction objective plus an auxiliary visual reconstruction objective. Checkpoint selection (`best_motion.pt`) uses the mean validation dynamic-occupancy IoU of the appearance predictions at H1, H5, and H10.

### Evaluating the learned world model independently

Before integrating the JEPA into the controller, we evaluate the learned world model on its own. The central question is:

> **Starting with a real visual history, how accurately can the JEPA predict the future when it repeatedly consumes its own predicted latent states?**

This tests the learned dynamics, rather than the ability of an MPC algorithm to reach a goal. The reference JEPA is trained with a 10-step rollout objective, but we evaluate its predictions for up to 20 steps without retraining.

#### Evaluation metrics

We measure prediction quality in two complementary spaces. In **latent space**, the predicted embedding is compared with the EMA Target Encoder embedding of the real future history using mean squared error (MSE). In **observable space**, the frozen Appearance Head provides visual readouts, from which we calculate:

- **Dynamic occupancy IoU:** total intersection divided by total union of predicted and actual dynamic-obstacle grid masks at a given rollout step.
- **Joint scene exact match:** the fraction of histories whose robot, static-obstacle and dynamic-obstacle cell masks all match exactly at that step.
- **Robot-cell accuracy:** the fraction of histories whose robot cell mask matches the actual observation.

These visual metrics do not require the Physical Decoder. Lower latent MSE and higher visual scores indicate better predictions; latent MSE is meaningful primarily within the same learned representation.

#### Evaluation protocols and quantitative comparison

`evaluate_jepa.py` evaluates the frozen world model on held-out maps and recorded action sequences. It implements three complementary protocols:

![Comparison of raw autoregressive, teacher-forced and persistence evaluation protocols](assets/jepa_eval_protocol.png)

| Protocol | Information supplied at each step | What it measures |
| --- | --- | --- |
| **Raw autoregressive rollout (main result)** | Encode the initial three real frames once, then feed the previous predicted latent and the next recorded action into the Predictor. | Long-horizon forecasting under accumulated prediction error. |
| Teacher-forced prediction | Re-encode the actual three-frame history at each step, then predict one transition using the recorded action. | One-step predictive quality without propagating previous model errors. |
| Persistence baseline | Keep the initial observed frame unchanged at every future step; ignore the actions. | A simple non-learning reference for comparison. |

All protocols are compared on the same **2,919 held-out histories** that support a full 20-step rollout. The actions come from the recorded dataset, not from an MPC controller. Only teacher-forced prediction receives real future histories as inputs; raw rollout uses real future observations solely as evaluation targets. Persistence holds the initial observed image fixed for visual metrics and the initial EMA embedding fixed for latent MSE.

The following table reports the measured results for all three protocols at H1, H10 and H20.

| Horizon | Protocol | Dynamic occupancy IoU | Joint scene exact match | Robot-cell accuracy | Latent MSE |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | **Raw autoregressive** | 99.84% | 99.69% | 100.00% | 0.001656 |
| 1 | Teacher-forced | 99.84% | 99.69% | 100.00% | 0.001656 |
| 1 | Persistence | 11.42% | 1.03% | 34.87% | 0.048829 |
| 10 | **Raw autoregressive** | 99.61% | 99.59% | 100.00% | 0.002602 |
| 10 | Teacher-forced | 99.78% | 99.59% | 100.00% | 0.001558 |
| 10 | Persistence | 24.69% | 2.67% | 9.28% | 0.043205 |
| 20 | **Raw autoregressive** | 99.63% | 99.59% | 100.00% | 0.003459 |
| 20 | Teacher-forced | 99.92% | 99.83% | 100.00% | 0.001574 |
| 20 | Persistence | 29.35% | 2.06% | 5.69% | 0.042062 |

At H1, raw and teacher-forced predictions are identical because both start from the same real history. At H20, raw latent MSE is higher than teacher-forced MSE, revealing some accumulation of error in the representation. However, both retain visual scores above 99%. Persistence performs substantially worse, showing that copying the initial observation cannot explain the learned model's forecasting accuracy. The two reference protocols are empirical comparisons, not mathematical upper or lower bounds.

The full per-horizon measurements are available in [the evaluation CSV](assets/jepa_results.csv). The script also supports motion and action counterfactual tests.

#### Main result: long-horizon raw autoregressive prediction

For downstream planning, the most relevant protocol is raw autoregressive rollout: each predicted latent is passed directly to the next Predictor call, without re-encoding real future observations or using decoded outputs as feedback. The figure below isolates this protocol to show how accuracy evolves over all 20 steps on the same matched test cohort.

![Raw autoregressive JEPA dynamic occupancy IoU and joint scene exact match through H20](assets/jepa_results.png)

*The vertical axes are zoomed to 99–100% to reveal small changes in accuracy.*

At H20 the model achieves **99.63% dynamic occupancy IoU**, **99.59% joint scene exact match**, and **100.00% robot-cell accuracy**. Moreover, **99.01% of the histories have a correct joint scene at every step from H1 through H20**, not merely at the final step. This stricter prefix metric provides evidence of stable recursive prediction on the held-out environments, despite a training horizon of only 10 transitions.

#### Why this matters for navigation

A planner that searches into the future relies on the accuracy of the world model's forecasts. These results provide empirical evidence that the JEPA representation can support long-horizon forecasting in this held-out grid-world distribution. The next stage trains a Physical Decoder to extract the occupancy and motion quantities needed for collision-aware planning, without changing the latent dynamics.

**JEPA prediction quality and MPC task success remain separate measurements.** High forecast accuracy is not a guarantee of collision-free navigation or performance in arbitrary unseen scenes. The MPC horizon can be changed independently of the JEPA training horizon; closed-loop navigation is evaluated separately in the MPC section below.

## Physical Decoder

### From latent tokens to physical state

The latent state is useful for learning dynamics but does not directly expose the quantities a classical collision checker and graph planner require. A separately trained **Physical Decoder** reads the structured JEPA embedding and converts it into interpretable grid-level quantities. It is not the visual appearance head used during JEPA training, and it does not reconstruct images as part of planning.

![Physical Decoder architecture and supervised training](assets/physical_decoder.svg)

The input is the same `[B, 3, 64, 384]` representation produced by the Encoder or Predictor. The Decoder concatenates the three temporal tokens for each spatial cell, giving a 1,152-dimensional per-cell feature. An MLP projects this to 512 dimensions. Six spatial Transformer blocks with eight attention heads process the 64 spatial tokens. Each cell's local fused feature is concatenated with its contextual feature to produce a 1,024-dimensional representation. Independent heads predict the following outputs:

| Head | Raw output shape | Decoded meaning |
| --- | --- | --- |
| Robot | `[B, 64]` | One robot cell, selected by a 64-way argmax |
| Static occupancy | `[B, 64]` | Binary 8 × 8 static obstacle mask |
| Dynamic occupancy | `[B, 64]` | Binary 8 × 8 moving-obstacle mask |
| Direction | `[B, 64, 4]` | Cardinal heading of each occupied dynamic cell |
| Motion | `[B, 64, 5]` | Actual previous-to-current displacement of each occupied dynamic cell: four directions or stationary |
| Object count | `[B, 2]` | One or two dynamic objects, using pooled global features |

The occupancy logits are thresholded at zero (equivalent to sigmoid probability 0.5). Direction and motion classes are masked by predicted dynamic occupancy. **Heading and motion are different:** a blocked object may retain a heading while remaining stationary. Actual displacement, rather than heading alone, is required for detecting edge-swap collisions. The planner uses the robot cell, static and dynamic masks, and actual motion; heading and count are additional diagnostic outputs.

### Supervised training with a frozen JEPA

After JEPA training, the selected world-model checkpoint is frozen. The Physical Decoder is trained only on clean latents obtained by encoding real observation histories. The corresponding simulator annotations provide supervision: robot location, static map, dynamic mask, heading, actual displacement into the current cell, and object count. These labels are used **only in this second training stage**, not in JEPA training.

The loss sums categorical cross-entropy for the robot and object count, balanced binary cross-entropy for static occupancy, weighted binary cross-entropy for dynamic occupancy, and occupied-cell cross-entropy for heading and motion. Only Decoder parameters receive gradient updates.

At validation and test time, the same Decoder is applied to both clean latents and raw predicted latents (H1, H3, H5, H10, and H20 in the final evaluation). This tests whether the learned world-model states remain physically interpretable after recursive prediction. The Decoder neither corrects nor projects latents back onto a learned manifold: its output is read-only, and the Predictor always consumes its own raw latent output during rollout.

### Recorded decoder results

![Physical decoder held-out results](assets/decoder_results.png)

| Metric | H0: clean histories | H20: raw predicted latents |
| --- | ---: | ---: |
| Robot-cell accuracy | 100.00% | 100.00% |
| Dynamic occupancy IoU | 100.00% | 99.58% |
| Geometry exact | 100.00% | 99.54% |
| Actual motion accuracy | 99.98% | 99.96% |
| Heading accuracy | 98.12% | 98.39% |
| Joint exact | 97.08% | 97.05% |

The H0 and H20 cohorts contain 17,779 and 1,084 samples, respectively. This is a comparison across available cohorts, not a matched-endpoint comparison. High geometry and actual-motion accuracy persists at H20 despite training only on clean latents. The heading and joint-state metrics are lower; heading may be ambiguous when an obstacle is stationary. [Metric data](assets/decoder_results.csv).

## Model predictive control (MPC)

### Architecture and objective

The final controller combines learned visual dynamics with classical planning. Both the JEPA and Physical Decoder are frozen during online navigation. No learned value or cost network is required.

![Shared space-time JEPA MPC architecture](assets/mpc_architecture.svg)

At every control cycle, the planner:

1. Encodes the most recent three real observations and decodes the current robot cell, static map, and dynamic occupancy. It computes a reverse breadth-first search (BFS) distance field from the supplied goal on the decoded static map.
2. Starting from the current Encoder latent, searches for any predicted-safe H-step reference action sequence using bounded depth-first search. For each expanded prefix, the same JEPA Predictor generates the five candidate next latents, and the frozen Physical Decoder reads each candidate's robot position, dynamic occupancy and actual motion. The next Predictor call consumes the selected **raw predicted latent**, never the decoded state. Unsafe or kinematically inconsistent branches are rejected; backtracking reuses predicted prefixes. The reference is not required to be task-optimal.
3. Uses the reference rollout to construct a **shared space-time forecast** of dynamic occupancy and actual motion. In this environment obstacle dynamics are autonomous, so their true evolution is independent of the robot's chosen actions. Learned predictions may still differ between action sequences; the verification step below checks this assumption for the selected path.
4. Solves the finite-horizon planning problem by exact layered dynamic programming over robot cells and time, retaining first-action groups for the diagnostic costs. Known robot kinematics are applied on the decoded static map; vertex and edge collisions are rejected using the shared forecast. No additional neural inference is needed for the graph search itself.
5. Verifies the selected path with a raw JEPA rollout (or reuses the already validated reference prefix if identical). Decoded robot positions, collision status, dynamic occupancy, and occupied-cell motion must agree with the shared forecast. If verification fails, the planner tries a different reference under a shared budget, without reducing H. When the budget is exhausted, no action is executed; there is no exhaustive-search fallback or unverified WAIT command.
6. Executes only the first accepted action and obtains a new observation. It then repeats the entire planning process (execution horizon E=1).

The finite-horizon objective is the sum of action costs plus a terminal static-distance estimate:

$$
J(a_{t:t+K-1})=\sum_{k=0}^{K-1} c(a_{t+k})+D_{\mathrm{static}}(p_{t+K},g),
\qquad K\le H.
$$

Here `c` is 1 for a movement command (even if blocked) and 0.5 for waiting. `D_static` is the reverse-BFS distance to the goal in movement units, ignoring dynamic obstacles; it is infinite for unreachable cells. A trajectory may end before H only on safe goal arrival, with zero terminal distance. Otherwise K=H. The graph search is exact **for the decoded static map, shared forecast, and finite-horizon objective**; it does not guarantee globally optimal or collision-free execution in the actual environment.

Reference search and verification are bounded per decision by default to 128 reference parent expansions and 5 complete reference attempts. The user may choose any positive prediction horizon compatible with the search budget. A longer horizon requires more model inference and may accumulate prediction error; it is not universally better.

### Recorded closed-loop reference benchmark

![Shared-graph MPC benchmark results](assets/mpc_results.png)

The archived 485-task benchmark below was measured with the earlier shared-graph implementation (V2), which permitted a short-horizon exhaustive fallback. It is **not** a full benchmark of the final no-fallback controller published here. The same frozen world model and physical decoder were used. At H5, 482/485 tasks succeeded (99.38%), with zero collisions and three timeouts; weighted efficiency on successful episodes was 99.84%, and the mean amortized decision time was 14.84 ms (37.41 Predictor samples per decision). Fallback was used for 0.38% of decisions. The H5/H15 recordings below demonstrate the final controller qualitatively; a complete quantitative evaluation of that controller is not included in the available results. [Metric data](assets/mpc_results.csv).

### Effect of the MPC prediction horizon

The following recordings compare two prediction horizons in the same challenging dynamic environment (Task 367), using the same trained JEPA world model, physical decoder, planning objective, and one-step execution horizon. Only the MPC prediction horizon is changed; the JEPA model was not retrained.

#### Short horizon (H = 5): repeated waiting

![Short-horizon MPC with H5 trapped in repeated waiting](assets/demo_H5.gif)

*With a five-step prediction horizon, the controller becomes trapped in repeated waiting and fails to reach the goal in this task. The short-horizon objective does not reveal the benefit of the longer detour.*

#### Long horizon (H = 15): successful navigation

![Long-horizon MPC with H15 successfully navigating to the goal](assets/demo_H15.gif)

*With a fifteen-step prediction horizon, the controller identifies an alternative route and successfully reaches the goal without retraining the model or changing the planning objective.*

This example illustrates the benefit of using a longer lookahead in MPC when the learned forecast is sufficiently accurate. It is not a direct measurement of JEPA prediction accuracy; that is evaluated separately in `evaluate_jepa.py`. It is a qualitative comparison in a selected challenging scene, not a guarantee that increasing the horizon always improves performance.

## Installation and reproduction

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
# For CUDA, install the appropriate PyTorch build for your system first.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Reproduce from scratch

This is a source-only repository. Datasets, model checkpoints, and training caches are generated locally and are not distributed. No external dataset, pretrained checkpoint, or symbolic link to another project is required. Run the commands from the repository root in the activated environment.

#### 1. Generate the dataset

```bash
python generate_dataset.py \
    --output-dir data --seed 42 \
    --train-maps 16384 --val-maps 256 --test-maps 512 \
    --episodes-per-map 8 --steps 32 --no-visualize
```

This creates `data/train.npz`, `data/val.npz`, and `data/test.npz` with 131,072, 2,048, and 4,096 episodes, respectively. Static maps are distinct across splits. Dataset generation includes physics and transition validation. The reference-scale dataset requires several GiB of RAM even though the compressed files are smaller. Reduce map counts for a smaller experiment.

#### 2. Train the JEPA world model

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

#### 3. Train the physical decoder

```bash
python train_decoder.py \
    --data-dir data --checkpoint runs/jepa/best_motion.pt \
    --output-dir runs/decoder --device cuda --seed 42
```

The JEPA checkpoint is frozen. The decoder is trained on clean encoded histories and evaluated separately on clean and predicted latents. Outputs include `runs/decoder/best.pt` and a local latent cache. Allow tens of GiB of free disk space for the reference-scale cache and sufficient RAM for loading the dataset. Reduce `--batch-size` and `--encode-batch` if GPU memory is limited; `--max-episodes-per-split` can limit cache size for development experiments.

The decoder records the SHA-256 of the exact JEPA checkpoint used during training. Do not overwrite or re-save that world-model file after training its decoder. When training another world model, train a matching decoder in a different output directory. No cost network needs to be trained.

#### 4. Interactive demo

```bash
python demo.py --device cuda --horizon 5 \
    --world-model runs/jepa/best_motion.pt \
    --decoder runs/decoder/best.pt
```

The example starts with a five-step prediction horizon (H5); use `--horizon 15` or `--horizon 20` to explore longer forecasts. The two model paths can be changed to select any matching locally trained checkpoint pair. The scene editor needs no offline dataset. `SPACE` toggles execution; `N` steps once; `+`/`-` change the prediction horizon; `[`/`]` page through the forecast. CPU inference is also supported (`--device cpu`); add `--headless --seed 42` for a non-GUI run. Use `--help` on each CLI for options.

#### 5. Evaluate the trained system

```bash
python evaluate_jepa.py --device cuda --data-dir data \
    --world-model runs/jepa/best_motion.pt --horizon 20
python benchmark.py --data-dir data --split test --output benchmarks/tasks.csv
python evaluate_mpc.py --device cuda --data-dir data \
    --world-model runs/jepa/best_motion.pt --decoder runs/decoder/best.pt \
    --tasks benchmarks/tasks.csv --horizons 1 5 10 15 20
```

The benchmark generator uses the simulator solely for offline task selection and optimal-cost evaluation; online planning receives only observations and a goal. Results are written to `runs/`. Regenerate the task CSV whenever the dataset changes. A fixed seed supports reproducibility, but identical outcomes across hardware/software versions are not guaranteed. Strict replication of a historical run additionally requires its exact configurations and benchmark selection.

### Small CPU pipeline check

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

### Source files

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
