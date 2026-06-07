---
marp: true
theme: default
paginate: true
style: |
  section {
    font-size: 22px;
    padding: 40px 50px;
  }
  h1 { font-size: 36px; color: #1a3a5c; }
  h2 { font-size: 28px; color: #1a3a5c; border-bottom: 2px solid #1a3a5c; padding-bottom: 4px; }
  h3 { font-size: 22px; color: #2c6fad; }
  table { font-size: 18px; }
  img { max-height: 380px; display: block; margin: auto; }
  section.title { text-align: center; }
  section.title h1 { font-size: 42px; margin-top: 80px; }
  .columns { display: grid; grid-template-columns: 1fr 1fr; gap: 2em; }
  blockquote { border-left: 4px solid #2c6fad; background: #f0f5fb; padding: 8px 16px; font-style: normal; }
---

<!-- _class: title -->

# Enhancing Predictive Gait Simulations Through Optimized Pose Priors

**Bachelor Thesis Defense**

Xiang Wang
Friedrich-Alexander University Erlangen-Nuremberg, 2026

Supervisor: M.Sc. Markus Gambietz · Co-Supervisor: M.Sc. Theodoros Balougias
Examiner: Prof. Dr. Anne Koelewijn

<!--
Welcome. My thesis addresses how to make predictive gait simulations produce more realistic movement by adding a learned biomechanical prior. I will walk you through the motivation, my methodology, the key results, and what we can take away from this work. The talk is structured to take about 30 minutes.
-->

---

## Motivation: Why Predictive Gait Simulation?

- Predictive simulations generate walking/running **without tracking measured trajectories**
- Enable study of gait under conditions **difficult to measure experimentally**
  (prostheses, disease, extreme loads, pathological patterns)
- Clinically relevant: walking speed is a functional vital sign [Middleton 2015]
- Used for assistive device design, rehabilitation planning, injury risk assessment

![height:300px](latex/Bilder/gait_phases_msk.png)

<!--
Predictive gait simulation is valuable because it generates motion purely from physics — a musculoskeletal model and an optimal-control problem — without needing measured joint trajectories. This makes it possible to simulate conditions that are hard or dangerous to measure directly, such as extreme loads or pathological gait patterns. From a clinical perspective, gait quality correlates strongly with health outcomes — walking speed alone is a functional vital sign. So improving simulation quality has direct downstream impact on prosthetics design, rehabilitation, and injury prevention.
~90 seconds
-->

---

## Problem: A Physically Valid Solution Can Look Unrealistic

- OCP solutions satisfy **mechanical constraints** but objective function weights are hand-tuned
- Small weight changes → large motion quality differences
- **A solution can be mechanically feasible yet biomechanically implausible**
- No-VAE baseline Joint Score: **13.74°** mean MAE (hip, knee, ankle vs. reference)

> "A solution can therefore satisfy the mechanical constraints of the OCP while still showing unrealistic gait behaviour."

[TODO: redraw pipeline overview figure — method_workflow.png was not included in final thesis]

<!--
The core problem is that while optimal-control solutions satisfy physics constraints, they are sensitive to the exact weights in the objective function. Change a weight slightly and the predicted gait can look very different. Our baseline — running the OCP without any pose prior — achieves a Joint Score of 13.74 degrees mean MAE across hip, knee, and ankle. That means the predicted joint angles are on average 13.74 degrees away from published reference data. This is the gap we are trying to close.
~90 seconds
-->

---

## Research Gap

- Prior work uses **hand-crafted regularisation** (tracking costs, symmetry constraints)
- Computer vision has successful learned pose priors: VPoser [Ghorbani 2019], Pose-NDF, DPoser
- **No established method** for coupling a learned prior to a biomechanical direct-collocation OCP
- Open question: how to convert a **vector-valued VAE residual into a scalar OCP cost**

![height:300px](latex/Bilder/vposer.jpg)

<!--
Prior work in biomechanical simulation typically regularises gait via manually tuned tracking terms or symmetry penalties. Computer vision has developed powerful learned pose priors — VPoser being the most prominent — but these target the whole-body human pose manifold for graphics applications, not biomechanical feasibility. No established method exists for coupling such a prior to a direct-collocation OCP. The central open question is how to reduce the vector-valued VAE reconstruction error to a single scalar that a gradient-based solver like IPOPT can optimise reliably.
~60 seconds
-->

---

## Research Questions

1. **Can** a VAE-based biomechanical prior improve predictive gait simulations?
2. **Which input space** (joint angles, velocities, moments, GRF features) provides the most useful prior?
3. **How should the vector-valued VAE residual be aggregated** into a scalar OCP cost?
4. What are the trade-offs between **kinematic accuracy**, **GRF accuracy**, and **solver convergence**?

<!--
These four questions drive the entire experimental design. The first is the existence question — does a learned prior help at all? The second and third are the main design questions: what do we feed the VAE, and how do we turn its output into something the OCP solver can use. The fourth captures the multi-objective nature of the problem — a prior that improves joint angles might hurt convergence or GRF quality, and vice versa.
~60 seconds
-->

---

## Method Pipeline

<div class="columns">
<div>

**Three stages:**

1. **Train VAE** on AddBiomechanics dataset
   → learns biomechanical pose manifold

2. **Couple prior to OCP**
   → reconstruction error added as soft cost

3. **Evaluate** simulations
   → compare joint angles and GRF vs. Winter / Fukuchi / Falisse2019 references

</div>
<div>

![](latex/Bilder/vae_ocp_inference.png)

</div>
</div>

<!--
The method has three stages. First, we train a VAE on a large dataset of processed biomechanical motion data. The VAE learns what combinations of joint angles, velocities, and forces are biomechanically typical. Second, at OCP solve time, we query the VAE at every collocation node and add the reconstruction error as a soft penalty to the objective function. Third, we evaluate the resulting simulations against three published reference datasets. Let me now go through each stage in detail.
~90 seconds
-->

---

## Musculoskeletal Model & Optimal-Control Formulation

- **Model:** `gait3d_pelvis213` — 33 DOF, 80 muscles (40 per side)
- **OCP:** direct collocation with IPOPT solver (BioMAC-Sim-Toolbox)
- **State variables:** generalised coordinates q, velocities q̇, muscle activations
- **Contact:** smooth foot-ground contact model (Millard 2019)
- **Task:** periodic running (2.73 m/s) and walking (1.33 m/s), 50 collocation nodes (half cycle, sym=1)

<div class="columns">
<div>

![](latex/Bilder/collocation_nodes.png)

</div>
<div>

![](latex/Bilder/activation_effort.png)

</div>
</div>

<!--
The musculoskeletal model has 33 degrees of freedom and 80 muscles. We use direct collocation, meaning the continuous dynamics are discretised into collocation nodes, and all node states are optimised simultaneously by IPOPT. The simulation covers one symmetric half gait cycle — 50 collocation nodes — and the solution is periodic. We test at two speeds: 1.33 metres per second for walking and 2.73 metres per second for running. The DOF note worth mentioning: the AddBiomechanics dataset uses the Rajagopal model with 37 DOFs. The four wrist DOFs absent from the gait3d model are zero-padded inside each VAE wrapper before inference.
~90 seconds
-->

---

## Training Data: AddBiomechanics Dataset

- **Source:** AddBiomechanics dataset [Werling et al., ECCV 2024] — publicly available
- **Content:** large-scale processed motion capture with IK, inverse dynamics, GRF
- **Preprocessing:** per-subject standardisation → per-feature z-score normalisation
- **27 non-pelvis joint angles** as base signal (q-space)
- Additional features concatenated per input configuration (q̇, M, M_ankle, F)

![height:300px](latex/Bilder/addbiomechanics_dataset_figure.png)

<!--
The VAE is trained on the AddBiomechanics dataset, a large-scale public collection of processed biomechanical motion capture data. It provides inverse-kinematics joint angles, inverse-dynamics joint moments, and ground-reaction forces. We use 27 non-pelvis joint angles as the base representation — these correspond to the non-pelvis DOFs of the gait3d model. Depending on the input configuration, we concatenate additional features. All features are standardised per-feature before training.
~75 seconds
-->

---

## VAE Architecture: Reconstruction Error as Biomechanical Prior

<div class="columns">
<div>

**Training objective (standard VAE + KL):**
- Encoder: x → μ_z, σ_z
- Reparametrisation: z = μ_z + ε·σ_z
- Decoder: z → μ_θ(z) [+ σ²_θ(z) for NLL variant]
- Input dim D: 27–81 depending on configuration
- Latent dim d_z = 24

**At OCP inference:**
- Feed collocation state x_k through VAE
- Residual r_k = x_k − μ_θ(encoder(x_k))
- Add scaled ‖r_k‖² to objective

</div>
<div>

![](latex/Bilder/vae_architecture_training.png)

</div>
</div>

<!--
The VAE has a standard encoder-decoder structure. The encoder maps a biomechanical state to a latent distribution, the reparametrisation trick samples a latent code, and the decoder reconstructs the input. At OCP inference time, we do not sample — we use the encoder mean directly. The reconstruction residual r_k is the difference between the OCP state at node k and what the VAE predicts it should be. A state that lies on the learned pose manifold produces near-zero residual; an unrealistic state produces large residual. We penalise this in the OCP objective.
~90 seconds
-->

---

## Input Configurations: 8 Biomechanical Feature Spaces

| Name | Variables | Dim D |
|------|-----------|-------|
| `q` | joint angles | 27 |
| `q_qdot` | angles + velocities | 54 |
| `q_M` | angles + joint moments | 54 |
| `q_M_ankle` | angles + ankle moments | 29 |
| `q_qdot_M` | angles + vel + moments | 81 |
| `q_qdot_M_ankle` | angles + vel + ankle moments | 56 |
| `F` | angles + GRF features | 31 |
| `q_dot_F` | angles + vel + GRF features | 58 |

- **q̇ is the most discriminating feature:** all 10 top-ranked cells contain velocities
- **Force features (F) reduce convergence reliability** — discontinuous GRF at flight/contact

<!--
We compare eight input configurations. The table shows what goes into the VAE and the resulting input dimension. The key finding is that joint velocities are essential — all 10 top-ranked strategy-configuration pairs contain q-dot. Velocities break the phase ambiguity: the same joint angle occurs at both load acceptance and swing initiation, but the angular velocities differ. Force-containing configurations converge less reliably because the vertical GRF is zero during flight phase, creating steep gradient cliffs at the flight-to-contact boundary.
~75 seconds
-->

---

## Why Aggregation and Scaling Matter

- VAE outputs **D-dimensional residual vector** — OCP needs a **scalar cost**
- Naive sum: features with different physical units and scales dominate unfairly
- Under-scaled prior: VAE is ignored by solver
- Over-scaled prior: OCP becomes ill-conditioned, convergence fails
- **Central thesis question:** which aggregation of r_k → ℓ_VAE,k is optimal?

$$\ell^{(m)}_{\text{VAE},k} = \frac{1}{D}\sum_{i=1}^{D}\left(s_i^{(m)}\, r_{k,i}\right)^2$$

Five strategies M1–M5 differ only in how s_i is chosen.

![height:180px](latex/Bilder/vae_mse_vs_nll.png)

<!--
This is the methodological heart of the thesis. Once we have the residual vector, we need to reduce it to a scalar. If we simply sum the squared residuals, features with large physical magnitudes — like joint moments in Newton-metres — will dominate over joint angles in degrees. If we scale the prior weight too low, the solver ignores it. Too high and the OCP becomes ill-conditioned. The five strategies M1 through M5 share the same MSE- or NLL-trained VAE but differ only in how the scale factors s_i are computed.
~90 seconds
-->

---

## M1: Fixed Reference Scaling

- **Scale:** uniform, manually set reference scale per feature group
- **Formula:** s_i fixed (not data-driven); same for all training samples
- **Role:** baseline — no model-specific residual statistics used
- **Convergence:** 7/8 Optimal (F configuration: Restoration Failed)
- **Joint Score (best cell):** q_qdot_M_ankle, rank 10 (6.16°)

> Provides a simple upper bound — any adaptive strategy should outperform M1 on average.

<!--
M1 is the simplest strategy. Scale factors are fixed by hand, not derived from the VAE or the data. Its role is to establish a baseline: can we do better than a naive fixed penalty? M1 converges on 7 of 8 configurations, with only the force configuration failing. Its best result (6.16 degrees Joint Score) places it 10th in the overall ranking, confirming that adaptive aggregation is necessary.
~60 seconds
-->

---

## M2: Group Data-Scale Weighting

- **Scale:** for feature group G, use minimum per-feature training standard deviation in G
  s_i = min_{j ∈ G} σ_j
- **Group structure:** q-angles, q̇-velocities, joint moments, ankle moments, GRF
- **Rationale:** conservative group summary — does not over-weight low-variance features
- **Convergence:** 8/8 Optimal ✓
- **Best result:** rank 15 range — reliable but not top-performing

<!--
M2 is the first data-driven strategy. For each feature group, it uses the minimum per-feature standard deviation in that group as the scale factor. The minimum is conservative: it avoids over-weighting the noisiest feature in a group. M2 converges on all 8 configurations, which is a good sign for reliability. However, it does not reach the top-10, suggesting that group-level minimum statistics are not the most informative summary.
~60 seconds
-->

---

## M3: Group Inverse-RMS with q-Anchor (Best Strategy)

**Step 1 — Per-group RMS on training residuals:**
$$\text{RMS}_G = \sqrt{\frac{1}{N_r |G|}\sum_{n,i\in G} r_{n,i}^2}$$

**Step 2 — Raw inverse scale:**
$$s_{i,\text{raw}} = \frac{1}{\text{RMS}_G(i) + \varepsilon}$$

**Step 3 — q-anchor calibration** (q* = 2, empirically chosen):
$$s_i^{(3)} = s_{i,\text{raw}} \cdot \frac{q^*}{\bar{s}_{q,\text{raw}}}$$

- Down-weights groups the VAE reconstructs poorly; up-weights groups it reconstructs well
- **Convergence: 8/8 Optimal** — only strategy to achieve this with top accuracy
- **Best Joint Score: 3.88°** (rank 1)

<!--
M3 is the recommended strategy. The key idea is to weight each feature group by the inverse of how well the VAE reconstructs it — if the VAE is bad at reconstructing a group, we trust it less and give it less weight. The q-anchor then rescales all weights so that the q-group average precision equals q-star equals 2. This preserves the relative ratios between groups while controlling the absolute gradient magnitude. M3 achieves a Joint Score of 3.88 degrees and converges on all 8 configurations — the only strategy to combine top kinematic accuracy with full convergence reliability.
~90 seconds
-->

---

## M4: Per-Feature Inverse Standard Deviation

- **Scale:** individual per-feature inverse training standard deviation
  s_i = 1 / (σ_i + ε)
- **Granularity:** highest of all four MSE strategies — no group averaging
- **Strength:** achieves lowest walking MAE on q_qdot_M_ankle — **2.74°** (rank 2)
- **Weakness:** large scale spread → 3 convergence failures (q_M, q_qdot_M, F)
- **No q-anchor** (per-feature anchor would be ambiguous)

> Reaches lower task-specific minima but sacrifices reliability.

<!--
M4 pushes granularity to the individual feature level. Each feature has its own inverse-standard-deviation weight. On the best cell — q_qdot_M_ankle — it achieves a walking MAE of 2.74 degrees, which is actually the single lowest walking MAE in the entire experiment. However, the wide spread of per-feature scale factors introduces numerical sensitivity. Three configurations fail to converge. This is the accuracy-vs-reliability trade-off in its clearest form.
~60 seconds
-->

---

## M5: Heteroscedastic NLL Weighting

- **Different VAE:** decoder outputs both μ_θ(z) **and** log σ²_θ(z) per feature
- **State-dependent precision:** λ_i(z_k) = exp(−clip(log σ²_θ(z_k), −7, 7))
- **Three required stabilisations in OCP:**
  1. Inference-time clamp [−7, 7] on log-variance
  2. Detach log-variance from autograd (prevent gradient exploitation)
  3. q-anchor normalisation on precision vector (median q-precision = 1)
- **Best GRF** agreement on F-containing configs
- **Least reliable:** 4/8 convergence failures

![height:200px](latex/Bilder/vae_mse_vs_nll.png)

<!--
M5 uses a fundamentally different VAE: the decoder also predicts a per-feature variance, making the weighting state-dependent. Features the model is uncertain about receive lower precision weights; confident features receive higher weights. However, making this work inside an OCP required three stabilisations. Without clamping, extreme log-variances arise. Without detaching the log-variance from autograd, the solver exploits variance gradients as a shortcut. Without q-anchor normalisation, the absolute cost magnitude varies across configurations. Despite all this, M5 fails on 4 of 8 configurations.
~90 seconds
-->

---

## Experiment Matrix: 5 × 8 = 40 Cells

- **5 strategies** × **8 input configurations** = **40 (strategy, config) cells**
- Each cell: running OCP + walking OCP evaluated independently
- **Joint Score** = mean of aligned running and walking joint MAE (hip, knee, ankle)
- **FFT phase alignment** used before MAE computation (maximise cross-correlation with hip flexion reference)

[TODO: convert `latex/Bilder/results/joint_score_heatmap.pdf` → `joint_score_heatmap.png` for rendering]

<!--
The experimental matrix is 5 strategies times 8 input configurations giving 40 cells. Each cell is an independent OCP run — running at 2.73 metres per second and walking at 1.33 metres per second. The Joint Score is the mean of the aligned running and walking MAE averaged over hip, knee, and ankle. We use FFT-based phase alignment before computing MAE because the simulation may produce a correct gait cycle that is simply phase-shifted relative to the reference.
~60 seconds
-->

---

## OCP Convergence Results (Table 3.1)

| Strategy | Optimal | Max Iter Exceeded | Restoration Failed |
|----------|---------|-------------------|--------------------|
| M1 | 7/8 | 0 | 1 (F) |
| M2 | **8/8** | 0 | 0 |
| **M3** | **8/8** | 0 | 0 |
| M4 | 5/8 | 2 (q_M, F) | 1 (q_qdot_M) |
| M5 | 4/8 | 1 (F) | 3 (q, q_qdot_M, q_dot_F) |

- **M2 and M3** are the only fully reliable strategies
- Force configurations (F, q_dot_F) are the most problematic across all strategies
- M5 failures concentrated in q (pure angle, no anchor info) and q_dot_F (force + velocity)

<!--
Convergence is a prerequisite for meaningful results. M1, M2, and M3 are relatively reliable. M4 and M5 both have significant failure rates. The force configurations are consistently the hardest — the discontinuous vertical GRF during flight phase creates steep gradient cliffs that IPOPT cannot navigate. M5 fails most catastrophically on the pure-angle q configuration, which may be because without velocities there is not enough gradient signal to guide the solver through the NLL landscape.
~75 seconds
-->

---

## Joint-Kinematic Results: Top-10 Ranking (Table 3.2)

| Rank | Strategy | Config | Run MAE | Walk MAE | **Joint Score** |
|------|----------|--------|---------|----------|----------------|
| 1 | **M3** | q_qdot_M | 4.02° | 3.73° | **3.88°** |
| 2 | M4 | q_qdot_M_ankle | 6.66° | 2.74° | 4.70° |
| 3 | M5 | q_qdot_M_ankle | 6.36° | 3.57° | 4.97° |
| 4 | M3 | q_qdot_M_ankle | 5.02° | 5.20° | 5.11° |
| 5 | M3 | q_qdot | 5.42° | 5.39° | 5.40° |
| … | | | | | |
| — | **no-VAE** | — | — | — | **13.74°** |
| — | Falisse2019 | — | — | — | **10.42°** |

- **All 10 top cells contain q̇** — velocities are essential
- M3 places 3 entries in top 5

<!--
Here are the key numbers from Table 3.2. M3 on q_qdot_M achieves a Joint Score of 3.88 degrees — compared to 13.74 for the no-VAE baseline, that is a 72% improvement. Crucially, we also beat the published Falisse2019 reference simulation at 10.42 degrees. Notice that every single entry in the top 10 contains joint velocities. This is one of the clearest findings in the entire study.
~90 seconds
-->

---

## Best Result: M3 on q_qdot_M

<div class="columns">
<div>

**Running** (vs. Fukuchi HGC reference)
- Run MAE: **4.02°** (hip 3.13°, knee 2.90°, ankle 6.03°)

![](latex/Bilder/results/M3_q_qdot_M_running_joints.png)

</div>
<div>

**Walking** (vs. Winter reference)
- Walk MAE: **3.73°** (hip 1.25°, knee 5.80°, ankle 4.15°)

![](latex/Bilder/results/M3_q_qdot_M_walking_joints.png)

</div>
</div>

<!--
These are the joint angle comparison plots for the best-performing cell: M3 on q_qdot_M. On the left is the running task compared against the Fukuchi half-gait-cycle averaged reference. On the right is the walking task compared against Winter normative data. The hip and knee track the reference closely. The ankle shows higher error — particularly in running — likely because ankle push-off kinematics are highly sensitive to contact model parameters and foot-ground stiffness.
~90 seconds
-->

---

## Ground-Reaction-Force Agreement (Table 3.7)

| Cell | Walk GRF MAE (BW) | Run GRF MAE (BW) |
|------|-------------------|------------------|
| M3 q_qdot_M | 0.053 | 0.095 |
| M4 q_qdot | 0.034 | 0.083 |
| M5 q_dot_F | 0.041 | 0.190 |
| M5 q_qdot_M_ankle | 0.060 | 0.105 |
| **no-VAE** | **0.077** | **0.305** |
| Falisse2019 | 0.048 | n/a |

<div class="columns">
<div>

![](latex/Bilder/results/M3_q_qdot_M_walking_GRF.png)

</div>
<div>

![](latex/Bilder/results/M3_q_qdot_M_running_GRF.png)

</div>
</div>

<!--
GRF improvement is a secondary benefit of the prior. The no-VAE running GRF MAE is 0.305 body weights — quite poor. M3 on q_qdot_M reduces this to 0.095 body weights, a 69% improvement, even though q_qdot_M contains no explicit force features. This suggests the joint kinematics and the GRF are tightly coupled through the musculoskeletal dynamics, and getting kinematics right also improves forces. The walking GRF is already reasonable without a prior, with more modest improvements.
~75 seconds
-->

---

## NLL-Specific Behaviour (M5)

- Decoder variance exhibits **clipping saturation** at log-variance boundaries ±7
- **q-features dominate precision** — after q-anchor normalisation, non-q features receive relative weights
- **Gradient instability** without log-variance detachment from autograd
- M5 gives best **GRF agreement** on F-configs (M5+q_dot_F walk GRF: 0.041 BW)
- M5 should be interpreted as an **NLL-inspired weighting mechanism**, not a calibrated probabilistic model

![height:230px](latex/Bilder/results/M5_q_qdot_F_walking_GRF.png)

<!--
M5's learned variance turns out to require three stabilisations to function at all. The variance prediction saturates at the clipping boundaries, the q-features dominate the precision vector due to their low reconstruction error, and without detaching the log-variance from autograd the solver exploits variance gradients. Despite all this, M5 does produce the best GRF agreement on force-containing configurations. But it should not be interpreted as a calibrated uncertainty model — the learned variance reflects numerical convenience more than true epistemic uncertainty about gait.
~75 seconds
-->

---

## Failure Cases & Limitations

**Failure modes identified:**
- **Restoration Failed:** IPOPT cannot find a feasible point — often F-configurations
- **Max Iterations:** solver makes progress but does not converge — often M4 on q_M
- **Poor kinematic cells:** angle-only configs (q, q_M) — phase ambiguity unresolved

**Structural limitations:**
- Frame-wise VAE: no temporal coupling between consecutive collocation nodes
- GRF representation: horizontal shear reduced to magnitude (no direction)
- Single outer weight w_VAE = 10³ for all configs — config-specific tuning not explored
- Single gait3d model at two fixed speeds — generalisability unclear

[TODO: convert `latex/Bilder/results/stick_compare_M3good_vs_M5bad_walk.pdf` → PNG]

<!--
The failure analysis reveals two distinct failure modes. Restoration failed means IPOPT cannot even find a feasible starting point — this is the most severe failure and is concentrated in force configurations. Maximum iterations exceeded means the solver is making progress but the problem is too stiff to converge within the node budget. The structural limitations are important for contextualising results: the frame-wise VAE ignores temporal structure, the GRF features discard directional information, and we never tuned w_VAE or q-star per configuration.
~75 seconds
-->

---

## Discussion: Why M3 Worked Best

**Three properties that matter:**

| Property | M1 | M2 | M3 | M4 | M5 |
|----------|----|----|----|----|-----|
| Model-aware (data-driven scale) | ✗ | ✓ | ✓ | ✓ | ✓ |
| Numerically stable (bounded spread) | ✓ | ✓ | ✓ | ✗ | ✗ |
| Calibrated gradient magnitude (q-anchor) | ✗ | ✗ | ✓ | ✗ | partial |

- **Aggregation > Architecture:** M1–M4 share the same trained VAE — their performance spread is comparable to the spread across input configs within a single strategy
- **q-anchor is essential:** without it, even model-aware strategies produce inconsistent gradient magnitudes across configs
- **Velocity is essential:** resolves gait-phase ambiguity that posture alone cannot

<!--
The central message of the discussion is that aggregation — not the VAE architecture — is the primary determinant of performance. M1 through M4 all use exactly the same trained MSE VAE. Their Joint Score spread across configurations is as large as the spread across strategies within a single configuration. M3 succeeds because it combines all three properties: data-driven weighting from the RMS residuals, bounded scale spread from group averaging, and calibrated gradient magnitude from the q-anchor. Any strategy missing one of these properties suffers either poor accuracy or convergence failures.
~90 seconds
-->

---

## Conclusion

> **Learned biomechanical priors can substantially improve predictive gait simulations, but the practical effect depends less on the existence of a trained VAE than on how its residual is scaled inside the OCP.**

**Key findings:**
- Best result: **M3 on q_qdot_M**, Joint Score **3.88°** — a **72% improvement** over no-VAE baseline (13.74°) and better than Falisse2019 (10.42°)
- **All top-10 results contain q̇** — joint velocities are essential for phase discrimination
- **Aggregation is the primary design choice** — not VAE architecture or input space alone
- M5 NLL strategy gives best GRF on force configs but is unreliable overall

[TODO: convert `latex/Bilder/results/strategy_comparison_bars.pdf` → PNG for summary bar chart]

<!--
To conclude: learned biomechanical priors work, but their success depends critically on how the reconstruction residual is aggregated. The group inverse-RMS strategy with q-anchor calibration achieves a 72% reduction in joint angle error and outperforms the published Falisse2019 reference simulation. The central design insight is that three properties must coexist: model-awareness, numerical stability, and gradient calibration. Any strategy missing one of these fails either in accuracy or reliability.
~75 seconds
-->

---

## Future Work

**Immediate improvements:**
- **Post-hoc calibration of M5** (temperature scaling, β-NLL) — give learned variance a probabilistic interpretation
- **Detach-only variant of M5** — retain NLL precision weighting without variance-exploiting gradients
- **Config-specific w_VAE sweep** — recover the calibration benefit of abandoned c_ref subtraction

**Extensions:**
- **Sequence-level prior:** temporal context window at each collocation node — addresses GRF discontinuity
- **Hybrid M3+M5:** M3 inverse-RMS for kinematic groups, M5 precision for GRF group
- **Broader generalisation:** other musculoskeletal models, pathological gait, variable speeds

<!--
Three near-term improvements stand out. First, calibrate M5's variance properly using temperature scaling — this would give the precision weighting a genuine probabilistic interpretation. Second, test a detach-only variant of M5 that keeps the learned precision but removes gradient exploitation. Third, sweep w_VAE and q-star per configuration to see if the ranking changes. Longer term, a sequence-level prior would directly address the GRF discontinuity problem, and a hybrid M3+M5 scheme could combine the kinematic strength of M3 with the force-awareness of M5.
~75 seconds
-->

---

<!-- _class: title -->

# Thank You

**Questions welcome**

---

Xiang Wang · FAU Erlangen-Nuremberg · 2026

Supervisor: M.Sc. Markus Gambietz
Co-Supervisor: M.Sc. Theodoros Balougias
Examiner: Prof. Dr. Anne Koelewijn

*Key result: M3 on q\_qdot\_M · Joint Score 3.88° · 72% improvement over no-VAE baseline*

---

<!-- BACKUP SLIDES -->

## Backup: Per-Joint Running MAE — M3 vs. Baselines (Table 3.3)

| Joint | M3 q_qdot_M | no-VAE | Falisse2019 |
|-------|-------------|--------|-------------|
| Hip flexion | 3.13° | — | — |
| Knee angle | 2.90° | — | — |
| Ankle angle | 6.03° | — | — |
| **Overall** | **4.02°** | **13.74°** | **10.42°** |

![height:260px](latex/Bilder/results/per_joint_running_bar.pdf)

<!--
Backup slide for per-joint breakdown. The ankle consistently shows the highest error across all strategies and input configurations. This is expected — ankle push-off kinematics are highly sensitive to foot-ground contact model parameters, which are not tuned in this study.
-->

---

## Backup: q-Anchor Sensitivity (Section 3.7)

- q* = 2 chosen empirically from tested OCP runs
- Sensitivity: changing q* shifts the absolute gradient magnitude but preserves relative group ratios
- A full sweep over q* values was not performed — acknowledged as a limitation
- Direction: q* acts as a global scaling knob; config-specific q* could improve rankings

<!--
The q-anchor value of 2 was chosen empirically. It controls the absolute gradient magnitude introduced by the VAE prior but not the relative weights between feature groups. A full sensitivity analysis was not performed within this thesis, and this is acknowledged as a limitation in Section 4.7.
-->

---

## Backup: NLL Clamp Decomposition (Table 3.8)

- Per-clamp decomposition on F-configuration (1550 feature × sample evaluations)
- Mean precision-weighted squared residual R̄, mean (clamped) log-variance Ḡ
- λ_i = 1/σ²_i = exp(−s_i), s_i = log σ²_i (clamped)
- Substantial fraction of features hit the clamp boundaries → variance is not freely learned

<!--
Table 3.8 shows the per-clamp decomposition of the M5 NLL cost. A substantial fraction of features saturate at the clamp boundaries, confirming that the decoder variance is not freely learned over the full dynamic range. This is evidence that the NLL model should not be treated as a calibrated probabilistic model.
-->

---

## Backup: FFT Phase Alignment

- Simulation produces a gait cycle that may be phase-shifted relative to reference
- Align by maximising FFT cross-correlation with hip flexion reference signal
- Joint-level shift propagated to all joints (single shift per simulation)
- IMPORTANT: Pearson R computed **after** FFT alignment — upward-biased vs. heel-strike alignment

![height:260px](latex/Bilder/fft_alignment.png)

<!--
The FFT phase alignment is applied before computing MAE and Pearson R. We find the circular shift that maximises the cross-correlation between the simulated hip flexion and the reference hip flexion, then apply the same shift to all joints. This is fair because a correct gait cycle that is merely phase-shifted should not be penalised. However, Pearson R computed after alignment is upward-biased compared to studies using heel-strike event alignment.
-->

---

## Backup: TODO List for Slide Figures

The following figures must be **converted from PDF to PNG** before rendering in Marp:

```
latex/Bilder/results/joint_score_heatmap.pdf
latex/Bilder/results/strategy_comparison_bars.pdf
latex/Bilder/results/per_joint_running_bar.pdf
latex/Bilder/results/grf_mae_comparison.pdf
latex/Bilder/results/stick_compare_walk.pdf
latex/Bilder/results/stick_compare_run.pdf
latex/Bilder/results/stick_compare_M3good_vs_M5bad_walk.pdf
latex/Bilder/results/stick_M5_q_qdot_F_walk.pdf
```

**Conversion command (requires poppler-utils):**
```bash
for f in latex/Bilder/results/*.pdf; do
  pdftoppm -r 200 -png "$f" "${f%.pdf}"
  mv "${f%.pdf}-1.png" "${f%.pdf}.png"
done
```

Also needed: a **method pipeline figure** (method_workflow.png was removed from the thesis as unused — redraw for the presentation).
