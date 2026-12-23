# Methodologies for Ranking 4-Player Commander (cEDH) Cards — v2

Ranking cards in tournament 4-player Commander (cEDH) from TopDeck.gg decklists and match outcomes is an inference problem governed by **two asymmetric data regimes**:

1. **Match Outcomes (Low SNR, Direct Causal Target):** Because a non-tutorable 1-of is seen in roughly 15–20% of games in a 4–6 turn format, even an elite card that adds **+5 percentage points** to win rate when drawn only produces an Intent-to-Treat (ITT) deck-level lift of **+0.75% to +1.0%** ($\Delta\eta \approx 0.04\text{--}0.05$). At $p = 0.25$, the binomial standard error over $N = 2{,}000$ games is $\approx 0.97\%$—meaning a huge card is barely a $1\sigma$ outcome signal before accounting for collinearity, seat order, and repeated-deck clustering.

2. **Deckbuilding Choices (High SNR, Revealed Preference Target):** Thousands of competitive pilots actively optimize 99-card constraints every weekend. Observing *which cards skilled pilots include or cut* inside the same commander shell carries orders of magnitude more statistical precision per event than win/loss outcomes—and directly resolves ubiquitous staples (*Sol Ring*, *Rhystic Study*) whose outcome Fisher information collapses because nearly every seat runs them.

This v2 specification replaces the flawed draw parameterization, unconstrained high-rank interaction tensors, and compositional DML leaks from v1 with a **dual-signal, variance-disciplined architecture** built for multi-year TopDeck.gg data.

## Master Ranking of Methodologies (By Likelihood of Success & Suitability)

Methodologies are ranked from **highest likelihood of out-of-sample success** (must-build production backbone) to **lowest** (deferred research track).

| Rank | Methodology | Likelihood of Success | Suitability for TopDeck.gg | Primary Role | Key Risk & Required Guardrail | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **1** | **Nested Dynamic Win+Draw Pod Plackett-Luce Model** (with Package Indicators & Ban-Shock Priors) | **Very High** | **Essential** | Core outcome engine: estimates Value Over Replacement Card (VORC) & draw propensity | *Sol Ring* Fisher-info collapse & repeated-list SE understatement $\rightarrow$ fuse with Rank 2 prior & cluster SEs by tournament entry | 
| **2** | **Skill-Weighted Revealed-Preference Deck-Choice Model** (IRT / Conditional Logit) | **Very High** | **Essential** | High-SNR staple baseline ($\mu_{k,t}$) & "Sharp-Pilot Lift" ($\phi_k$) for early tech vs. traps | Groupthink / slow meta adoption $\rightarrow$ use as Empirical Bayes prior, never as sole truth; contrast against Rank 1 outcomes | 
| **3** | **Self-Supervised Masked Card Modeling (MCM) / Regularized PMI-SVD + Scryfall Features** | **High** | **Essential (Support Layer)** | Card embeddings, functional substitute sets, structured prior smoothing, & frozen 10–15D archetype axes | Over-engineering $\rightarrow$ benchmark PMI-SVD + Scryfall tags first before training a neural Set-Transformer MCM | 
| **4** | **Frozen-Axis Cross-Pod Archetype Interaction Model** ($\mathbf{z}_i^\top \mathbf{M} \mathbf{z}_{-i}$) | **Moderate–High** | **High** | Meta-counter & stax valuation as a function of opposing pod archetypes | Parameter explosion if $\mathbf{U}$ is learned from outcomes $\rightarrow$ freeze 10–15D axes from Rank 3 so $\mathbf{M}$ has $\le 225$ params | 
| **5** | **Normalized, Pod-Clustered Double Machine Learning (DML) & A-vs-B Substitute Contrasts** | **High (Scoped)** / **Low (Global)** | **High for Flex Slots Only** | Causal confidence intervals on 200–500 disputed flex slots ($e_k \in [0.15, 0.85]$) & direct card swaps | Exact $99$-card compositional positivity leak $\rightarrow$ normalize $\mathbf{x}_{i,-k}$ & restrict strictly to high-overlap flex slots | 
| **6** | **Constrained `Commander x Card` Residual Factorization** (Rank-$r$ Bilinear) | **Moderate** | **Conditional** | Captures commander-specific breakout synergy missed by explicit combo packages | Overfitting sparse commanders $\rightarrow$ drop dense all-pairs card sum; add only if Stage 0/1 residuals justify it | 
| **7** | **Dense All-Pairs Factorization Machine & Card-Level Cross-Pod Tensor** (v1 Models 2–3) | **Low** | **Poor** | Pairwise card synergy & card-level predator-prey interactions | $\binom{99}{2} = 4{,}851$ noisy pairs & $V \times r$ outcome overfitting $\rightarrow$ replaced by Rank 1 packages + Rank 4 frozen axes | 
| **8** | **End-to-End Set-Transformer + Monte Carlo Shapley** (v1 Model 5) | **Very Low** | **Poor (Research Only)** | Higher-order non-additive deck coalitions (curves, tutor chains) | Severe overfitting on outcome sample sizes; Shapley faithfully explains model noise $\rightarrow$ do not build as primary ranker | 

## Stage 0: Data Hygiene & The 2-Model Litmus Test

Before estimating any card coefficients, enforce six TopDeck.gg domain adjustments and run a simple chronological litmus test to verify how much per-card outcome signal exists above the shell and pilot.

### Mandatory TopDeck.gg Structural Adjustments

1. **Intentional Draw (ID) Filtering & Round-Type Separation:** Flag and exclude probable final-round Swiss IDs (e.g., last Swiss round where all seats sit above the top-cut point lock and draw). Separate timed Swiss rounds (typically 5/1/0 points) from untimed/extended Top Cut pods where draw probability is structurally zero.

2. **Variable Pod Sizes & Seat** $\times$ **Archetype / Card Interactions:** Dynamically sum over pod size $K_m \in \{3, 4\}$ (dropping byes/walkovers) with pod-size-specific seat offsets $\gamma_{K_m, \text{seat}(i)}$. Include a `Seat 1 x Archetype` term plus sparse `Seat 1 x Card` parameters for explicitly turn-order-asymmetric cards (e.g., *Gemstone Caverns*).

3. **Strictly Out-of-Time Pilot Rating (**$s_{p, t^-}$**):** Top grinders adopt broken new printings first. Fitting a static in-sample pilot random effect $u_p$ creates a direct tug-of-war between pilot skill and new-card strength. Instead, pre-compute a rolling **pod-level Plackett-Luce Glicko/Elo rating** updated strictly from tournaments *prior* to event $t$.

4. **Repeated-List / Tournament-Entry Clustering:** A single pilot plays the exact same 99-card list across 5–7 rounds in one tournament and often repeats lists across weeks. Treat pods within a tournament entry as correlated via a tournament-entry random effect $v_{\text{entry}(m,i)}$ and compute final confidence intervals via **event-level cluster bootstrap** (or sandwich variance estimators).

5. **Color-Identity Structural Zeros & Cross-Color Anchoring:** Non-inclusion of card $k$ in a deck whose color identity forbids $k$ is a structural zero, not a choice. Moreover, because commander intercepts $\alpha_{C_i}$ absorb shell strength, raw $\beta_k$ measures **Value Over Replacement Card (VORC)** inside $k$'s legal shells—inflating playables in shallow mono-color pools relative to deep 4–5 color pools. Decompose shell strength into `Color-Identity Baseline + Commander Residual` and anchor cross-color comparisons using colorless staples present across all identities.

6. **Ban-Date Discontinuities:** Never rely solely on smooth exponential time decay across major bans (e.g., September 2024 *Dockside Extortionist* / *Mana Crypt* / *Jeweled Lotus* / *Nadu* bans). Inject regime-jump variance at ban dates so affected cards reset immediately while stable staples retain multi-year power.

### The 2-Model Out-of-Time Litmus Test

Train on all historical tournaments prior to a chronological cutoff (e.g., holding out the most recent 3–6 months of events) and compare **out-of-time pod log-loss** between two models:

1. **Model 1 (Controls Baseline):** `Seat x PodSize` + `RoundType` (IDs filtered) + `Out-of-Time Pilot Elo` + `Commander / Partner Pair`.

2. **Model 2 (Controls + Cards):** Model 1 + regularized individual card effects ($\boldsymbol{\beta}_{t}^{\text{win}}, \boldsymbol{\beta}_{t}^{\text{draw}}$).

> **Decision Rule:** Evaluate $\Delta \mathcal{L}(\text{Model 2} - \text{Model 1})$ via a paired bootstrap over held-out tournaments.
>
> * If **Model 2 meaningfully beats Model 1**, outcome data has enough per-card SNR to justify testing one additional step (**Model 3:** `+ Explicit Packages & Frozen-Axis Meta`).
>
> * If **Model 2 ties or barely beats Model 1**, do not add complex outcome interactions—lean on strong ridge shrinkage, Rank 2 Revealed-Preference fusion, and targeted Rank 5 flex-slot DML.

* **Single-Fit Alternative (Group-Wise Penalty Tuning):** If you prefer not to maintain separate baseline pipelines, fit a single full model with separate $L_2$ penalties per feature block ($\lambda_{\text{shell}}, \lambda_{\text{cards}}, \lambda_{\text{meta}}$) and tune them on the chronological validation split; noisy blocks automatically shrink toward zero ($\lambda \to \infty$).

* **Two Non-Negotiable Guardrails:** Always include **Commander + Pilot Elo** in the baseline (otherwise cards act as a noisy proxy for *Tymna/Kraum* and top grinders), and always split **strictly by tournament date** (never randomly by pod, which leaks repeated 99-card lists across train and validation).

## Detailed Methodology Specifications (Ordered by Priority)

### Rank 1: Nested Dynamic Win+Draw Pod Plackett-Luce Model (Core Outcome Engine)

#### Fixing the v1 Draw Bug

Defining $\tau_m = \theta \sum_j e^{\eta_{m,j}}$ forces a constant draw probability $\frac{\theta}{1+\theta}$ regardless of deck composition. Conversely, putting draws inside an uncentered 5-class softmax causes $\beta_k^{\text{win}}$ to leak into draw probabilities whenever all four seats run card $k$.

**Solution — Shift-Invariant Nested Hurdle Likelihood:** Separate whether pod $m$ ends in a draw ($Y_m = 0$) from which seat wins given a decisive game ($Y_m \in \{1, \dots, K_m\}$):

$$
P(Y_m = 0) = p_{\text{draw}, m}, \qquad P(Y_m = i) = (1 - p_{\text{draw}, m}) \cdot \frac{\exp(\eta_{m,i})}{\sum_{j=1}^{K_m} \exp(\eta_{m,j})}
$$

For untimed Top Cut pods, clamp $p_{\text{draw}, m} \equiv 0$. For timed Swiss pods:

$$
\text{logit}(p_{\text{draw}, m}) = \delta_0 + \delta_{\text{round}(m)} + \frac{1}{K_m}\sum_{j=1}^{K_m} \left(\alpha_{C_j}^{\text{draw}} + \mathbf{x}_j^\top \boldsymbol{\beta}_{t(m)}^{\text{draw}} + \mathbf{z}_j^\top \boldsymbol{\omega}^{\text{draw}}\right) - \psi \cdot \text{Var}(\eta_{m,1}, \dots, \eta_{m,K_m})
$$

And for each seat $i \in \{1, \dots, K_m\}$, define the latent win strength:

$$
\eta_{m,i} = \gamma_{K_m, \text{seat}(i)} + \rho \cdot s_{p_i, t(m)^-} + \alpha_{\text{CI}(C_i)} + \alpha_{C_i, t(m)} + \mathbf{x}_i^\top \boldsymbol{\beta}_{t(m)}^{\text{win}} + \mathbf{q}_i^\top \boldsymbol{\kappa}_{t(m)} + \mathbb{I}(\text{seat}=1)\,\mathbf{z}_i^\top \boldsymbol{\xi} + \mathbf{z}_i^\top \mathbf{M} \mathbf{z}_{-i} + v_{\text{entry}(m,i)}
$$

* **Exact Shift Invariance:** Adding any constant $c$ to all $\eta_{m,j}$ leaves both the conditional win softmax and $\text{Var}(\boldsymbol{\eta}_m)$ unchanged. Thus $\beta_k^{\text{win}}$ is identified *strictly* from decisive pods with asymmetric inclusion, while $\beta_k^{\text{draw}}$ cleanly captures draw propensity across *all* timed pods (including $4\times$ *Rhystic Study* tables).

* **Explicit Package Indicators (**$\mathbf{q}_i \in \{0,1\}^P$**):** Curate canonical win-con and engine packages from Commander Spellbook + high-PMI card cliques (e.g., *Thassa's Oracle* + *Demonic Consultation*, *Underworld Breach* + *LED* + *Brain Freeze*). Set $q_{i,p} = 1$ only when all pieces of package $p$ are present. This captures non-additive combo spikes cleanly without summing 4,851 noisy card pairs.

* **Ban-Shock State-Space Prior:** Partition time into monthly or set-release bins $t = 1, \dots, T$ and place a Gaussian random walk prior with discontinuity jumps on card and commander parameters:

$$
\beta_{k,t} \sim \mathcal{N}\!\left(\beta_{k, t-1}, \; \sigma_{\text{drift}}^2 \Delta t + \sigma_{\text{shock}, k}^2 \mathbb{I}(\text{ban in } (t-1, t])\right)
$$

where $\sigma_{\text{shock}, k}^2$ scales with card $k$'s pre-ban co-occurrence or functional similarity to the banned cards.

* **Structured Regularization & Uncertainty:** Shrink $\boldsymbol{\beta}_{t}^{\text{win}}$ toward an Empirical Bayes prior centered on Rank 2 consensus utility (for staples) plus a graph-Laplacian smoothness penalty $\lambda_{\text{lap}} \boldsymbol{\beta}^\top \mathbf{L}_{\text{MCM}} \boldsymbol{\beta}$ built from Rank 3 card embeddings so low-sample cards borrow strength from functional peers. Fit via L-BFGS in JAX/PyTorch and extract posterior variance from the Laplace Hessian inverse cross-checked against event-clustered bootstrap replicates.

### Rank 2: Skill-Weighted Revealed-Preference Deck-Choice Model (High-SNR Staple & Sharp-Pilot Engine)

To solve the *Sol Ring* precision collapse and tap the highest-SNR data in TopDeck.gg, model the probability that pilot $p$ includes card $k$ inside legal commander $C$ at time $t$ as a **Skill-Weighted Conditional Logit / Item Response Theory (IRT)** model over decks where $k$ is color-legal:

$$
\text{logit}\, P(X_{i,k} = 1 \mid C_i, s_{p_i, t^-}, t) = \mu_{k,t} + \psi_{C_i, k, t} + \phi_{k,t} \cdot \tilde{s}_{p_i, t^-}
$$

where $\tilde{s}_{p_i, t^-}$ is standardized out-of-time pilot Elo (mean $0$, SD $1$) and $\psi_{C, k, t} \sim \mathcal{N}(0, \sigma_{\psi}^2)$ is a hierarchically shrunk commander-specific deviation.

**What this produces immediately:**

1. **Consensus Staple Utility (**$\mu_{k,t}$**):** The average log-odds of inclusion across all color-legal shells. Ubiquitous format pillars (*Sol Ring*, *Rhystic Study*, *Demonic Tutor*, *Chrome Mox*) rank cleanly at the top without suffering outcome cancellation.

2. **Commander Specificity (**$\psi_{C, k, t}$**):** Distinguishes format-wide staples (high $\mu_k$, low $\text{Var}_C(\psi_{C,k})$) from archetype specialists (low $\mu_k$, huge $\psi_{C,k}$ in 1–2 commanders, e.g., *Clock of Omens* in *Magda*).

3. **Sharp-Pilot Lift (**$\phi_{k,t}$**):** Within the *exact same commander*, do top-decile Elo pilots play card $k$ significantly more often than the field? Positive $\phi_{k,t}$ flags emerging tech and undervalued edges; strongly negative $\phi_{k,t}$ flags overplayed casual holdovers and traps.

4. **Empirical Bayes Prior for Rank 1:** Regressing preliminary outcome $\hat{\beta}_k^{\text{win}}$ on $(\mu_{k,t}, \phi_{k,t})$ across well-identified flex cards calibrates a prior mean $\beta_{k,0}^{\text{prior}} = f(\mu_{k,t}, \phi_{k,t})$. In the joint posterior, high-information flex slots are governed by actual match outcomes, while near-100% staples gracefully inherit calibrated consensus strength instead of collapsing under LCB.

### Rank 3: Self-Supervised Masked Card Modeling (MCM) & Deck Representation Layer

Deep representations fail when trained from scratch on sparse match outcomes, but succeed easily when trained **unsupervised on every registered TopDeck.gg decklist** (including tournaments lacking seat order or complete round logs).

* **Baseline Implementation (Start Here):** Build a deck-by-card Positive Pointwise Mutual Information (PPMI) matrix restricted to legal color-identity co-occurrences, concatenate Scryfall structured features (mana value, color pips, card types, fast-mana/tutor/counterspell/stax/draw-engine functional tags, and Oracle text embeddings), and extract a regularized low-rank SVD ($\mathbf{e}_k \in \mathbb{R}^{32}$).

* **Upgraded Implementation (Masked Card Modeling):** Train a lightweight permutation-invariant Set-Transformer (2–3 attention blocks, no outcome loss) to predict 10% randomly masked cards given the remaining 89 cards and commander $C$, enforcing color-identity masking on the output softmax.

* **Three Concrete Downstream Uses:**

  1. **Frozen Archetype Axes (**$\mathbf{z}_i \in \mathbb{R}^d$**,** $d \approx 10\text{--}15$**):** Project every deck onto interpretable macro-axes (e.g., Turbo Speed, Stax Density, Midrange Value Engine, Graveyard Reliance, Artifact Density, Creature/Pod Reliance, Stack Interaction) via semi-supervised NMF/PCA on MCM deck embeddings + Scryfall tags. Freeze $\mathbf{z}_i$ before fitting outcomes.

  2. **Graph-Laplacian Prior (**$\mathbf{L}_{\text{MCM}}$**):** Connect each card to its top-$K$ cosine neighbors in MCM space to stabilize outcome estimates for newly printed or sparse cards.

  3. **Automated Functional Substitute Sets:** Nearest neighbors within the same mana-value / functional tag class (e.g., *Swan Song* vs. *An Offer You Can't Refuse* vs. *Flusterstorm*) feed directly into Rank 5 A-vs-B causal swap tests.

### Rank 4: Frozen-Axis Cross-Pod Archetype Interaction Model (Meta-Counter Layer)

Commander is strongly non-transitive: *Cursed Totem*, *Grafdigger's Cage*, and *Rule of Law* gain massive equity against specific pods and bleed equity against others. Rather than learning a high-dimensional card projection $\mathbf{U} \in \mathbb{R}^{V \times r}$ from match outcomes, plug the **frozen 10–15D deck vectors** $\mathbf{z}_i$ **from Rank 3** into the Rank 1 win logit:

$$
\eta_{m,i}^{\text{meta}} = \mathbf{z}_i^\top \mathbf{M} \mathbf{z}_{-i}, \qquad \mathbf{z}_{-i} = \frac{1}{K_m - 1} \sum_{j \neq i} \mathbf{z}_j
$$

Using the **mean** opposing archetype vector $\mathbf{z}_{-i}$ keeps 3-player and 4-player pods on an identical scale, and $\mathbf{M} \in \mathbb{R}^{d \times d}$ has only $100\text{--}225$ strongly ridge-regularized parameters.

For any target metagame distribution $\mathcal{P}$ with expected opposing profile $\bar{\mathbf{z}}_{\mathcal{P}} = \mathbb{E}_{d \sim \mathcal{P}}[\mathbf{z}_d]$, a card $k$'s **Meta-Adjusted Marginal Value** is computed via the deck-vector perturbation $\Delta \mathbf{z}_k$ (adding card $k$ relative to an archetype replacement):

$$
\text{Value}(k \mid \mathcal{P}) = \beta_{k,t}^{\text{win}} + (\Delta \mathbf{z}_k)^\top \mathbf{M} \, \bar{\mathbf{z}}_{\mathcal{P}}
$$

This cleanly ranks hatebears, stax pieces, and narrow stack interaction dynamically against any expected tournament field without overfitting individual card pairs.

### Rank 5: Normalized, Pod-Clustered Double Machine Learning (DML) & A-vs-B Substitute Contrasts

Use DML **not** as a global ranker across all 5,000+ cards, but as a **causal verification lens** on the \~200–500 high-variance flex slots where skilled pilots actively disagree ($e_k \in [0.15, 0.85]$ and $\ge 300$ asymmetric pods).

#### Fixing the v1 Compositional Positivity Leak

Because $\sum_{j=1}^V x_{i,j} = N_i$ ($99$ or $98$), raw features of $\mathbf{x}_{i,-k}$ (including its PCA norm) deterministically reveal $X_{i,k} = N_i - \sum_{j \neq k} x_{i,j}$, causing tree propensity models to collapse $\hat{e}_k \to \{0,1\}$.

**Compositional-Safe DML Procedure:**

1. **Normalize** $\mathbf{x}_{i,-k}$**:** Represent the remaining deck strictly via unit-normalized archetype coordinates $\tilde{\mathbf{z}}_{i,-k} = \mathbf{z}(\mathbf{x}_{i,-k}) / \Vert{}\mathbf{z}(\mathbf{x}_{i,-k})\Vert{}_2$, commander $C_i$, out-of-time pilot Elo $s_{p_i, t^-}$, and date $t$—ensuring zero leakage of deck cardinality. Restrict strictly to color-legal decks.

2. **Tournament-Grouped Cross-Fitting:** Split folds **by tournament event** (never randomly by pod) so repeated decklists never leak across train/validation folds.

3. **Nuisance Models:**

   * Propensity: $\hat{e}_k(\mathbf{w}_i) = \hat{P}(X_{i,k} = 1 \mid C_i, s_{p_i, t^-}, \tilde{\mathbf{z}}_{i,-k}, t)$ (clipped to $[0.05, 0.95]$).

   * Outcome: $\hat{g}_k(\mathbf{w}_i, \mathbf{w}_{-i}) = \hat{\mathbb{E}}[Y_{m,i} \mid \text{pod context excluding } X_{i,k}]$ (evaluated on both binary Win and Swiss Expected Points $5 \cdot \mathbb{I}(\text{Win}) + 1 \cdot \mathbb{I}(\text{Draw})$).

4. **Orthogonalized Estimator with Cluster-Robust SEs:**

$$
\hat{\theta}_k = \frac{\sum_{m,i} \tilde{X}_{i,k} \tilde{Y}_{m,i}}{\sum_{m,i} \tilde{X}_{i,k}^2}, \qquad \tilde{X}_{i,k} = X_{i,k} - \hat{e}_k, \quad \tilde{Y}_{m,i} = Y_{m,i} - \hat{g}_k
$$

Compute two-way cluster-robust standard errors clustered by **pod** and **tournament entry**.

#### Direct A-vs-B Functional Substitute Contrasts (Highest Causal Clarity)

Using functional peer pairs $(A, B)$ from Rank 3 (e.g., *Mental Misstep* vs. *Miscast*, or *Dauthi Voidwalker* vs. *Opposition Agent*), restrict the sample to decks running **exclusively A or exclusively B** ($X_{i,A} + X_{i,B} = 1$) inside the same commander shells. Running DML on the binary indicator $D_i = \mathbb{I}(X_{i,A}=1, X_{i,B}=0)$ answers the exact deckbuilding question pilots actually face—eliminating ambiguity over *what card was cut*.

### Rank 6: Constrained `Commander x Card` Residual Factorization (Conditional Extension)

Only pursue this **after** Ranks 1–4 are validated and **only if** out-of-time residual analysis shows systematic card-performance variance across commanders not captured by explicit packages $\mathbf{q}_i$.

* **Drop the dense all-pairs card sum** $\sum_{k \neq l} \langle \mathbf{w}_k, \mathbf{w}_l \rangle$ from v1.

* Add strictly a heavily regularized low-rank **Commander-by-Card residual** ($r \in [4, 8]$):

$$
\Delta \eta_{m,i}^{\text{synergy}} = \frac{1}{\sqrt{\vert{}d_i\vert{}}} \sum_{k \in d_i} \langle \mathbf{v}_{C_i}, \mathbf{w}_k \rangle
$$

warm-started from frozen Rank 1 parameters and selected strictly by out-of-time pod log-loss improvement.

### Rank 7: End-to-End Set-Transformer + Monte Carlo Shapley (Demoted / Research Track Only)

Do **not** implement v1 Model 5 as a primary ranking system. With $V > 5{,}000$ cards and ITT effect sizes under $1\%$, end-to-end neural attention over 100-card sets trained on match outcomes will memorize pilot/event artifacts and lose to Rank 1 on out-of-time log-loss; running Monte Carlo Shapley on an overfit network simply produces precise explanations of noise.

* **Only Viable Future Variant:** Freeze the pretrained **Rank 3 MCM Set-Transformer encoder**, train a heavily regularized shallow cross-pod MLP head on top of its deck embeddings, and validate strictly against the Stage 0 litmus test before ever computing counterfactual Shapley attributions.

## Production Output: The 4-Axis Card Scorecard

Sorting a single global leaderboard by outcome Lower Confidence Bound ($\mu_{\text{post}} - 1.645\sigma_{\text{post}}$) fails in cEDH because ubiquitous staples (*Sol Ring*, *Rhystic Study*) have tiny asymmetric pod counts, inflating $\sigma_{\text{post}}$ and burying them beneath 50%-playrate flex cards.

Instead, export a **4-axis scorecard** per card (plus commander-specific views), with an optional composite tier computed from the Empirical Bayes fused posterior:

| Scorecard Axis | Mathematical Source | What It Answers | 
| ----- | ----- | ----- | 
| **1. Consensus Staple Tier** | Rank 2 Deck-Choice ($\mu_{k,t}$) & Commander Specificity ($\psi_{C,k,t}$) | What are the undeniable format pillars vs. commander-locked specialists? | 
| **2. Outcome Alpha (VORC + CI)** | Rank 1 Dynamic Pod Logit ($\beta_{k,t}^{\text{win}}$) & Rank 5 Flex DML ($\hat{\theta}_k$) | Which cards demonstrably win more games than their replacement, with event-clustered uncertainty? | 
| **3. Sharp-Pilot & Sleeper Gap** | Rank 2 $\phi_{k,t}$ and Posterior Residual $(\beta_{k,t}^{\text{win}} - \beta_{k,0}^{\text{prior}})$ | What emerging tech are top-Elo pilots adopting early, and which popular staples are underperforming traps? | 
| **4. Draw & Meta-Counter Profile** | Rank 1 $\beta_{k,t}^{\text{draw}}$ and Rank 4 $(\Delta \mathbf{z}_k)^\top \mathbf{M} \bar{\mathbf{z}}_{\mathcal{P}}$ | Does this card close games or stall Swiss pods to time, and which opposing archetypes does it punish? | 

## Visualizing the Outcomes (Methodology-Specific Views)

Because each methodology isolates a different statistical property, the cleanest way to communicate results is through **six purpose-built, methodology-matched visuals** rather than a single raw bar chart.

| Visual | Methodology Source | Axes & Encoding | Decision It Unlocks |
| :--- | :--- | :--- | :--- |
| **1. Staples vs. Sleepers Quadrant** | Rank 1 + Rank 2 | **X:** Consensus Utility ($\mu_{k,t}$) or legal playrate <br> **Y:** Outcome VORC ($\beta_{k,t}^{\text{win}}$) or Sharp-Pilot Lift ($\phi_{k,t}$) <br> **Opacity / Size:** Precision ($1/\sigma_{\text{post}}$) | Separates **Format Pillars** (top-right), **Underplayed Sleepers** (top-left), and **Overplayed Traps** (bottom-right) while visually fading noisy low-sample cards. |
| **2. Win-Closing vs. Time-Stalling Map** | Rank 1 (Nested Win+Draw) | **X:** Draw Propensity ($\beta_{k,t}^{\text{draw}}$) <br> **Y:** Decisive Win Lift ($\beta_{k,t}^{\text{win}}$) <br> **Overlay:** Iso-point contours for 5/1/0 Swiss scoring | Distinguishes cards that *close games cleanly* from cards that *push pods to time*—highlighting cards that perform differently in timed Swiss vs. untimed Top Cut. |
| **3. Flex-Slot & A-vs-B Forest Plots** | Rank 1 & Rank 5 (DML) | **Horizontal:** Point estimate + 90% & 95% event-clustered CIs <br> **Vertical:** Ranked flex cards or head-to-head swap pairs (e.g., *Mental Misstep* vs. *Miscast*) | Makes statistical uncertainty impossible to ignore; shows which disputed flex slots have real separation from zero vs. pure noise. |
| **4. Ban-Shock Time-Series Fan Charts** | Rank 1 (State-Space) & Rank 2 | **X:** Monthly / set-release timeline with vertical dashed lines at ban dates <br> **Y:** $\beta_{k,t}^{\text{win}}$ or $\mu_{k,t}$ with shaded credible bands | Tracks rising tech, metagame adaptation, and instant post-ban winners/losers (e.g., *Phantasmal Image* before vs. after the *Dockside* ban). |
| **5. Meta-Counter Heatmap & Field Slider** | Rank 4 (Frozen-Axis $\mathbf{M}$) | **Rows:** Hatebears, stax, & narrow interaction <br> **Cols:** Opposing archetype axes (Turbo, Graveyard, Artifact, Midrange) <br> **Color:** Diverging win-equity delta | Shows exactly *which* pods a silver bullet punishes; paired with an interactive "Expected Field Mix" slider to dynamically re-rank meta calls for a specific tournament. |
| **6. Commander Flex-Slot Diverging Strip** | Rank 2 ($\phi_k$) + Rank 1 | **Left/Right Bars:** Sharp-Pilot Adoption Gap ($\phi_{k,t}$) inside a chosen commander (e.g., *Tymna/Kraum*) <br> **Color:** Outcome VORC ($\beta_{k,t}^{\text{win}}$) | Gives pilots an instant deck-tuning view: cards top-Elo grinders are adding vs. cutting, color-coded by whether match outcomes confirm the edge. |

### Three Visual Design Guardrails for cEDH Data

1. **Always encode uncertainty visually:** Never plot naked point estimates for match outcomes. Use error bars (forest plots), shaded credible bands (time series), or opacity/size scaling by Fisher information (scatter plots) so 15-game heaters never visually overpower 2,000-game signals.
2. **Keep color-identity filtering front and center:** Default global charts to color-identity filter pills (or color-coded markers) so users never misread a shallow mono-color VORC spike as strictly stronger than a 4-color staple without seeing its legal shell baseline.
3. **Anchor effect sizes in human units:** Convert raw log-odds ($\beta_k^{\text{win}}$) into **Expected Win-Rate Delta ($\Delta \text{WR}\%$ at a $25\%$ baseline)** or **Expected Swiss Points per Round** on axes and tooltips so players can immediately feel the magnitude of a $+0.6\%$ ITT lift.

## Recommended Phased Implementation Roadmap

1. **Phase 1 — Ingestion, Hygiene & 2-Model Litmus Test (Weeks 1–2):** Build clean Parquet tables from TopDeck.gg + Scryfall + Commander Spellbook; implement ID filtering, out-of-time pod Glicko/Elo, and the **2-Model Litmus Test** on a chronological holdout.

2. **Phase 2 — Representation & Revealed-Preference Layer (Weeks 3–4):** Build **Rank 3** (PPMI-SVD + Scryfall tags $\rightarrow$ frozen 10–15D archetype axes, substitute sets, Laplacian graph) and **Rank 2** (Skill-Weighted Deck-Choice IRT) to immediately ship Consensus Staple Tiers, Sharp-Pilot Lift leaderboards, and the first Quadrant/Diverging Strip visuals.

3. **Phase 3 — Core Outcome & Meta Engine (Weeks 5–7):** Implement **Rank 1** (Nested Dynamic Win+Draw Pod Logit with ban-shock priors, explicit packages, and Empirical Bayes fusion) and **Rank 4** (Frozen-Axis Cross-Pod $\mathbf{M}$). Verify strict out-of-time log-loss gains over the Controls Baseline, calibrate event-clustered CIs, and wire up the Win-vs-Draw Map, Ban-Shock Fan Charts, and Meta-Counter Heatmap.

4. **Phase 4 — Targeted Causal Diagnostics (Week 8+):** Run **Rank 5** (compositional-safe DML + A-vs-B substitute contrasts) on the top 200–500 disputed flex slots and publish the full **4-Axis Card Scorecard** with interactive Forest Plots. Only explore **Rank 6** if residual diagnostics confirm unmodeled commander-card variance.