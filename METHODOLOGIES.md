# Mathematically Rigorous Methodologies for Ranking 4-Player Commander Cards

Ranking cards in 4-player Commander (especially tournament cEDH) from decklists and match outcomes is a deceptively hard statistical inference problem. If you naively rank cards by the win rate of decks containing them, you mostly recover a list of niche synergy pieces played exclusively by the format's highest-win-rate commanders, while ubiquitous staples like *Sol Ring* or *Rhystic Study* converge toward the $25\%$ baseline simply because all four seats in the pod are running them.

Furthermore, we face four structural pathologies unique to tournament Commander:
1. **Unobserved draws (Intent-to-Treat):** We observe the 99-card registered list, not whether a card was drawn or cast. A single card swap shifts a deck's latent strength by a fraction of a percent.
2. **Severe collinearity & color identity:** Cards are strictly bounded by commander color identity and arrive in tight packages (*Thassa's Oracle* + *Demonic Consultation*, or *Underworld Breach* + *Lion's Eye Diamond* + *Brain Freeze*).
3. **Zero-sum pod coupling & seat bias:** Seat 1 wins at a significantly higher clip than Seat 4, and tournament rounds often end in timed draws (a 5th outcome alongside Seats 1–4 winning).
4. **Pilot confounding:** Top tournament grinders innovate with specific tech cards; naive models attribute the pilot's skill edge to their pet 99th card.

To isolate genuine card strength from commander shell, pilot skill, and pod composition, we need models that explicitly parameterize the **4-player pod competition** and handle **high-dimensional combinatorial credit assignment**. Below are five frameworks, ordered from cleanest baseline to most expressive.

---

## 1. Regularized Plackett-Luce / Rao-Kupper Pod Model (The Parametric Foundation)

In a 2-player game, you would use a Bradley-Terry model. For a 4-player pod where one player wins (or the pod draws), the natural generalization is a **Multinomial Logit / Plackett-Luce choice model** over the four seats, extended via the **Rao-Kupper** or **Davidson** formulation to explicitly model timed draws.

For match $m$ with seats $i \in \{1, 2, 3, 4\}$, let deck $d_i$ have commander $C_i$, pilot $p_i$, and 99-card binary indicator vector $\mathbf{x}_i \in \{0, 1\}^V$ (where $V$ is the card vocabulary). Define the latent log-strength $\eta_{m,i}$ of seat $i$ as:

$$\eta_{m,i} = \gamma_{\text{seat}(i)} + u_{p_i} + \alpha_{C_i} + \mathbf{x}_i^\top \boldsymbol{\beta}$$

* $\gamma_{\text{seat}(i)}$: Fixed effect for turn order ($i \in \{1,2,3,4\}$, with $\gamma_1 = 0$ for identifiability), stripping out Seat 1 advantage.
* $u_{p_i} \sim \mathcal{N}(0, \sigma_p^2)$: Random effect (or Empirical Bayes shrinkage term) for pilot skill.
* $\alpha_{C_i}$: Fixed or hierarchical effect for the Commander (or Partner pair), absorbing the baseline power of the shell.
* $\boldsymbol{\beta} \in \mathbb{R}^V$: The marginal additive log-odds contribution of each card in the 99.

The probability that seat $i$ wins match $m$ is:

$$P(\text{Win}_m = i) = \frac{\exp(\eta_{m,i})}{\tau_m + \sum_{j=1}^4 \exp(\eta_{m,j})}$$

where $\tau_m = \theta \left(\sum_{j=1}^4 \exp(\eta_{m,j})\right)$ or a symmetric geometric mean (Davidson tie parameter) governs the probability of a timed draw $P(\text{Draw}_m) = \frac{\tau_m}{\tau_m + \sum_j \exp(\eta_{m,j})}$.

### Why a pod-level denominator solves the "Sol Ring problem"
Notice that if *Sol Ring* ($k$) is present in all four decks in pod $m$ ($x_{1,k} = x_{2,k} = x_{3,k} = x_{4,k} = 1$), then $\exp(\beta_k)$ factors out of both numerator and denominator and cancels completely. Thus, $\beta_k$ is estimated *strictly from pods with asymmetric inclusion* (where 1, 2, or 3 players run the card and others do not)—which is mathematically identical to conditional logistic regression stratified by pod, completely immune to metagame saturation bias.

### Handling Collinearity (Elastic Net + Hierarchical Shrinkage)
Because $\sum_k x_{i,k} = 99$ (or $98$ with Partners), $\mathbf{x}_i^\top \mathbf{1}$ is constant, creating exact linear dependence with the commander intercept $\alpha_{C_i}$. Penalizing $\boldsymbol{\beta}$ with an **Elastic Net** penalty ($\lambda_1 \|\boldsymbol{\beta}\|_1 + \lambda_2 \|\boldsymbol{\beta}\|_2^2$) solves both rank deficiency and combo collinearity: pure $L_1$ arbitrarily assigns $100\%$ of a 2-card combo's weight to one piece and zeros the other, whereas the $L_2$ ridge component forces tightly co-occurring combo pieces to split credit evenly while shrinking noisy 3-appearance tech cards toward zero.

---

## 2. Hierarchical Factorization Machines (Capturing Synergy vs. Universal Value)

A linear $\mathbf{x}_i^\top \boldsymbol{\beta}$ assumes a card has a single context-free value. In reality, *Lion's Eye Diamond* is an S-tier engine in *RogSi* (*Rograkh* + *Silas Renn*) and near-unplayable in a midrange creature pile without *Underworld Breach*. Conversely, if you estimate a separate $\beta_{c, k}$ for every `(Commander, Card)` pair, your sample size fragments across thousands of sparse buckets.

**Low-Rank Factorization Machines (FM)** inside the Plackett-Luce pod likelihood decompose card value into **intrinsic staple power** plus **contextual synergy**:

$$\eta_{m,i} = \gamma_{\text{seat}(i)} + u_{p_i} + \alpha_{C_i} + \sum_{k \in d_i} \beta_k + \sum_{k \in d_i} \langle \mathbf{v}_{C_i}, \mathbf{w}_k \rangle + \frac{1}{2} \sum_{k \in d_i} \sum_{l \in d_i, l \neq k} \langle \mathbf{w}_k, \mathbf{w}_l \rangle$$

Here, every card $k$ and commander $C$ gets a dense $r$-dimensional latent embedding ($\mathbf{w}_k, \mathbf{v}_C \in \mathbb{R}^r$, typically $r \in [8, 32]$), computable in $\mathcal{O}(r \cdot |d_i|)$ linear time per deck using the standard FM algebraic trick.

This immediately yields **two distinct, mathematically clean rankings** for every card $k$:
1. **Universal Staple Score ($\beta_k$):** How much the card improves win equity *across all legal shells* independent of specific synergies (e.g., *Rhystic Study*, *Mystic Remora*, *Mana Vault*).
2. **Peak / Archetype-Conditional Value ($\beta_k + \langle \mathbf{v}_C, \mathbf{w}_k \rangle + \sum_{l \in d} \langle \mathbf{w}_k, \mathbf{w}_l \rangle$):** How strong the card is inside its optimal home or package (e.g., *Magda, Brazen Outlaw* + *Clock of Omens*).

---

## 3. Cross-Pod Predator-Prey Tensor Models (Stax, Hatebears & Meta-Counters)

Models 1 and 2 assume transitive scalar strength: Deck A has scalar $\eta_A$, Deck B has $\eta_B$. Commander violates transitivity violently. A *Rule of Law* or *Grafdigger's Cage* reduces your win equity against three midrange creature decks (it costs you a card/mana for zero text), yet massively increases your win equity when seated against three turbo-storm decks.

To capture **inter-deck interaction** without an intractable $V \times V$ parameter explosion, add a low-rank **antisymmetric bilinear interaction term** (analogous to **Blade-Chest** models in competitive matchmaking) between seat $i$'s card vector $\mathbf{x}_i$ and the aggregate opposing pod vector $\mathbf{x}_{-i} = \sum_{j \neq i} \mathbf{x}_j$:

$$\eta_{m,i} = \eta_{m,i}^{\text{base}} + (\mathbf{U}^\top \mathbf{x}_i)^\top \mathbf{M} (\mathbf{U}^\top \mathbf{x}_{-i})$$

where $\mathbf{U} \in \mathbb{R}^{V \times r}$ projects a deck into $r$ latent macro-archetype dimensions (e.g., graveyard-reliant, artifact-ramp, spell-velocity, creature-combat) and $\mathbf{M} \in \mathbb{R}^{r \times r}$ is a learned matchup interaction matrix.

### What this unlocks for card ranking
For any meta distribution $\mathcal{P}$ of opposing decks, a card $k$'s **Meta-Adjusted Value** has a closed-form gradient with respect to the field:

$$\text{Value}(k \mid \mathcal{P}) = \beta_k + \mathbf{u}_k^\top \mathbf{M} \, \mathbb{E}_{d_{\text{opp}} \sim \mathcal{P}}[3 \cdot \mathbf{U}^\top \mathbf{x}_{\text{opp}}]$$

You can now rank *silver-bullet interaction and stax pieces* (*Cursed Totem*, *Drannith Magistrate*, *Pyroblast*, *Rest in Peace*) dynamically as a function of the expected tournament field, separating cards that are intrinsically strong from cards that punish greedy metagames.

---

## 4. Double / Debiased Machine Learning (DML) for Causal Slot-Swap Effect

If we care less about predictive model fit and want a strict causal answer to *"What is the Average Treatment Effect (ATE) of cutting an average flex card for Card $k$, holding commander, pilot, and rest-of-deck shell constant?"*, regression coefficients in massive nonlinear spaces can suffer from regularization bias.

Use Chernozhukov's **Double/Debiased Machine Learning (DML)** framework for partially linear models:
1. **Propensity Model $e_k(\mathbf{z}_i) = P(X_{i,k} = 1 \mid C_i, p_i, \mathbf{x}_{i,-k}^{\text{PCA}}, \text{date})$:** Train a regularized classifier (e.g., LightGBM on spectral/PCA embeddings of the remaining 98 cards, commander, date, and pilot win-rate history) to predict the probability that a deck *chooses* to include card $k$. (Crucially, restrict the sample space solely to decks whose **Commander Color Identity** legally permits card $k$!)
2. **Outcome Model $g_k(\mathbf{z}_i, \mathbf{z}_{-i}) = \mathbb{E}[Y_{m,i} \mid \text{pod context without } k]$:** Train a second out-of-fold model predicting seat $i$'s win indicator (or tournament points, e.g., $5$ for win, $1$ for draw, $0$ for loss) from all pod covariates *excluding* $X_{i,k}$.
3. **Orthogonalized Residual Regression:** Using $K$-fold cross-fitting, compute the treatment residual $\tilde{X}_{i,k} = X_{i,k} - \hat{e}_k(\mathbf{z}_i)$ and outcome residual $\tilde{Y}_{m,i} = Y_{m,i} - \hat{g}_k(\mathbf{z}_i, \mathbf{z}_{-i})$, then estimate the causal effect $\hat{\theta}_k$:

$$\hat{\theta}_k = \frac{\sum_{m,i} \tilde{X}_{i,k} \tilde{Y}_{m,i}}{\sum_{m,i} \tilde{X}_{i,k}^2}$$

### Why this is clever
* **Positivity Enforcement:** If $e_k(\mathbf{z}_i) \approx 1$ (e.g., *Sol Ring*, or *Tivit* running *Time Sieve*), $\tilde{X}_{i,k} \approx 0$ and the variance $\text{Var}(\hat{\theta}_k)$ cleanly explodes—explicitly flagging that the data lacks counterfactual decks *without* the card, rather than silently extrapolating nonsense.
* **True Flex-Slot Identification:** Cards with $e_k(\mathbf{z}_i) \in [0.15, 0.85]$ represent active deckbuilding disagreements among skilled pilots within the same archetype. DML gives $\sqrt{N}$-consistent, asymptotically normal confidence intervals on whether those disputed cards actually gain percentage points.

---

## 5. Set-Transformer + Shapley Values (Coalitional Game Theory)

Because MTG deckbuilding is fundamentally non-additive (a 3-card combo has near-zero marginal utility if you run 2 of the 3 pieces, and massive utility when all 3 unite; conversely, running a 14th 2-mana rock exhibits diminishing returns), linear and pairwise models still miss higher-order structural constraints like mana curve and tutor chains.

1. **Train a Permutation-Invariant Set Encoder:** Represent each 100-card deck as an unordered set of rich card feature vectors (Oracle text embeddings, mana value, pips, card types, functional tags) fed through a **Set Transformer** (Lee et al.) or DeepSets architecture with self-attention across the 100 cards, producing a deck embedding $\mathbf{h}_{d_i}$. Feed the four pod embeddings $[\mathbf{h}_{d_1}, \mathbf{h}_{d_2}, \mathbf{h}_{d_3}, \mathbf{h}_{d_4}]$ plus seat one-hots into a cross-pod attention block trained via cross-entropy on match outcomes.
2. **Counterfactual Marginal Shapley Attribution:** Define the value function $v(S)$ of a subset of cards $S$ inside an archetype by marginalizing missing slots over the empirical archetype distribution (replacement with an archetype-median flex card, preserving 100-card legality rather than zero-padding). Estimate each card's **Shapley Value** $\phi_k(C)$ via Monte Carlo permutation sampling or TreeSHAP (if using gradient-boosted trees on functional cluster features):

$$\phi_k = \sum_{S \subseteq D \setminus \{k\}} \frac{|S|!(|D| - |S| - 1)!}{|D|!} \Big[ v(S \cup \{k\}) - v(S) \Big]$$

By the Shapley efficiency axiom, the deck's total win-rate delta over a baseline shell decomposes *additively and uniquely* across its 99 cards, automatically crediting tutors, mana enablers, and combo payoffs in exact proportion to their coalitional necessity.

---

## Four Critical Domain Adjustments Before Fitting Anything

Regardless of which model family is chosen, applying these four domain constraints makes the difference between noisy artifacts and publication-grade rankings:

| Pitfall | Mathematical Fix |
| :--- | :--- |
| **Color Identity Truncation** | A card's non-inclusion $x_{i,k} = 0$ in a deck whose color identity forbids $k$ is a *structural zero*, not a deckbuilding choice. Mask or center card effects relative to legal color-identity baselines so colorless cards aren't penalized against 5-color piles. |
| **Swiss Matchmaking Bias** | In later Swiss rounds (e.g., 3-0 pods), strong decks exclusively face strong decks, compressing raw win rates back toward $25\%$. A pod-level Plackett-Luce model handles this **automatically** because opponent strength $\eta_{m,j}$ is in the denominator! Pairwise/DML methods *must* condition on opponent strength or Swiss point bracket. |
| **Temporal Meta Drift & Bans** | Card value shifts instantaneously when sets release or bans hit (e.g., *Dockside Extortionist* / *Mana Crypt* era vs. post-ban meta). Weight log-likelihood terms with an exponential time-decay kernel $w(t) = \exp(-\lambda \Delta t)$ or use dynamic state-space priors ($\beta_{k, t} \sim \mathcal{N}(\beta_{k, t-1}, \sigma_{\text{drift}}^2)$, akin to Glicko/TrueSkill through time). |
| **Lower-Confidence-Bound (LCB) Ranking** | Never sort leaderboards by point estimate $\hat{\beta}_k$, or a 1-of card that went 5-for-7 will top the chart. Rank by the **Empirical Bayes Posterior Lower Quantile** (e.g., $\mu_{\text{post}, k} - 1.645 \, \sigma_{\text{post}, k}$, or conservative Thompson / Bayesian credible lower bound), which naturally balances effect size against sample uncertainty. |

---

## Recommended Implementation Roadmap

1. **Stage 1 (Baseline Backbone):** Fit the **Pod-Level Davidson/Rao-Kupper Plackett-Luce model** in PyTorch or JAX using L-BFGS / AdamW with seat offsets, hierarchical pilot shrinkage, commander intercepts, and Elastic Net penalties on $\boldsymbol{\beta}$, evaluated strictly via **out-of-time pod log-loss** (predicting future tournament outcomes from past card ratings).
2. **Stage 2 (Synergy & Meta Layer):** Freeze or warm-start the scalar terms and add the **rank-$r$ Factorization Machine + Antisymmetric Pod-Interaction vectors** ($\mathbf{w}_k, \mathbf{u}_k$), using variance explained in out-of-sample pod log-loss to select rank $r$. From that single trained model, export a **Universal Staple Tier List** ($\beta_k$), **Commander-Specific Best-in-Slot Rankings**, and a **Meta-Counter Index**.