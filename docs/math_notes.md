# Mathematical notes

This note states two formal properties of `PrefillDecisionTransformer`: exact permutation equivariance under candidate option reordering, and prefill-once complexity scaling for `K` parallel queries sharing one state.

## 1. Exact permutation equivariance

Let a single decision instance consist of:

- Shared state tokens $x_S \in \mathcal{V}^S$ with mask $m_S \in \{0,1\}^S$ and valid length $s = \sum_{t=1}^{S} m_{S,t}$.
- Query tokens $x_Q \in \mathcal{V}^Q$ with mask $m_Q \in \{0,1\}^Q$ and valid length $q = \sum_{t=1}^{Q} m_{Q,t}$.
- Candidate option sequences $X_O = (x_{O,1}, \dots, x_{O,N})$ with masks $M_O = (m_{O,1}, \dots, m_{O,N})$ and option validity mask $v \in \{0,1\}^N$.
- Primitive type $c \in \{\text{noul}, \text{choice}, \text{score}\}$.

For any permutation $\pi \in S_N$ with permutation matrix $P_\pi \in \{0,1\}^{N \times N}$, define the option-permuted action:

$$(\pi \cdot X_O)_j = x_{O,\pi(j)}, \qquad (\pi \cdot M_O)_j = m_{O,\pi(j)}, \qquad (\pi \cdot v)_j = v_{\pi(j)}.$$

**Theorem 1.** In evaluation mode (dropout disabled), let $f_\theta(x_S, x_Q, X_O, c) \in \mathbb{R}^N$ be the logits emitted by `PrefillDecisionTransformer` and $p_\theta = \operatorname{softmax}(f_\theta / T)$ the probability distribution over valid options. For every permutation $\pi \in S_N$:

$$f_\theta(x_S, x_Q, \pi \cdot X_O, c) = P_\pi f_\theta(x_S, x_Q, X_O, c), \qquad p_\theta(x_S, x_Q, \pi \cdot X_O, c) = P_\pi p_\theta(x_S, x_Q, X_O, c).$$

**Proof.** Trace each stage in order:

1. `StateEncoderBlock` computes $H_S = \operatorname{Enc}_S(x_S, m_S)$ with RoPE positions $[0, \dots, S-1]$. $H_S$ does not depend on $X_O$ and is invariant to $\pi$.
2. In each `BranchCrossAttentionBlock` $\ell \in \{1, \dots, L_B\}$, state keys and values $(K_S^{(\ell)}, V_S^{(\ell)})$ are projected from $H_S$ at positions $[0, \dots, S-1]$. Query tokens $H_Q^{(\ell-1)}$ attend only to $[K_S^{(\ell)}, K_Q^{(\ell)}]$ at positions $[s, \dots, s+Q-1]$, never to any option token. By induction on $\ell$, the prefix cache $(K_{\text{pre}}^{(\ell)}, V_{\text{pre}}^{(\ell)})$ is invariant to $\pi$. Each option branch $j$ receives the identical RoPE span $[s+q, \dots, s+q+O-1]$ and attends only to $[K_{\text{pre}}^{(\ell)}, K_{O,j}^{(\ell)}]$ with zero weight on $j' \neq j$. Thus there is one shared map $\phi_\ell$ applied identically to each branch, giving $H_O^{(\ell)}(\pi \cdot X_O) = \pi \cdot H_O^{(\ell)}(X_O)$.
3. Masked attention pooling and masked mean pooling reduce each branch independently to $z_j^{(0)} \in \mathbb{R}^d$, so $Z^{(0)}(\pi \cdot X_O) = P_\pi Z^{(0)}(X_O)$.
4. `SetComparisonBlock` omits positional encodings along the option axis. With row-wise `RMSNorm`, under $Z \mapsto P_\pi Z$ and $v \mapsto P_\pi v$:
   $$\operatorname{Attn}(P_\pi Z, P_\pi v) = \operatorname{softmax}_v\!\left(\frac{(P_\pi Q)(P_\pi K)^\top}{\sqrt{d_h}}\right) (P_\pi V) = P_\pi \big(A(Z, v) V\big),$$
   because $P_\pi^\top P_\pi = I_N$ and masked row-wise softmax commutes with simultaneous row and column permutation. Residual additions, `RMSNorm`, and `SwiGLUFFN` act row-wise, preserving equivariance across all set layers.
5. The primitive scoring MLP and invalid-option mask ($\ell_j = -10^9$ when $v_j = 0$) act row-wise, and $\operatorname{softmax}(\cdot / T)$ commutes with coordinate permutation. This yields $p_\theta(\pi \cdot X_O) = P_\pi p_\theta(X_O)$. $\blacksquare$

In `NaiveConcatDecisionModel`, option $j$'s `<opt>` marker sits at position $p_j = s + q + \sum_{r < j}(1 + o_r)$. Reordering options alters rotary phase differences $\theta(p_j - t)$ against prefix tokens and other options, breaking equivariance even before training.

## 2. Prefill-once complexity scaling

Consider evaluating $K$ queries over one shared state of length $S$, where each query has length $Q$ and $N$ options of length $O$, with model width $d$, $L_S$ state layers, $L_B$ branch layers, and $L_{\text{set}}$ set layers.

| Mode | State prefill tokens | Attention scaling | Decode tokens |
| :--- | :---: | :---: | :---: |
| Generative LLM (sequential) | $K \cdot S$ | $O(K L [(S+Q+NO)^2 + T_{\text{dec}}(S+Q+NO+T_{\text{dec}})] d)$ | $K \cdot T_{\text{dec}}$ |
| Naive concat (sequential) | $K \cdot S$ | $O(K L (S+Q+NO)^2 d)$ | $0$ |
| Star-attention (sequential) | $K \cdot S$ | $O(K [L_S S^2 + L_B (Q(S+Q) + NO(S+Q+O)) + L_{\text{set}} N^2] d)$ | $0$ |
| Star-attention (parallel) | $S$ | $O([L_S S^2 + K L_B (Q(S+Q) + NO(S+Q+O)) + K L_{\text{set}} N^2] d)$ | $0$ |

Parallel serving encodes $H_S$ and projects $(K_s, V_s)$ once on shape $[1, S, d]$, then broadcasts across all $K$ queries. For state-heavy inputs ($S \gg Q + NO$), total forward token ops move from $K(S + Q + NO)$ toward $S + K(Q + NO)$, while decode steps remain zero. Cross-option token-to-token attention $O(N^2 O^2)$ is replaced by pooled set attention $O(N^2 d)$ with $N \le 8$.
