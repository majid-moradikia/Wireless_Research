# Model and notation

The question is whether knowledge of correlated interference helps choose an enabled-channel map when an audio payload must arrive within a fixed deadline. A map changes the **ordered opportunities** for delivery. The actual receiver outcome still depends on the interference history and the packet draws. The experiment distinguishes four objects.

| Object | Conditions on | Unit |
|---|---|---|
| Forecast | Known current regime statistics, candidate map and future activation counter | Expected cost or miss probability per generated payload |
| Path-conditional outcome | A complete simulated interference trajectory and actual hops | Conditional mean over packet outcomes |
| Realization | The same path plus preallocated packet uniforms | Delivery flag, confirmation flag or count |
| Waveform error | A particular content excerpt, its encoded bytes and a loss mask | Error energy divided by clean decoded energy |

All indices start at zero. Use microseconds for event arithmetic, MHz for channel centers, watts for power addition, dBm for absolute power reporting and dB for ratios. Counts are per **offered** payload unless labeled as totals. A claim about a simulated device is outside the scope of the model.

## 1. From source activity to directional error probabilities

[Notebook 01](../notebooks/01_Wireless_System_and_Interference.ipynb) uses [phy.py](../src/afh/phy.py), [interference.py](../src/afh/interference.py) and the common system parameters from [pilot.json](../configs/pilot.json). The historical pilot had additional search settings. Sections 3 and 4 define the final bank and decision rules.

### 1.1 Channels and desired signal

Data channel $k\in\{0,\ldots,36\}$ has center $f_k=2404+2k+2\mathbf1_{\{k>10\}}$ MHz. The desired two-path power gain and conversion from dBm are

$$
G_k=\frac{\left|1+\rho\exp\{j[\phi-2\pi(f_k-f_0)\tau_d10^{-3}]\}\right|^2}{1+\rho^2},
\qquad W(p)=10^{-3}10^{p/10}.
$$

Here $j^2=-1$ in the complex exponential. The relative amplitude is $\rho=0.78$, phase $\phi=0.8$ rad, reference $f_0=2440$ MHz and delay $\tau_d=70$ ns. The phase factor converts MHz·ns into cycles. Normalizing over phase retains the actual frequency-selective fades. Both directions use $S_k^D=S_k^A=W(-83)G_k$ W. Thermal noise for receiver $r$ is $N_r=k_BT B10^{F_r/10}$ W with $k_B=1.380649\times10^{-23}$ J/K, $T=290$ K, $B=10^6$ Hz and noise figures $F_e=F_p=8$ dB for earbud and phone.

### 1.2 Spectral coupling

For center $f_c$, define the dimensionless tapered shape

$$
w_c(f)=\frac{1+\cos(\pi\,\mathrm{clip}((|f-f_c|-8)/4,0,1))}{2}.
$$

The normalized receiver admission is

$$
\eta_{c,k}=\frac{\int_{-4}^{4}w_c(f_k+\nu)|H(\nu)|^2\,d\nu}
{\int_{f_c-12}^{f_c+12}w_c(f)\,df}.
$$

Both integrals use MHz. The modeled receiver has zero gain outside this complex baseband. Its symmetric 81-tap FIR uses a Kaiser window with parameter 7. The cutoff solves $F_s\sum_m h_m^2=B$ for $F_s=8$ MHz expressed in Hz and $\sum_m h_m=1$. The template approximates WLAN power distribution. There is no synthesized WLAN OFDM waveform in the campaign.

### 1.3 Activity and gating

External WLAN $X(t)$ and collocated activity $Y(t)$ are independent stationary two-state continuous-time Markov chains. Each has ON probability $p=0.1$ and correlation time $\tau=2000$ µs. OFF and ON durations are exponential with respective means $\tau/p$ and $\tau/(1-p)$. For lag $\delta\ge0$ µs, set $u=1-e^{-\delta/\tau}$. In state order OFF, ON,

$$
P(\delta)=\begin{pmatrix}1-pu&pu\\(1-p)u&1-(1-p)u\end{pmatrix},
\qquad \pi=(1-p,p),\qquad \pi P(\delta)=\pi.
$$

The correlation of the latent binary states is $e^{-\delta/\tau}$. At $p=0$ or $1$ only one stationary state is reachable. Overlap and error probabilities have their own dependence induced by the observation windows.

For disjoint ON spans $[a_\ell,b_\ell)$, start $t$ and duration $w>0$,

$$
x(t,w)=\frac{1}{w}\sum_\ell
\max\{0,\min(t+w,b_\ell)-\max(t,a_\ell)\}.
$$

Use the corresponding expression $y$ for local activity. Event gates enable neither, only $X$, only $Y$, or both, with integer codes 0, 1, 2 and 3. Gates suppress a source's contribution while the original process continues. The held receiver windows below share the same timeline. Earlier NIST WLAN profiling traces have separate clocks and are supplementary, with no synchronized Bluetooth delivery observations.

### 1.4 SINR and error curves

At a potential subevent start $t$, the three gated fractions are $x_D=x(t,560)$, $x_A=x(t+710,80)$ and $y_A=y(t+710,80)$. External total ON power at both receivers is $P_X=W(-72)$ W at 2412 MHz. Local peak in-channel leakage is $P_Y=W(-90)$ W at 2437 MHz. Local receiver attenuation is averaged as **linear gain** $g(y)=1-y+y10^{-3/10}$. The two linear ratios are

$$
\gamma_D=\frac{S_k^D}{N_e+x_D P_X\eta_{X,k}},\qquad
\gamma_A=\frac{S_k^A g(y_A)}
{N_p+x_A P_X\eta_{X,k}+y_A P_Y\eta_{Y,k}/\max_\ell \eta_{Y,\ell}} .
$$

Only the phone receives the local contribution. External power is filtered from total power. Local leakage is already specified at its peak, so the normalized shape introduces no second isolation loss. A quiet and local-only path have equal forward probabilities for identical hops, as do external-only and combined under the same external activity.

The [DATA](../data/fixtures/paper01_gfsk_per.csv) and [response](../data/fixtures/paper01_gfsk_ack_per.csv) tables come from earlier random-block LE 1M GFSK simulations. The campaign uses 560 and 80 bits, respectively. The simulation assumed $BT=h=0.5$, eight samples per symbol, ideal synchronization, Gaussian-equivalent disturbance and differential phase detection, with seeds 12841 and 12842. For $e_i$ block errors in $N_i=8000$ trials at node $i$ from −8 to 32 dB in 2 dB steps, $\tilde q_i=(e_i+0.5)/(N_i+1)$. ACK uses the monotone envelope $\max_{l\ge i}\tilde q_l$. Interpolate $\log(q/(1-q))$ against $10\log_{10}\gamma$, clamp at the outer nodes and invert by the logistic function. High-SINR saturation reflects finite trials. No RF parameter is a hardware calibration.

## 2. From a finite hop sequence to receiver risk

[Notebook 02](../notebooks/02_CIS_and_Reliability.ipynb) uses [channel_selection.py](../src/afh/channel_selection.py) and [reliability.py](../src/afh/reliability.py).

### 2.1 Fixed event clock

One forward payload is generated per event $n$ at $10000n$ µs. The modeled burst number and flush timeout are both one. There are four potential opportunities $s=0,1,2,3$ at offsets $1000s$ µs. A 60-byte LC3 payload plus 10 bytes of abstract overhead gives 560 bits and 560 µs at 1 Mbit/s. The possible 80 µs response follows a 150 µs gap. The last DATA and reply end at 3560 and 3790 µs within the 4000 µs deadline. The 150 µs minimum space after a reply fits the fixed grants. There is no next-event retransmission. This controlled CIS abstraction omits encryption, acquisition, queueing and real link-layer scheduling and signaling.

### 2.2 Ordered channel selection

Let $\mathcal E$ be the ascending enabled tuple of length $K$ and $m=\sum_{k\in\mathcal E}2^k$ its bit mask. The stable identifier consists of the letter m followed by ten hexadecimal digits. The counter is $c=(c_0+n)\bmod65536$. Bluetooth Core v6.2, Vol. 6, Part B, section 4.5.8.3 defines CSA #2. The numeric address 0x8E89BED6 is a test input from Part C section 3.

XOR the address halves to obtain $I$. Each application of $F(v)=(17\,\mathrm{perm}(v)+I)\bmod65536$ reverses bits within each byte before the multiply-add. At the first opportunity set $v=F^3(c\oplus I)$ and $p_e=v\oplus I$. Use the index in $\mathcal E$ of $p_e\bmod37$ when enabled. Otherwise use $i=\lfloor Kp_e/65536\rfloor$. For later subevents update $v\leftarrow F(v)$, $p_s=v\oplus I$,

$$
d=\max\{1,\min(3,K-5),\min(11,\lfloor(K-10)/2\rfloor)\},\quad
i\leftarrow\left(i+d+\left\lfloor p_s(K-2d+1)/65536\right\rfloor\right)\bmod K .
$$

Emit $\mathcal E_i$ each time. Both directions use this hop $h_{n,s}$. A map change can alter several hops. A finite plan can omit enabled channels, and confirmation can suppress planned transmissions.

### 2.3 A conditioned event

Given all RF spans and hops, let $d_s,a_s\in[0,1]$ be the forward and response error probabilities. The response probability on entry is $g_s=1-d_s+\alpha d_s$ where $\alpha=0.5$ is recognition after invalid DATA. Residual packet draws are independent conditional on this path. Let $\mathbf p_s=(U_s,R_s,C_s)$ before opportunity $s$ denote undelivered, delivered but unconfirmed, and confirmed probabilities. Starting from $(1,0,0)$, suppress the subscript on the right and update

$$
\mathbf p_{s+1}=\mathbf p_s M(d,a),\qquad
M(d,a)=
\begin{pmatrix}
d&(1-d)a&(1-d)(1-a)\\
0&1-g(1-a)&g(1-a)\\
0&0&1
\end{pmatrix}.
$$

Recognition of an invalid fresh DATA cannot establish a positive ACK. A recognized corrupt duplicate can confirm a previously delivered payload. $U_4=\prod_s d_s$ gives the receiver miss probability. $U_4+R_4$ gives the sender unconfirmed probability. The expected counts of total DATA, duplicate attempts and replies per payload are

$$
T=\sum_s(U_s+R_s),\quad D=\sum_s R_s,\quad A=\sum_s(U_s+R_s)g_s .
$$

Retries equal $T-1$. For actual packet draws, DATA succeeds when its preallocated uniform is at least $d_s$. Recognition succeeds after failure if its uniform is less than $\alpha$. A sent response is heard when its uniform is at least $a_s$. Stop only on a positive confirmation. The first DATA acceptance alone releases audio. The scalar path tree in `enumerate_outcome` checks the recursion by branching explicitly.

### 2.4 Forecasting with bridges

At subevent boundaries the enabled source state $z=(X,Y)$ has prior $\pi_Z=\pi_X\otimes\pi_Y$ and transition $P_Z=P_X(1000)\otimes P_Y(1000)$ on its supported states. A bridge is a continuous 1 ms path conditional on the two endpoints. Draw independently for each source by rejection until each supported endpoint pair has 512 accepted paths. Pair the two sources by draw index. A sample retains both receiver windows and the joint probability calculation. The primary seeds are 2001 and 2002. Integrate endpoints with their exact transition weights,

$$
\mathcal A_k[(z,i),(z',j)] =
P_Z[z,z']\,\mathbb E[M_{ij}(d_k,a_k)\mid z,z'],\qquad
\mathcal B_k[i,j]=\sum_{z,z'}\pi_Z(z)\mathcal A_k[(z,i),(z',j)] .
$$

Here $i,j$ are payload states. Markov prediction propagates $\pi_Z\otimes(1,0,0)$ over the ordered $\mathcal A_{h_s}$, retaining the boundary state. Independent prediction propagates $(1,0,0)$ over the ordered $\mathcal B_{h_s}$, resetting the RF prior at each step while retaining same-step dependence. Costs use the pre-step masses from section 2.3. For replies multiply active mass at each boundary by the conditional expected response probability at that boundary, then sum. A product of separately averaged DATA and ACK success probabilities would lose their joint dependence.

For the receiver miss alone, sum out the local source. Define $F_k[x,x']=P_X[x,x']\mathbb E[d_k\mid x,x']$ and $\bar d_k=\pi_X F_k\mathbf 1$. With chronological matrix products,

$$
r_M=\pi_X\left(\prod_{s=0}^3 F_{h_s}\right)\mathbf1,\qquad
r_I=\prod_{s=0}^3 \bar d_{h_s}.
$$

This propagation is exact for the estimated kernels. Finite bridge error remains. Independent calibration checks with 2048 bridges (2201, 2202) and 8192 bridges (2301, 2302 in Stage 20C) rescore frozen decisions without changing them.

## 3. Static optimization and held evaluation

[Notebook 03](../notebooks/03_AFH_Optimization.ipynb) uses [optimization.py](../src/afh/optimization.py). The broad original Stage 20 pilot is historical model-check evidence. The following bank is specific to the final benchmarks.

### 3.1 Feasibility and tie order

For scenario, map $m$, starting counter $c$ and metric $f$ define

$$
f_H(m,c)=\frac{1}{H}\sum_{n=0}^{H-1} f\big(m,(c+n)\bmod65536\big).
$$

Stage 20B uses $H=10,50,100,200$, Stage 20C uses $H=50$. Each event begins undelivered. The forecast uses a stationary RF prior for that event. The subsequent held replay preserves the full chronological path. For the appropriate model the tested feasible set satisfies $r_H\le\epsilon=10^{-4}$. First maximize $K$, then minimize the indicated tuple at that cardinality. All decisions use full precision. The final tie break compares the ascending enabled tuples lexicographically.

| Policy | Admissible maps and ranking after cardinality |
|---|---|
| B0 | Always all 37 as context, regardless of feasibility |
| B1 | Full map or the single K36 map keeping the smallest $(\bar d_k,k)$, independent screen |
| B2 | Independent $(r_{I,H},\mathcal E)$ |
| B3 | Markov $(r_{M,H},\mathcal E)$, primary static reliability policy |
| B4-D | Markov $(D_H,r_{M,H},\mathcal E)$, called B4 in Stage 20B |
| B4-T | Markov $(T_H,D_H,r_{M,H},\mathcal E)$, total DATA alternative |

The shared bank is the full map plus each single omission. Row zero represents all channels. Rows 1–37 omit channels 36 down to 0 in enabled-tuple order. An unavailable static decision is explicitly marked. It says nothing about smaller maps outside the bank. Fixed-K36 diagnostics remove the full map and retain the marginal B1 choice and B2/B3 minima with failed status where appropriate. A failed minimum is not a feasible selection. The B4 variants require a feasible map.

A common Markov evaluator also scores available choices. Coverage counts counters satisfying that forecast across the entire 65,536-counter cycle. Overlapping circular starts are descriptive and cannot serve as independent packet samples. The implementation sums nonnegative window parts and directly re-sums near threshold or rank boundaries. Those numerical guards do not relax the threshold or merge distinct costs.

### 3.2 Sampling without outcome selection

The 32 primary H50 starts are $2048j$, $j=0,\dots,31$. Stage 20B uses 64 episodes per start and a separate near-threshold diagnostic. Stage 20C uses 128 fresh primary episodes per start. Its separate diagnostic selects 24 model disagreements where B2 passes its own screen, its map fails the common Markov screen, and B3 is feasible. Rank the ratios $r_{M,H}(\mathrm{B2})/\epsilon$ within $(1,1.1]$, $(1.1,1.5]$, $(1.5,\infty)$. Select eight central quantile ranks per stratum with circular spacing at least 50 from prior chosen and primary starts. These model-targeted cases each use 512 episodes. They cannot establish population-wide false-pass rates.

For static episodes use PCG64 with SeedSequence([master, start, episode, stream, 20]). Masters are 20201217 and 20261217 for 20B and 20C. Streams 0–4 index the external source, local source, DATA, reply and recognition. The same paths and uniforms serve all choices and paired scenarios at each start. Preserve indices through suppressed opportunities. Identical maps share an outcome. Forward risk is identical across paired scenarios differing only in local activity for the same hops.

At one fixed start let $[l,u]$ be the pointwise interval on conditional episode means. A held pass requires $u\le\epsilon$, a held fail requires $l>\epsilon$, otherwise the result is ambiguous. An estimated pass with a resolved fail is a resolved false pass. Markov-versus-independent disagreement alone cannot resolve one. Report $|\hat r-\bar r|$ and $|\log_{10}\hat r-\log_{10}\bar r|$ for forecast and held means, with zeros handled separately. Cross-start summaries average available starts equally.

## 4. Known-current-statistics controller

[Notebook 04](../notebooks/04_Dynamic_AFH_Controller.ipynb) uses [controller.py](../src/afh/controller.py). At event $n$ use $c(n)=(2048j+n)\bmod65536$. Starts $j=0,\ldots,31$ define independent 60 s base histories. Stage 21A uses PCG64 with SeedSequence([20261218, j, stream, 21]) and the same five stream roles as section 3.2.

| Profile | Repeated event schedule |
|---|---|
| S0 | Combined for all 6000 events |
| S1 | Period 1200. Gate changes at 173, 516, 863 and 1037 |
| S2 | Period 200. Gate changes at 37, 83, 127 and 169 |

S1 and S2 cycle through quiet, external, combined, local, quiet. Labels apply at the indicated event. Exposure differs between profiles.

1. Begin on all 37. At each event apply any pending change due now at both endpoints before the first subevent.
2. Every $H=50$ events assess the next horizon at $c_a=(c(n)+L)\bmod65536$, $L=5$ events. Assume the **current** label persists. The controller sees no future labels or held draws.
3. B0 stays full. B1-A admits only full, marginal and incumbent maps. B2-A uses all 38 independent forecasts. B3-Direct and B5-R use Markov reliability. B5-T uses the Markov total-DATA ranking. Select the full map if feasible. Otherwise rank feasible reduced maps by the applicable costs, risk and enabled tuple. B1-A minimizes independent risk among its allowed reduced maps.
4. If none passes, flag fallback and minimize $(r_H,-K,\mathcal E)$ over allowed maps. B3-Direct always follows its raw decision. For guarded policies an infeasible incumbent bypasses recovery checks. A feasible reduced incumbent can return to full only after two consecutive assessments with full-map own-model forecast $\le0.8\epsilon$. An interruption resets the streak. Same-cardinality changes need no recovery streak.
5. Request an update only if the choice changes. The old map remains active for the five-event lag, even for urgency or fallback. No pending decision is overwritten or revised on a regime switch.

Count actual changes at activation. Initial five events, 119 complete activation windows and a final 45-event tail contribute to session means. Horizon calibration excludes startup and tail. Censored reduced-map spells have no assumed completion time. Signaling is abstract, known statistics require no physical sensing, and a request count cannot establish airtime or energy use.

## 5. Real LC3 excerpts and distortion

[Notebook 05](../notebooks/05_Real_Audio_Evaluation.ipynb) uses [audio.py](../src/afh/audio.py). Here $D(L)$ is waveform distortion for a loss **set** $L$. It is distinct from $D_H$ duplicate count and $L$ as the activation lag.

### 5.1 Frame identity

Each of four 16 kHz mono PCM16 excerpts contains 208 frames of 160 samples each. Native LC3 encodes 60 bytes per 10 ms frame, or 48 kb/s. Each encoded row maps to one offered payload. The clean reconstruction $y_0$ uses every packet in sequence. No level adjustment occurs after the approved preparation.

### 5.2 Receiver mask

For one history, profile, policy and block $b=0,\ldots,27$, frame $i=0,\ldots,207$ uses absolute radio event $n=208b+i$. The codec resets between excerpts while the RF timeline continues. The last 176 events are omitted from audio only. A receiver delivery passes the original row once. Otherwise the native decoder receives NULL for concealment. Unconfirmed successful delivery remains valid audio. The four probes share masks. They cannot multiply the number of independent radio paths.

### 5.3 Objective error

For all $N=33280$ samples of the decoder output $y_L$,

$$
D(L)=\frac{\sum_{t=0}^{N-1}(y_L[t]-y_0[t])^2}{\sum_{t=0}^{N-1}y_0[t]^2}.
$$

Convert to float64 before subtraction. The denominator is positive and $D(\varnothing)=0$. This includes decoder recovery after the last erasure through the excerpt end. No extra tail is appended.

### 5.4 Codec-only comparison

For source $x$ and measured delay $d=40$ samples, use $x[0:N-d]$ as reference and $y_0[d:N]$ as reconstruction, with half-open slices. The same squared-error ratio yields $D_{\rm codec}$ and $\mathrm{SNR}=-10\log_{10}D_{\rm codec}$ dB. Transport distortion compares outputs with equal codec delay. Neither comparison measures listening quality.

### 5.5 Conditional independence

Write $r_{bi}$ for the conditional miss probability given the entire frozen radio path. Independent packet uniforms, FT1 and the controller's independence from held outcomes allow conditional products across frames. Unconditional misses can be correlated. Within one block the expected miss count is $\sum_i r_{bi}$ and expected adjacent pair count is $\sum_{i=0}^{206}r_{bi}r_{b,i+1}$. A run of length three counts twice in the latter.

### 5.6 Exact terms

Suppress $b$ within a block. The probabilities of zero, a particular singleton, and exactly two adjacent losses with no others are

$$
p_0=\prod_i(1-r_i),\quad
w_i=r_i\prod_{k\ne i}(1-r_k),\quad
v_i=r_ir_{i+1}\prod_{k\notin\{i,i+1\}}(1-r_k).
$$

Prefix and suffix products avoid division by zero. Starting from $(z,o,m)=(1,0,0)$, update zero, singleton and at-least-two masses simultaneously by
$(z',o',m')=(z(1-r),o(1-r)+zr,m+or)$.
This positive recurrence avoids subtracting near-unit values. The remaining mass $p_{\rm other}$ equals $m-\sum_i v_i$ mathematically. The implementation instead adds $r$ times the previous mass of older singletons and adjacent-only pairs at each frame.

### 5.7 Conditional multi-loss draws

An overbar denotes an equal average over the 28 blocks. When $\bar m>0$, each draw selects block $b$ with probability $m_b/\sum_j m_j$. In that block let $S_i(k)$ be the suffix probability of at least $k$ erasures from frame $i$ onward. Use $S_i(0)=1$, $S_{208}(k>0)=0$ and
$S_i(k)=r_i S_{i+1}(k-1)+(1-r_i)S_{i+1}(k)$ for $k=1,2$.
With $k>0$ still needed, draw an erasure with probability $r_i S_{i+1}(k-1)/S_i(k)$, decrementing $k$ on success. After two losses use the ordinary remaining probabilities.

Use 64 draws from SeedSequence([20261220, j, profile index, 22]), restarted for each policy and sharing each mask across contents. Set $Z_l=0$ for an exactly adjacent pair and $Z_l=D(L_l)$ otherwise. The estimated block-average distortion is

$$
\widehat{\mathbb E D}=\sum_i\bar w_i D(\{i\})+
\sum_i\bar v_i D(\{i,i+1\})+\bar m\,\frac{1}{64}\sum_{l=1}^{64}Z_l .
$$

Zero multi-loss mass needs no draws. The true residual lies between zero and $\bar p_{\rm other}65535^2 N/\sum_t y_0[t]^2$. The bound can be loose. Within one history the conditional Monte Carlo SE is $\bar m\,s_Z/\sqrt{64}$. For a comparison use the sample SD of the **difference of weighted vectors** at matched draw indices, divided by eight. The block or mask selected by a common random draw can differ by method. Across the 32 independent histories the conditional SE of the mean is $\sqrt{\sum_j \mathrm{SE}_j^2}/32$.

## 6. Unit of inference

[metrics.py](../src/afh/metrics.py) computes signed differences left minus right on matched units, with pointwise two-sided 95% Student intervals

$$
\bar x\ \pm\ t_{0.975,N-1}\,s_x/\sqrt N .
$$

Here $x$ contains one value or one matched difference per independent unit. Use episodes within a fixed static start, and 32 session values per profile for chronological or audio results. Blocks, overlapping windows and profiles sharing the paths are dependent. Do not add Monte Carlo error to a session interval that already reflects the sampled remainder. Report relative improvement as $1-\bar x_{\rm left}/\bar x_{\rm right}$ only with a positive denominator. Intervals are untruncated and pointwise, with no simultaneous guarantee. The prescribed counter grid and deliberately selected diagnostic starts limit generalization.

## 7. Source crosswalk

| Topic | Verified historical source | Reader-facing entry point |
|---|---|---|
| Channel mapping | r38 paper01_csa2.py | [csa2_channels, horizon](../src/afh/channel_selection.py) |
| Link and error curves | r38 paper01_scenario.py, paper01_gfsk.py, paper01_gfsk_afh.py, paper01_bidir.py and Stage 20 radio.py | [Radio.eval and lookup](../src/afh/phy.py) |
| Paths, occupancy and bridges | Stage 20 radio.py and Stage 21A replay21a.py | [intervals, overlap_planes, bridges](../src/afh/interference.py) |
| State propagation and packet draws | Stage 20 kernels.py, reference/reference_kernel.py and replay.py | [conditional, enumerate_outcome, Kernel.score, sampled](../src/afh/reliability.py) |
| Circular coverage and objectives | Stage 20B cycle20b.py and Stage 20C objective20c.py | [circular_mean, select_static](../src/afh/optimization.py) |
| Adaptive decisions | Stage 21A controller21a.py and chronology21a.py | [select, Controller, replay](../src/afh/controller.py) |
| Worked replay and model parity | Stage 21A replay21a.py and Stage 20B event tables | [quick, verify_kernels](../src/afh/simulation.py) |
| LC3 and mask probabilities | r38 paper01_lc3_audio.py and paper01_lc3_multiloss.py, Stage 22 codec22.py and measure22.py | [NativeLC3, weighted_terms, sample_multi](../src/afh/audio.py) |
| Matched inference | Stage 20B/20C and Stage 21A/22 statistics scripts | [interval, paired, audio_intervals](../src/afh/metrics.py) |

See [data provenance](../data/README.md) and [validation report](VALIDATION_REPORT.md) for input ownership, verification scope and execution status.
