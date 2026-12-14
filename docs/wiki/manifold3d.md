# Manifold3D: a non-linear latent space of the particles (experimental)

## In plain words

Proteins move, and each picture shows one of them at one moment. This step uses a neural network to lay all particles
out as on a chart, so that those with a similar shape lie close together. Groups on the chart are different states of
the protein, and paths between them are movements. For every point of the chart the network can draw a map.

It can describe large, curved movements that simpler methods describe badly. But it can also arrange the particles
wrongly, and in tests it was not consistently better than the simpler method ([[modes3d]]). It is therefore
experimental, and its results need checking.

## The problem

[[modes3d]] describes each particle's map as the mean plus a *linear* combination of $K$ modes. That is the right model
for small changes, but not for two common cases. A domain that swings far traces a curved path through the space of
maps: a linear model needs many modes for it, and its series cross-fade density instead of moving it. A set of
discrete states sits at the corners of a simplex: the linear coordinates of a mixture of states are spread out, and
clusters in them are less separated than the states are. **Manifold3D** (*Latent space, non-linear*) places every
particle at a point $z_i$ of a low-dimensional latent space (`latent_dim`, 2 to 10) and fits a decoder that makes a 3D
map for any point of it, at the fixed poses of a consensus refinement: a latent-variable model of heterogeneity as in
cryoDRGN (Zhong et al. 2021), with a decoder that makes the coefficients of a few basis maps instead of the map itself.
Discrete states come out as clusters of points, continuous motions as paths through them.

The job type is experimental and hidden from the New job list: on EMPIAR-10076 and EMPIAR-10180 it was not
consistently better than Modes3D (below). Its jobs open, run again and are made from the Python API and MCP.

## The idea in simple terms

A linear model describes the particles as the mean map plus a few sliders, each adding a fixed difference map; a
swinging arm then needs many sliders and still fades rather than moves. A non-linear model lets one knob turn several
sliders together along a curve, so one coordinate can follow the swing and a cluster of coordinates can stand for a
state. The price is a fit that can settle in a wrong arrangement, so every run is checked by fitting the two half
sets apart and comparing what they predict.

## The model

Particle $i$ at its refined pose ($A_i$, $t_i$, CTF $c_i$, contrast scale $a_i$, as in [[modes3d]]):

$$X_i = a_i\, c_i\, e^{-2\pi i k \cdot t_i}\, P_{A_i} V(z_i) + N_i$$

$$V(z) = \mu + \sum_{m=1}^{M} \phi_m(z)\, W_m$$

with the prior $z_i \sim \mathcal{N}(0, I)$.

$\phi: R^d \to R^M$ is a small neural network (a linear map plus a three-layer MLP with SiLU activations, its last
layer started at zero, so the decoder starts linear), $W_1 \ldots W_M$ are M basis maps (`n_basis`, 16). The maps the
model can make lie on a d-dimensional curved surface inside the (M + 1)-dimensional span of $\mu$ and the $W$'s.

The fit is split in two, each half easy when the other is fixed.

**Fixed basis maps: a quadratic form per particle.** With $c = (1, \phi(z))$ and $Q_i = a_i c_i P_{A_i}[\mu, W_1
\ldots W_M]$ (the M + 1 central slices of the band), the Gaussian log-likelihood of an image is a quadratic in $c$:

$$\log p(X_i \mid z) = -\frac{1}{2} c^T G_i\, c + h_i^T c + \mathrm{const}$$

with $G_i = \mathrm{Re}(Q_i^H D Q_i)$ and $h_i = \mathrm{Re}(Q_i^H D X_i)$

($D$ = 2 / $\sigma^2$ per shell with the half-plane weight). One pass over the images gives every particle's $G_i$ and
$h_i$: (M + 1)(M + 2)/2 + M + 1 numbers. From then on the latent fit never touches an image.

**The latent fit.** Each particle has a variational posterior $q(z_i) = \mathcal{N}(m_i, \mathrm{diag}\, s_i^2)$; there
is no encoder (an auto-decoder: the $m_i$, $s_i$ are free parameters). Network and posteriors maximise the evidence
lower bound (Kingma and Welling 2014) with one reparameterised sample $z = m_i + s_i \epsilon$ per step:

$$\mathcal{L} = \sum_i E_{q}\left[\log p(X_i \mid z)\right] - \frac{1}{2}\sum_i \sum_j \left(m_{ij}^2 + s_{ij}^2 - 1 - 2 \log s_{ij}\right)$$

in minibatches of 4096 particles, Adam on the network and a lazy Adam on the per-particle rows (only the rows of the
batch move). Gradient steps alone leave a particle in whichever basin it started in, so before the fit and after
each stretch of epochs a **global search** scores every particle at 1024 latent points of other particles and moves
it to the best one where that explains its image better than its own point.

**Fixed latent points: linear basis maps.** For fixed posteriors the maps enter linearly again. $E[c_i]$ and
$E[c_i c_i^T]$ under $q$ (16 samples) go into the same voxel-wise (M + 1) x (M + 1) normal equations as Modes3D's
M-step, one back-projection pass, solved with the same regulariser (0.02 on the mean, `reg_lambda` on the basis).

**The start** is Modes3D's probabilistic PCA with M modes, with $W_m = s_m u_m$ (sd times the unit mode), so its
coordinates are $\mathcal{N}(0, I)$. The latent start is the first d principal components of the *map changes* those
coordinates make (the coordinates weighted by the basis maps' inner products: on a two-state test the plain
components lost the states), and the decoder's linear layer is the least-squares map from them back.

**The elastic model** (`model` elastic) has no network. Each particle's map is one canonical map $T$
deformed by a linear combination of $K$ = `latent_dim` (1-6) smooth displacement fields:

$$V_i(r) = T\left(r + u_i(r)\right)$$

$$u_i(r) = \sum_{k=1}^{K} z_{ik} D_k(r)$$

with $z_i \sim \mathcal{N}(0, \mathrm{diag}(s^2))$.

The fields $D_k$ (on `n_ctrl`$^3$ control points, rms 1 Å over the mask, so $z_{ik}$ is an rms displacement in Å;
the table and the model file give $z_{ik} / s_k$, in units of the prior sd, as the other latent models do) are
not trained on the images. They come from registering reconstructions: the particles are put in `elastic_bins` groups
(k-means of their coordinates: Modes3D's in the first round, the amplitudes later), each group is reconstructed at
its poses, and each group's map $W_b$ is registered to the template by maximising

$$-\frac{n_{eff}}{2\sigma_b^2} \left\Vert W_b - s_b\, T(r + u_b(r)) \right\Vert^2_{mask} - \frac{1}{2} \sum_{j \sim j'} \frac{|c_j - c_{j'}|^2}{(\mathrm{strain}\, h)^2}$$

($\sigma_b^2$ the group's noise per voxel from its two halves, $n_{eff}$ the independent resolution elements at the
low-pass, $c$ the control displacements $h$ apart), coarse to fine. The first template is the group in the middle of
the motion: the mean map is blurred where parts move, and fields that bring sharp groups onto a blur leave the average
blurred. The fields' particle-weighted mean is removed (the canonical frame is the population's mean shape), $T$
becomes the average of the groups brought back by their inverse fields, and the $D_k$ are the principal fields of the
groups. Each particle's amplitudes are then fitted to its image: around anchor points $z_c$ on a grid the map is its
first-order expansion

$$V(z_c + \delta) \approx T(r + u_c) + \sum_k \delta_k \nabla T(r + u_c) \cdot D_k(r)$$

so the log-likelihood is a quadratic form in $(1, \delta)$ from one projection pass (the statistics of the basis model
above, with the anchor map and its $K$ derivative maps as channels); per anchor the MAP $\delta$ inside one anchor
spacing and its Laplace evidence, the best anchor kept; the prior sd $s$ by EM. Three such rounds (`rounds`) take
seconds to minutes. Per-image amplitudes of a linear basis of deformations of one map were the idea of HEMNMA (Jin et
al. 2014), with normal modes of an elastic network as the basis; here the basis comes from the data.

**The motion-compensated map** is what the elastic model adds: the particles are put in `map_bins` groups by their
amplitudes, every group's two half maps are reconstructed at the full box (`map_res_a`), and for each half set alone
the groups are registered to a template (the model's, then that half's compensated map) with one field per amplitude
for all groups at once - $u_b = \sum_j \phi_j(\bar z_b) P_j$, $\phi$ the group's mean amplitudes and their products -
brought back by their inverse fields and averaged by particle count. The fields are carried by pseudo-atoms on the
density with an elastic-network prior on atom pairs, $\frac{1}{2}\sum_{ij} (e_{ij} \cdot (d_i - d_j))^2 / (\epsilon |r_{ij}|)^2$
($e_{ij}$ the pair's direction): a domain that turns as a rigid body costs almost nothing, where a smoothness prior on
a grid charges a rotation for its gradient (the energy of the anisotropic network model, Atilgan et al. 2001; elastic
networks for conformational change, Tama and Sanejouand 2001; here used as a registration prior). The two halves of
the compensated map are independent: each comes from a model fitted on that
half set alone (its own fields, template, amplitudes and groups), so their FSC is gold-standard at every resolution;
fitting the two half models costs about twice the model's time.

**Half-set check.** The model is fitted again on each gold-standard half alone. Then `half_particles` particles are
placed in both half models (decoder and maps fixed, a global search and a latent fit of their $q$ alone), and the map
change each half model predicts for each particle - $V(z)$ minus the particles' mean map, in the mask - is correlated
between the two halves. Pooled over the particles this is `agreement`: ~0 for noise, which does not reproduce.

## The algorithm

1. Particles at the consensus poses, loaded to the finer of the filter (x 0.9) and the clusters' resolution; the
   model's band box is the smallest whose Nyquist holds 1.1 x the filter frequency plus two shells.
2. Start: Modes3D's solve with M modes (`ppca_iter` iterations; on `ppca_particles` of them, the others then
   placed at the best of the subset's points), the latent start and the linear decoder from it.
3. `rounds` times: a statistics pass ($G_i$, $h_i$, scales); the latent fit (`epochs` passes over the quadratic
   forms, global searches in the first round, one in later rounds); except after the last round, the moments of
   $c$, a back-projection pass and the voxel solve for new basis maps (masked, low-passed to the filter).
4. `half_check`: steps 2-3 on each half alone, the check particles placed in both, `agreement` (warning below 0.3).
5. Clusters: a Gaussian mixture on the latent means, `n_clusters` components or (0) the number with the lowest BIC
   among 2-10. Per cluster the decoder's map at its centre (clusterNN_decoded.mrc) and, if `cluster_res_a` > 0, a
   reconstruction of its particles with gold-standard halves at their poses (classNN_ maps, for Select / Refine3D).
6. A series along the first principal component of the latent points (5th - 95th percentile, pc1_fNN.mrc with a
   ChimeraX .cxc), model.pt (the decoder and basis maps for the volume explorer, which computes the map at the
   pointer on the CPU), per-particle z_1 .. z_d, pc_1 .. pc_3, z_sd and scale.

## In the code

One pass over the images gives every particle's quadratic form: `Q` are the CTF-weighted slices of mean and basis,
`Gm` and `hm` the form's matrix and vector:

{{code celeris.manifold.stats_pass}}

The variational fit on those forms; note the KL term, the single sample `z = mj + exp(lj) * randn`, and that the
global search runs at the start of each stretch of epochs:

{{code celeris.manifold.fit_latent}}

The global move: every particle scored at candidate latent points by its quadratic form, kept where it improves:

{{code celeris.manifold.search_latent}}

The half-model check: the predicted map changes of the same particles in the two half models, correlated through
the basis maps' inner products (`G11`, `G22`, `G12`) without forming the maps:

{{code celeris.manifold.half_agreement}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `latent_dim` | 8 | Dimensions of the latent space (2 for a scatter you can read directly; elastic: 1 to 6 displacement fields, 3 when not given). |
| `model` | basis | basis: non-linear coefficients of basis maps; elastic: a linear basis of displacement fields from registered reconstructions, per-particle amplitudes, and the motion-compensated map. |
| `n_basis` | 16 | $M$, the basis maps; the maps the model can make lie in their span. More: larger changes, slower (memory about $M^2 / 2$ accumulators). |
| `filter_res_a` | 10 | Finest resolution of the heterogeneity model (Å). |
| `highpass_a` | 0 | Frequencies coarser than this are left out (Å; 0: none). |
| `rounds`, `epochs` | 3, 40 | Rounds of (latent fit, basis re-solve), each two passes over the particles; latent-fit epochs per round (seconds, no images read). |
| `ppca_iter`, `ppca_particles` | 8, 0 | The linear start: iterations, and the particles it is solved on (0: all). On EMPIAR-10076 a start on 30,000 particles was 27 % faster and separated the minor classes less well (k-NN accuracy 0.646 against 0.663 with all particles). |
| `hidden`, `layers` | 256, 3 | The decoder's size. |
| `n_ctrl`, `strain` | 0, 0.5 | Elastic: control points per axis (0: 14) and the smoothness prior. |
| `elastic_bins`, `map_bins` | 16, 24 | Elastic: groups of particles registered for the fields each round, and groups of the motion-compensated map. |
| `map_res_a` | 0 | Elastic: resolution of the motion-compensated map (Å; 0: the particles' Nyquist); it sets the loaded box and the map's. |
| `flex_poses`, `flex_pose_res_a` | off, 0 | Experimental, elastic: refine each half set's poses against its own motion-compensated map in every amplitude group's shape, at that resolution (Å, required), and make the map again. On EMPIAR-10180 (139,520 particles at 5 Å) it gained nothing. |
| `reg_lambda`, `sym`, `per_particle_scale` | 0.01, C1, on | As in Modes3D. |
| `n_clusters` | 0 | Clusters of the latent points (0: the number with the lowest BIC, 2 to 10); each becomes a class. |
| `cluster_res_a` | 6 | Resolution of the clusters' reconstructions (Å; 0: decoder maps only); the elastic model reconstructs them to the resolution of its motion-compensated map (`map_res_a`). |
| `half_check`, `half_particles` | on, 20000 | The half-model check (about twice the time) and how many particles it places. |
| `classes`, `max_particles` | (all), 0 | Only the particles of these classes of a classification; a random subset (0: all). |
| `n_frames` | 10 | Frames of the series along the first principal component of the latent points. |
| `diameter_a` | 0 | Particle diameter for the mean's sphere mask (Å; 0: from the extraction). |
| `seed`, `gpus`, `scratch` | 0, auto, auto | Random seed; the GPUs used; the scratch-disk copy of the stacks. |

## Reading the results

- **Measured.** On EMPIAR-10076 (87,327 ribosome assembly intermediates at the published poses, `latent_dim` 8, one
  RTX 4500 Ada) the published minor classes came back from the latent points as well as from cryoDRGN's published
  latent coordinates of the same particles (nearest-neighbour accuracy 0.663 vs 0.664), and a Gaussian mixture on the
  points matched the classes better than one on Modes3D's 8 modes (adjusted Rand index 0.652 vs 0.525). The run took
  25 minutes. On EMPIAR-10180 (pre-catalytic spliceosome, a continuous motion) it agreed with cryoDRGN's latent space
  less than Modes3D did (Modes3D's first two canonical correlations with it: 0.86 and 0.80). On simulated states of
  beta-galactosidase that differ by a domain turned within a mask (views and noise of EMPIAR-10204; [[class3d]],
  "Which tool for which difference"), its clusters matched the states as well as masked Class3D at 10° and 15°
  (adjusted Rand index 0.201 and 0.456, against 0.240 and 0.496) and not at 5° (0.000); on EMPIAR-10180 with a mask on
  the SF3b region, the clusters of each half set alone agreed with those of the full set at an adjusted Rand index of
  only 0.27. For a continuous motion start with [[modes3d]]; check clusters with it or with [[class3d]].
- **The elastic model, measured.** On a simulated hinge (an arm of small blobs turning ±30° on a body; 20,000
  particles, box 128 at 2 Å per pixel, SNR 0.05, true poses) the arm's FSC to the truth, averaged
  over 10-6 Å, was 0.273 in the plain reconstruction and 0.737 in the motion-compensated map (0.809 for the 1,265
  particles nearest the canonical state reconstructed alone, a noisier map at 6-4.5 Å); the rest of the particle read
  0.981 and 0.984. The amplitudes predicted the true angle with R² 0.993, and the model, the two half models and the
  map took 66, 56 and 122 s on one RTX 4500 Ada. On EMPIAR-10180 (139,520 spliceosome particles at the
  deposited consensus poses, `latent_dim` 3, independent halves, 79 min on one RTX 4500 Ada) the compensated map read
  6.80 Å against 7.06 Å for the same particles reconstructed plainly in the deposited SF3b mask and 4.42 vs 4.53 Å in
  the helicase mask (corrected FSC; median local resolution 9.7 vs 10.8 Å and 7.6 vs 7.8 Å), the core and the whole
  map unchanged at 4.46 and 4.53 Å; its three amplitudes agreed with cryoDRGN's latent space less than Modes3D's four modes (first
  canonical correlations 0.81 / 0.74 against 0.86 / 0.79).
- **agreement** is the job's honesty check: the correlation of the map changes two independent half models predict
  for the same particles. Near 0 the latent space holds noise (the job warns below 0.3). It is one number for the
  whole model, not per axis.
- **Latent axes have no meaning of their own.** The prior is rotation-invariant, so z_1 is not "the first motion";
  the explorer and latent.png show the first principal components of the points, and the series along PC1 is one
  path among many. Clusters and paths are the results; individual coordinates are not.
- **Cluster resolutions are selection-dependent**: the clusters come from latent points fitted on both halves
  together, so the halves of a cluster are not independent of the classification. Refine a cluster, or compare it
  with a random subset of its size, before reading its FSC as a gain.
- **Decoded and reconstructed maps differ.** clusterNN_decoded.mrc is the model's map at the cluster centre,
  band-limited to the filter; classNN_map.mrc is the cluster's particles reconstructed at their poses, to
  `cluster_res_a`. Trust the reconstruction for detail and the decoded map for what the model thinks varies.

## Pitfalls

- **A low `agreement`**: below 0.3 the latent space holds noise; do not read clusters or paths from it.
- **Reading single coordinates**: latent axes have no meaning of their own; use clusters, paths and the decoded maps.
- **Clusters as classes without a check**: reconstruct them, compare with a random subset of the same size, and
  refine before trusting their FSC.
- **Choosing Manifold3D first**: on the data sets above it was not consistently better than [[modes3d]], which is
  faster and simpler to read.

## References

{{refs zhong2021 punjani_fleet2021 kingma_welling2014 jin2014 atilgan2001 tama_sanejouand2001}}
