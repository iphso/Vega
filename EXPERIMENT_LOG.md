# Experiment log — current state

This file was rewritten from 99 numbered sections down to one current-state summary per domain, on direct user request ("97 is way too much... I think you're going crazy from all the weird side tracks and bad prior thoughts"). **Nothing was deleted** — the full, unabridged section-by-section history (every bug, every reverted idea, every exact number) is preserved in `EXPERIMENT_LOG_ARCHIVE.md`. This file is meant to answer "what's actually true right now and why," not "what happened in what order." If this file falls behind (another concurrent session keeps appending numbered sections the old way), that's fine — re-consolidate again rather than trying to prevent it.

A recurring, cross-domain lesson worth stating once instead of N times: **verify by reading the real convergence/failure signal from source, not from documentation or assumption** — every domain in this project (VMEC++, XFOIL, TORAX, OpenFOAM, Warp) has had at least one case where "it ran without an error" and "it produced something real" turned out to be different claims, caught only by checking actual numbers/geometry directly.

---

## Stellarators (VMEC++) — most mature domain, full A/B/C/D bar closed

**Task**: 92-dim boundary Fourier coefficients → 11-target regression. Dataset: proxima-fusion/constellaration, 158,685 rows.

- **The random 80/10/10 split overstates generalization substantially** — a cluster split (holding out entire regions of coefficient space) costs 2.5-3x the RMSE, and the "best" architecture under the random split does not clearly win under the cluster split. Every number from before this finding should be read as an optimistic upper bound; *relative* architecture rankings are more trustworthy than absolute numbers.
- Plain MLP is a strong baseline; SOAP optimizer + wide MLP + ensembling wins in aggregate. Target z-scoring meaningfully helps the two worst-generalizing targets (rotational transform) under the cluster split.
- **VMEC++ integrated as a ground-truth oracle** (pip-installable, ~6-14s/call low-fidelity) — confirmed a real design-search "feasible" candidate was NOT actually feasible (2 of 3 constraints violated, `qi` off by 327%) despite low surrogate disagreement. Oracle now checks every design-search candidate before trusting it.
- Bootstrap/self-training loops (VAE-generated, VMEC++-validated designs added back to training data) show a real, specific, non-uniform effect: rotational-transform targets improve substantially with more synthetic data, magnetic-mirror-ratio targets get worse, and the aggregate mean is not a reliable single number to optimize against — not a case for blind augmentation.
- Gradient-guided latent-space search (`gradient_walk.py`) reached `max_elongation=1.327`, beating the ConStellaration paper's own reported 1.27 baseline on that one target.
- **Cross-domain architecture ranking, confirmed repeatedly across every domain built in this project: GAN > Diffusion > cVAE** on validity and steering signal, with the GAN's generator param-matched exactly to the cVAE's decoder (not a capacity advantage). Diffusion's inference cost is ~200x the other two (200-step ancestral sampling vs. one forward pass) — worth stating next to any diffusion-wins number.
- DESC (second equilibrium code) needed an explicit trig-identity fix to a naive VMEC→DESC coefficient copy (was dropping the `sin·sin` mode partner) before it agreed with VMEC++ at all; now correlates at 0.87 on |ι|.
- Full A/B/C/D bar (oracle/dataset/scoring/generative) closed; viewer built with 3D shape + live physics.
- **Official ConStellaration P1/P2/P3 benchmark problems** (`constellaration.problems`, not this project's own approximations) now targeted directly via gradient-ALM search against a frozen surrogate ensemble + frozen VAE decoder. **P1 solved cleanly and repeatably** — real VMEC++-confirmed feasible designs, `max_elongation` 2.65-2.80 depending on scorer architecture. **P2/P3 blocked by a genuine, confirmed data problem, not a search-technique bug**: `qi` needs to reach 1e-4 (P2) / 3.16e-4 (P3), 1-1.5 orders of magnitude past anything in the real dataset — and, more specifically, the region of design space with very low `qi` and the region satisfying every OTHER P2/P3 constraint (aspect_ratio, iota, mirror, elongation/flux_compression/vacuum_well) barely overlap: minimizing `qi` alone while holding the other constraints only reaches real, VMEC-confirmed `qi`≈0.0036-0.014, still 12-140x too high.
- **Cluster-split-trained scorers must not be used for real search** (explicit standing decision) — good only for honest generalization diagnostics. Confirmed concretely: the cluster-split-trained MLP ensemble that looked fine in isolation was dramatically worse at the one problem known to be solvable at all (P1 predicted `max_elongation` 5.8-6.3 vs. the full-data ensemble's 2.8, 0/50 vs. historically-reliable real-feasible).
- **Held-out RMSE and downstream real-oracle search quality are demonstrably not the same axis** — confirmed a second, independent way: half-SIREN (same hidden=2048/latent=512 recipe as the production MLP, trained on the FULL dataset, 3 seeds) beats MLP at real search quality (P1 `max_elongation` 2.65 vs. 2.80, both real-feasible; P3 standardized worst-constraint-violation +0.378 vs. +0.442) despite no clean RMSE-based case for preferring it over MLP. Picking a production scorer by held-out RMSE alone is not sufficient; real-oracle search battery (`run_p123_battery.sh` + `summarize_p123_distance.py`) is the actual test.
- **Free push vs. staged search on P3, same architecture/ensemble/seeds — an important, clean negative result for staging as currently built.** Three strategies compared: (1) *free push* — minimize `qi` directly, other 4 constraints held fixed, one 40-iteration ALM stage; (2) *continuation* (`--qi-schedule`) — all 5 constraints enforced throughout, only `qi`'s own bound ratchets 3e-2→3.16e-4 across 5 sequential stages (200 total outer iterations), `z` warm-started between stages; (3) *sequential-constraints* (`--sequential-constraints`) — start with ONLY `qi` active (ramped the same way), then add the other 4 constraints one at a time cumulatively, each its own full stage (360 total outer iterations), nothing ever frozen once added. Real-oracle result: free push converged 89/100 (89%) in real VMEC++; **both staged approaches converged 0/20 and 0/9 (0%)** — not "less feasible," no real equilibrium at all — despite a new ensemble-disagreement trust gate (`--trust-gate-multiplier`: candidate std vs. the ensemble's own real-in-distribution-data baseline std, computed fresh each run) rejecting ~80% of each staged run's naive "surrogate-feasible" candidates first. **The trust gate helps but is not sufficient alone** — it catches members actively disagreeing, not all three members being confidently, consistently wrong together (a shared blind spot), which is what the staged survivors turned out to be. Leading hypothesis, not yet confirmed: this is a **total optimization budget** effect (200-360 outer iterations for staged vs. 40 for free push) rather than a staging-strategy problem specifically — any approach spending this many gradient steps against a frozen surrogate may eventually find and exploit a shared blind spot regardless of how the steps are organized. Isolating control (run free push for the same 200-360 total iterations, no staging) queued, not yet run.
- `generate_candidates.py` gained `--qi-schedule` (continuation/homotopy on one constraint's bound), `--sequential-constraints` (grow the active constraint set one at a time instead — hardest constraint, i.e. `qi`, first), and `--trust-gate-multiplier` (hard ensemble-disagreement gate baselined against real training data, distinct from the pre-existing soft `--trust-weight` loss penalty) — all three composable.
- **Open question, not yet resolved**: given the total-optimization-budget framing above, whether to keep tuning the ALM approach (cap total steps, lean on the curriculum real-data retrain loop, or add periodic real-VMEC spot-checks mid-search as a stronger trust signal than ensemble disagreement alone) vs. reframing the whole P2/P3 push as an RL problem (a policy trained against the same frozen surrogate would face the identical frozen-proxy-exploitation vulnerability unless it also gets one of those same groundings — so RL is not obviously a fix for this specific failure mode, though a trained, reusable conditioned policy would be a different, independently useful capability from "solve this one instance").
- **Grounded-walk post-vacation continuation (2026-09-11/12), P3, nfp=2 and nfp=4**: resumed the two best vacation-sweep lineages as true continuations (existing z/rho/y state, not fresh anchors) — `p4_halfsiren_v1` (nfp=4, 1 known real qi-pass) and `p2_halfsiren_v1_gpu1_seed1` (nfp=2, best near-miss: qi/vacuum_well/flux_compression all pass, 3/5 constraints). Confirmed via retrain-cycle-vs-row-count cross-reference that both lanes' active scorers are now trained on all known qi-passing/near-miss real rows found so far — no leakage concern, the search isn't blind to its own best finds.
- **A/B test: proximity-biased anchoring + per-fiber death/respawn vs. the original eternal-fiber/random-anchor algorithm — negative result.** Built `grounded_walk_step_v2.py` (anchors drawn from the real pool's closest-to-feasible shortlist by real constraint violation, not uniform random; each fiber tracks its own stall counter and gets killed/respawned after 40 stalled rounds — half as a jiggled clone of the current best fiber, half as a fresh proximity-biased draw) and ran it head-to-head against the plain `p2_halfsiren_v1_gpu1_seed1` control, same nfp/constraints/scorer, colocated on the same GPU. Killed after 183 rounds / 9 retrains as a clear negative: accept rate collapsed to and stayed at 3% (1/30) for 15 straight rounds (vs. the control's stable 87-97% at a comparable early round count), best-ever real violation got *worse* over the run (0.26 → 0.38, population mean 2.3 → 9.7) rather than improving, and its real pool's 4/5-constraint hit rate (19/1,805 = 1.05%) came in worse than both the nfp=4 control (177/11,030 = 1.6%) and well below the nfp=2 control (647/10,410 = 6.2%). Read: constantly killing and reseeding fibers into a proximity-biased region the current surrogate can't reliably validate yet causes thrashing (high ALM-rejection rate) rather than concentrating search productively — the mechanism churned instead of converging. Standing conclusion: **for this search, an eternal fiber population with uniform-random real-anchor initialization outperforms aggressive proximity-biased respawn** — breadth-via-restart is not obviously better than just letting an established fiber keep taking small steps.
- **Post-vacation continuation review (2026-09-12): best real lineage hasn't actually improved despite ~250 more rounds.** `p2_halfsiren_v1_gpu1_seed1`'s best candidate is still row 4126 (qi/vacuum_well/flux_compression pass; edge_rotational_transform is close, off by only 0.021; edge_magnetic_mirror_ratio is NOT close, running ~0.28-0.31 over the 0.25 limit — the real remaining wall). Only 3 of 10,410 real pool rows pass `qi` at all, and only 2 of those also pass vacuum_well+flux_compression — that set hasn't grown. What DID grow (647 rows at 4/5 constraints) turned out to be a different, easier basin (mirror+rotational-transform+vacuum_well+flux_compression satisfiable together, none of them passing qi) — real breadth, but in the wrong direction for closing the last gap. `p4_halfsiren_v1` (nfp=4) is in worse shape (its one qi-passer doesn't even satisfy vacuum_well or flux_compression). Both lanes' budgets were extended (MAX_RETRAINS 20→40, MAX_ROUNDS 2000→3000, true continuations from existing z/rho/y) rather than let them hit their original caps and go idle.
- **v3, live: quality-diversity/novelty bonus, testing "same distance from ideal but a different direction still has value."** Direct response to the hypothesis that all 30 fibers optimizing the identical ALM objective from different starts tend to climb the same ridge rather than fan out across the constraints actually blocking full feasibility (mirror_ratio, edge_rotational_transform) — which would explain why the mirror_ratio gap hasn't moved despite hundreds of rounds. `grounded_walk_step_v3.py` adds (1) a small novelty bonus to each fiber's ALM loss rewarding distance, in normalized (mirror_ratio, |edge_rotational_transform|) space, from the nearest already-known-good real point (pool rows passing ≥3/5 constraints, `--archive-min-pass`) — weighted small (`--novelty-weight 0.05`) so ALM feasibility pressure still dominates; fibers stay eternal (no death/respawn — that's the part v2 showed thrashes), only the loss is perturbed; and (2) direct per-round logging of how many cells of a coarse grid over that same space are occupied (`coverage_bins_occupied` in `round_log.jsonl`) — a real, direct "how much of the space have we explored" metric, logged regardless of whether the bonus helps. Archive pre-seeded from `p2_halfsiren_v1_gpu1_seed1`'s existing real pool (copied into the new state dir before first launch) so novelty is meaningful from round 1 instead of needing its own rounds to build one up; anchor initialization itself is still a fresh independent random draw (`seed 5`), not warm-started. Launched 2026-09-12, replacing the `seed4` plain-recipe duplicate that had briefly occupied this slot (killed after <1hr, no real signal collected — a pure breadth duplicate was a worse use of the slot than testing this new hypothesis). Too early for a read; watch `coverage_bins_occupied` trend and whether the mirror_ratio gap on its best real candidate actually closes vs. the `seed1` control over a comparable number of rounds.
- **v3 after 61 rounds/1 retrain: coverage hypothesis not supported so far, and a second lane independently confirms the qi-vs-mirror_ratio tension is structural, not a coverage gap.** `coverage_bins_occupied` stayed at exactly 30/225 for all 61 rounds while the archive (≥3/5-pass real rows) grew 3,545→3,567 and the pool gained 1,510 new real rows — every new archive-worthy point landed in an already-occupied cell, none opened new territory on the (mirror_ratio, |ι|) grid this run tracked. Process health remains fine (accept rate 63%→83%, no thrashing, unlike v2) and it's still only 1 retrain cycle, so this isn't final, but the one metric built specifically to test the diversity hypothesis hasn't moved yet. Separately, `p4_halfsiren_v1` (nfp=4, independent lineage) found its own new qi-passing row (908: qi 0.00028, mr 0.484, rt 0.232) — worse mr than the 0.25 target but notably better than the nfp=2 lineage's 0.53-0.56 cluster, yet still fails vacuum_well and flux_compression. Across two independent nfp settings and four lanes, **every qi-passing real point found anywhere in this project so far has a distinctly worse mirror_ratio than the pool's general population** (which is ~35% mr-passing overall) — the qi-vs-mirror_ratio tension looks like a real local property of the qi-passing region, not a search-coverage artifact, though the nfp=4 point being closer to the mr threshold than any nfp=2 point is the first hint it might be loosenable rather than fixed.
- **v3's coverage metric replaced: a 2D axis-aligned occupancy grid is the wrong shape of instrument.** The original `coverage_bins_occupied` metric only looked at 2 of 5 constraints (an arbitrary mirror_ratio × |ι| projection), used fixed bins with no distance/connectivity notion, and couldn't distinguish "the known-good region got denser" from "a second, disconnected region appeared." Replaced with real point-cloud topology, computed each round over the full 5-constraint (std-normalized) archive: a k-NN graph's connected-component count + largest-component fraction (is the known-good set one blob or several separate pieces), plus mean/median nearest-neighbor distance as a continuous, bin-free dispersion measure (`grounded_walk_step_v3.py`, `--topology-knn`, default k=5; `round_log.jsonl` gained `archive_n_components`, `archive_largest_component_frac`, `archive_nn_dist_mean`, `archive_nn_dist_median`, replacing `coverage_bins_occupied`). Confirmed on the live data before deploying: v3's 3,569-point archive forms ~7-9 connected components (one giant blob at 97% + several 7-42-point satellites), and critically, **all of the archive-qualifying points v3 has found on its own since launch landed in the same giant blob** — none created or joined a satellite component. This is a dimension-honest, connectivity-aware version of the same negative read the flat 2D grid gave, not an artifact of that grid's crude binning. Note this diagnostic is still short of real persistent homology (Betti-1 loops specifically would catch a "surrounded but unexplored pocket" that plain connectivity can't) — flagged as a follow-up if the connectivity read stays ambiguous, not done yet (would need `ripser` added to the image). The novelty bonus itself (the actual training-loss term) is unchanged — still the 2D mirror_ratio/|ι| descriptor; swapping it for graph-geodesic distance over the known-good archive is queued as a further step, contingent on this diagnostic actually justifying it.
- **v3 retired 2026-09-13, confirmed negative on its own instrumentation; replaced with v4, which directly attacks the qi-vs-mirror_ratio correlation instead of generic diversity.** After 217 rounds/13 retrains, v3's own topology metric (connected components + NN dispersion over the full 5-constraint archive, added specifically to test this) showed its known-good archive MORE consolidated into a single blob (3 components, 99.7% largest) than the plain control's (7 components, 99.1% largest) — the opposite of what a working diversity mechanism should produce. Two independent metrics (the earlier 2D coverage grid and this real topology read) now agree: the novelty bonus never demonstrated it opens new territory. Standing conclusion: neither v2's proximity-bias nor v3's generic novelty bonus touched the actual mirror_ratio axis specifically — killed and replaced with `grounded_walk_step_v4.py`, which does. v4 anchors fibers ONLY at the project's 3 known qi-passing real points (`--anchor-x-file`, `--anchor-jitter` for small nearby clusters instead of exact duplicates) and directly minimizes `edge_magnetic_mirror_ratio` (`--minimize`, already supported) with ONLY `qi` enforced as a constraint — deliberately isolating the two-way question before chasing all 5 constraints together. A real-VMEC pilot (15 fibers) before wiring this into the queue already shows the tension cleanly: round 1 dropped mirror_ratio from ~0.53–0.56 to 0.37–0.51 across all 15 fibers, but qi blew up 6–13x past its threshold in every one; as the ALM multiplier pulled qi back over the next several rounds (best_real_violation min: 0.21 → 0.13 → 0.033 by round 5), the fibers recovering the most qi margin gave back the most mirror_ratio gain — the 5 real rows closest to qi-feasible by round 5 all sit at mirror_ratio 0.57–0.63, *worse* than the original 0.53–0.56 anchors, not better. Real, oracle-confirmed evidence of a local Pareto trade-off, not a search-coverage artifact. Launched as the permanent `p2_v4_correlation_gpu1` queue slot (continuing from the pilot's already-collected real rows, not restarting); the open question this full run is meant to answer is whether continued ALM pressure ever finds a point materially better on this trade-off curve (qi feasible AND mirror_ratio meaningfully below 0.53) or just oscillates along the same curve indefinitely — the latter would be a strong, specific, falsified-by-data answer to "is this a hard wall."
- **v4 (nfp=2) finished, 12 rounds: a real, quantified local Pareto wall, not a coverage gap.** The driver hit its own success condition and stopped (qi was the only enforced constraint) after finding a real point with qi=0.000274 (comfortably under the 0.0003162 threshold) — but that point's mirror_ratio is 0.689, the worst value recorded anywhere in this project, well past even the original 0.53–0.56 anchors. Across all 179 real points this run explored, qi and mirror_ratio correlate at **r=-0.95** — a clean, near-linear local trade-off curve (mr running ~0.37 at the worst-qi end up to ~0.69 at the best-qi end). Nothing found beat the original 3 anchors on both axes simultaneously; 12 rounds of real ALM pressure just traced back and forth along one tight curve. Read as a genuine local Pareto wall specific to this nfp=2 basin.
- **Follow-up launched same day: is the wall basin-specific or universal?** The nfp=4 lineage's lone qi-passer (row 908, mirror_ratio 0.484) is the only known qi-passing point anywhere with a meaningfully better mirror_ratio than the nfp=2 cluster — the one hint the correlation might loosen elsewhere. Re-ran the identical single-anchor, single-constraint free-push (`grounded_walk_step_v4.py`, `--nfp 4`, same recipe) from that one point, now running as `p2_v4b_correlation_nfp4_gpu1` in the same queue slot (queue file keeps both entries in sequence, so the nfp=2 result's provenance stays on record). Framing going forward, per direct discussion: treat discovered Pareto walls as informative boundaries/edges of the feasible region to map systematically (which constraint pairs correlate strongly and where), not just obstacles to push through one at a time.
- **Third basin added same day: nfp=3, the most promising one yet, as a genuine 4th concurrent lane (`gpu1v3`).** nfp=3 has no qi-passing real point in its 15,561 real rows, but its closest miss (qi=0.00034, only ~7% over threshold) sits at mirror_ratio 0.387 -- meaningfully better than the nfp=2 basin (0.53-0.56) or the nfp=4 anchor (0.48) -- and the whole-pool qi-vs-mirror_ratio correlation is a much weaker -0.53 (vs. -0.95 traced along the nfp=2 ALM trajectory). Anchored at the 3 best near-miss real points, same exact recipe as the other two v4 runs (minimize mirror_ratio, hold qi<=0.0003162 as the sole constraint) for a clean comparison. **First attempt had a real bug, caught immediately**: initially tried the mirror-image framing (minimize qi directly, constrain mirror_ratio<=0.5) -- but 0.5 was already trivially satisfied at all 3 anchors, so the driver's "success" trigger (all enforced constraints satisfied) fired after a single round without qi or the objective ever being meaningfully tested. Reset the state dir and relaunched with the corrected, comparable recipe; confirmed round 1 now shows real objective pressure (13/15 fibers engaged, best_real_violation starting at a genuine 0.17, not an instant false success). `vega_queue_runner.sh` gained a true 4th lane (`gpu1v3`/`queue_gpu1_v3.txt`) rather than sequencing this behind the nfp=4 run, since each job is small (15 fibers) and GPU1 has headroom (~15GB of 32GB across all three colocated jobs now).
- **nfp=3 finished: third confirming basin, the promising whole-pool signal did not survive direct ALM pressure.** 15 rounds to real SUCCESS — qi=0.000235 (comfortably clears 0.0003162) but at mirror_ratio=0.672, no better than the other two basins and right in their same 0.67-0.69 range. Across the 221 real points explored, qi-vs-mirror_ratio correlation r=-0.87, close to nfp=2's -0.95. Taken with nfp=2 (r=-0.95, mr 0.69) and nfp=4 (r in -0.76 to -0.80 as it progressed, no qi-pass yet), **three independent basins now show the same strong anticorrelation and every qi-feasible point anywhere in the project (nfp=2/3/4) lands at mirror_ratio 0.48-0.69** — looking increasingly like a structural property of this design family, not a local search-coverage gap in any one basin. A global scan across every real_pool_Y.npy in the project (all lanes, all nfp, including an nfp=5 lane not otherwise tracked) confirms nothing anywhere has ever broken this: best mirror_ratio among all qi-feasible real points project-wide is still 0.4845 (the original nfp=4 anchor).
- **NAE (near-axis-expansion) construction added as a genuinely different search direction, per direct user request to test whether the wall is a search-topology artifact vs. a real constraint.** Everything tried so far (v2/v3/v4) moves *continuously* from a real anchor via VAE-latent gradient steps — it can trace whatever local Pareto curve it's already on but can never discover a disconnected region of coefficient space. `constellaration.initial_guess.generate_nae()` (part of the official constellaration package, used in its own `data_generation/vmec_optimization.py`, never called by this project before now) instead *constructs* a boundary analytically via near-axis expansion (Goodman et al. 2023) that is QI-by-construction to first order, with `mirror_ratio` as a literal input dial rather than something read off after an optimization. Confirmed the representation is exactly compatible, not merely convertible: `SurfaceRZFourier.r_cos`/`z_sin` (shape (5,9), m=0..4 × n=-4..4) IS this project's own `r_cos`/`z_sin` layout (`scripts/preprocess.py`'s flatten convention, `physics_bundle.py`'s Fourier-convention note) — no resampling or refit, a genuine 1:1, verified directly in `scripts/nae_pilot.py`'s `surface_to_row()`.
- **NAE pilot (`scripts/nae_pilot.py`), 48 configs (nfp 2-5, mirror_ratio target 0.15-0.30, aspect_ratio 6-10), real VMEC++ validated, no surrogate**: 37 constructed OK (11 failed inside `generate_nae`'s internal root-find, all at the more extreme nfp=4/5 × low-mirror-ratio combos — `f(a) and f(b) must have different signs`), 19 converged. **The qi-vs-mirror_ratio correlation flips sign here: r=+0.70**, the opposite of every gradient-search basin — real confirmation this construction method lands in a qualitatively different region of coefficient space, not just a noisier resample of the same basin. But it starts further from feasible overall: best qi found is only 0.0095 (~30x over threshold, vs. our searches' 0.0002-0.0004), and NAE seeds also fail two constraints the gradient searches were never fighting — vacuum_well is negative everywhere (need >=0, worst -0.19) and flux_compression is consistently >1.0 (need <=0.9) — `generate_nae` controls QI/iota/elongation directly but has no dial for either. 0/19 satisfy all 5 P3 constraints on their own; this was never expected to be a finished answer, just a differently-seeded starting point.
- **Launched as a 5th concurrent lane, `p3_v4d_nae_seed_gpu1`**: the best composite NAE seed (nfp=2, aspect_ratio=6, mirror_ratio_target=0.25 → real oracle qi=0.0095, mr=0.347, vacuum_well=-0.185, flux_compression=1.21) converted losslessly to a `--anchor-x-file` and pushed with `grounded_walk_step_v4.py`, but unlike every basin so far — which only had qi open — this seed has 3 of 5 constraints open, so this run enforces the FULL P3 constraint set and maximizes the real P3 objective (`minimum_normalized_magnetic_gradient_scale_length`), not a single-constraint free-push. First round already shows real, substantial movement (best_real_violation min: clamped 10.0 → 0.68 in round 0→1, 15/15 fibers converged and accepted) — too early to read the eventual mirror_ratio outcome, this run has more ground to cover than the earlier single-constraint pushes did. Added to `queue_gpu1_v3.txt` as its second entry (same lane, `gpu1v3`, reuses the existing 4th-lane infrastructure — no `vega_queue_runner.sh` changes needed since appending to an exhausted queue file just advances its index on the next cron tick).
- **NAE-seeded run (`p3_v4d_nae_seed_gpu1`) at round 88/1286 real points: the other 4 constraints get largely solved, but the wall reasserts itself on qi specifically.** mirror_ratio, vacuum_well, and flux_compression all individually reach comfortably inside their P3 thresholds somewhere in the pool (mr down to 0.135, vw up to +0.034, fc down to 0.68 — none of the gradient-only basins ever got mirror_ratio anywhere near 0.25), but qi stalls at ~0.0020 (barely moved from ~0.0021 over 88 rounds), still ~6x over threshold, and 0 points are full-P3-feasible. At the pool's own best-qi points specifically, mirror_ratio sits at 0.336-0.391 — clearly better than every gradient basin's 0.48-0.69, but the qi-vs-mirror_ratio correlation across the whole pool is back to **r=-0.73**, same sign as every other basin. Read: ALM pressure dragged this qualitatively different (NAE-constructed) starting point back onto the same underlying wall, just re-centered at a better mirror_ratio — a 4th independent confirmation the wall is structural, not a search-coverage artifact of any one starting basin, but not the "genuinely disconnected, wall-free region" outcome hoped for either.
- **Two new, genuinely different attacks launched same day (2026-09-14), per direct user request** ("attack qi directly" + "use the generative models to probe/jump past the wall"):
  1. **`p3_v4e_qi_attack_gpu0`, a new 6th lane**: anchored at the NAE-seeded run's own 5 best-qi survivors (qi 0.00199-0.00217, mr 0.370-0.387 — the tightest cluster), directly minimizes qi while holding mirror_ratio<=0.4 (loose, not required to hold at its current best) plus vacuum_well/flux_compression/iota as constraints. Tests whether qi can be pushed down an order of magnitude from this already-better-mirror_ratio region without sliding back toward 0.48-0.69. First launch attempt used 20 anchors with 15 fibers and crashed immediately (`grounded_walk_step_v4.py` requires `--n-fibers` to be a multiple of the anchor count) — fixed by trimming to the best 5 anchors (15 divides evenly), relaunched clean, round 1 confirmed healthy (15/15 accepted). New `gpu0v2` lane in `vega_queue_runner.sh` (GPU0 had full headroom, ~5.5GB of 32GB in use).
  2. **Generative-model wall probe (`scripts/nae_generative_wall_probe.py`)**: a third kind of "jump," distinct from both NAE's closed-form construction and ALM's continuous local search — directly *asking* the project's three existing target-conditioned generative models (cVAE/diffusion/GAN, `train_cvae.py`/`train_diffusion.py`/`train_gan.py`) for a design whose full 11-target vector already sits on the far side of the wall (qi=1.5e-4, mirror_ratio=0.18, vacuum_well=0.05, flux_compression=0.6, iota=0.3·nfp jointly, all within the real dataset's observed range — not extrapolating), oracle-validated for real. First retrained all three on the richest data available: `scripts/merge_all_real_pools.py` combined the base archive with every grounded-walk lane's accumulated real pool (18 lanes, +94,984 rows → 521,761 total train rows, `output/splits/all_grounded_walk_v1`) so the models have seen dense real sampling right up against the wall from many angles, not just the original archive. All three (`cvae_targets_allgw_v1`, `diffusion_targets_allgw_v1`, `gan_targets_allgw_v1`) trained concurrently on GPU1. Hit two container-plumbing bugs before it actually ran: `oracle-x86` has no torch (can't load the generative checkpoints), and re-invoking `python3` against `oracle-x86`'s own `entrypoint: ["python3"]` tried to open a literal `/work/python3` file; fixed by running it in the `train` service instead, which (per `Dockerfile.train`) has both torch AND vmecpp/constellaration installed. **Result: clean negative.** 480 real-oracle checks — cVAE 22/160 converged (14%), best qi 0.0058 (~18x over threshold); diffusion 7/160 (4%), best qi 0.011; GAN 0/160 converged at all. 0 across all three ever got near qi-feasible, let alone jointly P3-feasible. Read: asking a model to conditionally-generate a point where real qi-feasible examples barely exist near the requested mirror_ratio is mostly out-of-distribution for it — pattern-matching from ~522k real points didn't produce a shortcut past the wall, at least not from a single direct "give me one at this exact target" request (a steerability-style incremental nudge from a real anchor wasn't tried here and remains a possible follow-up).
- **`p3_v4e_qi_attack_gpu0` corrected after a real bug, then showed genuine two-axis progress.** First launch (recipe above) repeated the *exact* "trivial success" mistake first caught on nfp=3: left qi unconstrained, so the loose constraints (mr<=0.4, vw>=0, fc<=0.9, iota>=0.25) were already satisfied by the anchors, and the driver declared SUCCESS after round 1 with qi=0.00289 — no real pressure, no real progress. Corrected to match every other basin's recipe: minimize `edge_magnetic_mirror_ratio`, constrain `qi<=0.0003162` for real (the anchors miss it by ~6x). Relaunched clean. By round 17: best real point qi=0.0010, mr=0.435 — **qi down 2x from the NAE-seed anchors while holding mirror_ratio well under the 0.48-0.69 gradient-basin range** (though above the 0.37-0.39 it started from) — the first time any basin has moved meaningfully on both axes at once rather than trading one for the other.
- **Stall audit across all 6 lanes, 2026-09-14, per direct user request ("make sure they're all still useful, or get rid of the ones that aren't").** The driver's own printed/self-tracked "stall" bookkeeping (`stall_state.json`'s `rounds_since_improvement`) turned out to be an unreliable signal — it kept reporting near-zero rounds-since-improvement on lanes that had, by the metric that actually matters (the worst-violated of the 5 real P3 constraints among any point in the pool, computed directly from `real_pool_Y.npy`, not read off driver-log text), been completely flat for hundreds of rounds. Likely tracking a softer internal signal (e.g. training loss) that kept moving even once the real constraint wall stopped yielding. Checked all 6 directly:
  - **`p4_halfsiren_v1` (gpu0, the main nfp=4 hunt): STALLED.** Worst-violation frozen since ~50% through its 19,233-row real pool (~row 9,616), still running at round 910 with zero further movement since. **Retired** — killed the driver + its retrain container, wrote a `_FAILED` marker so the watchdog won't auto-restart it, documented in `queue_gpu0.txt`. GPU0 is now fully free.
  - **`p2_halfsiren_v1_gpu1_seed1` (gpu1, the main nfp=2 hunt): STALLED.** Worst-violation frozen since ~30% through its 17,200-row real pool, 813+ rounds with zero further progress. **Retired**, same treatment, documented in `queue_gpu1.txt`.
  - **`p2_v4b_correlation_nfp4_gpu1` (gpu1v2): STALLED, and already answered its own question.** Worst-violation flat since ~25% through its 1,617-row pool; the question it existed to test (does the nfp=4 basin ever find even one qi-passing point?) had already been answered — no, 0/1,617 — and three other basins (nfp=2, nfp=3, NAE-seed) have since confirmed the same structural wall more informatively. **Retired**, documented in `queue_gpu1_v2.txt`.
  - **`p3_v4d_nae_seed_gpu1` (gpu1v3): genuinely still working, kept running.** Violation trend 19.5→7.7→5.6→5.3 through 90% of its run, only flattening in the last 10% — real if slowing progress, not a stall yet.
  - **`p3_v4e_qi_attack_gpu0` (gpu0v2): kept running, currently the most promising lane** — see the qi-attack progress note above. Too young (round 50) to call any recent flatness a stall.
  - Net effect: down from 5 active lanes to 2, freeing GPU0 entirely and GPU1's base allocation (its NAE-seed lane still runs colocated) — no replacement queued yet for the freed capacity, pending direction on what to run next.
- **Freed compute redeployed same day, per direct user question ("highest value use of that compute?") rather than just adding more fibers to the existing qi-attack lane.** Mined the original NAE pilot sweep (`output/nae_pilot/results.jsonl`, still only ever used once — the single lowest-qi seed) more thoroughly: re-sorting its 19 converged rows by *measured* mirror_ratio instead of qi shows the `mirror_ratio_target=0.15` configs land far closer to the true P3 wall than the `target=0.25` seed already in use (measured mr=0.347) — nfp=2/aspect_ratio=8/target=0.15 measures at **mr=0.258**, closer to the 0.25 threshold than anything found anywhere in this project by gradient search (0.48-0.69) or the target=0.25 NAE seed's own ALM push (0.347→0.435 so far). Mechanistic reason, not a fluke: `generate_nae`'s `mirror_ratio` argument is a first-order analytic target, and the full VMEC++ equilibrium's actually-realized mr systematically overshoots it — dialing the request lower than the true threshold compensates for that gap. qi is worse at these seeds (0.019-0.030 vs 0.0095), but qi is exactly the axis the qi-attack lane already knows how to push; landing this close to the mirror_ratio wall in the first place was the missing piece. Confirmed `constellaration`'s NAE construction has no exposed expansion-order parameter (checked `near_axis_configuration.generate`'s and `generate_nae`'s signatures directly) — a genuine higher-order-NAE idea isn't available without new upstream development, so not pursued this pass. Launched 3 new lanes from 3 diverse under-used seeds (same corrected minimize-mirror_ratio/constrain-qi recipe as `p3_v4e_qi_attack_gpu0`): `p3_v4f_nae2_nfp2ar8_gpu0` (mr=0.258 seed) and `p3_v4g_nae2_nfp2ar10_gpu0` (mr=0.279 seed, aspect_ratio=10) on the now-free GPU0, plus `p3_v4h_nae2_nfp4ar10_gpu1` (mr=0.341 seed, nfp=4, and the only NAE seed anywhere that already satisfies flux_compression on its own, 0.897) colocated on GPU1. All 3 confirmed launched clean (round 0 shows real ALM pressure, `best_real_violation min=10.0000`, not another trivial-success false-positive). Now 5 active lanes total across both GPUs.

- **Status check at round 65-146 across all 5 lanes (same day)**: none stalled. `v4g` (mr=0.279 seed) hit a new project-best measured mirror_ratio of **0.263** and `v4h` (mr=0.341 seed) hit a new project-best qi of **0.00035** (right at the 0.0003162 threshold) — not jointly feasible yet (still trading off, per-lane qi-vs-mr correlation over the last 400 real rows: v4d -0.67, v4e -0.53, v4f -0.31, v4g -0.79, v4h -0.38), but the wall is being approached from both sides simultaneously for the first time.

- **Literature review + two follow-up experiments, requested directly ("is our train/push methodology strong? other paths? kick off a lit review").** Checked recent arXiv (2206.08417, 2409.20328, 2306.17506, 2506.22166, 2608.16938) for anything structurally different from local ALM search. Two ideas were concrete enough to test same-day:

  **(A) Direct QI construction via a stricter local QI-consistency order.** Confirmed by reading source directly: `constellaration.mhd.near_axis_configuration.near_axis_configuration_to_pyqic` hardcodes `qic.Qic(..., order="r1", ...)` — there is no true 2nd-order-in-r (r2) NAE construction exposed anywhere in this dependency chain, closing off Rodriguez et al.'s literal 2nd-order method without new upstream code. What *is* exposed is `qic.Qic.min_geo_qi_consistency`'s own `order` arg, which is a different knob — how many derivatives of the local QI-consistency residual are also driven to zero, not an expansion-order parameter. Patched `near_axis_configuration.generate`'s hardcoded `order=1` to `order=2` (source-string patch + exec, see `scripts/nae_order2_consistency_sweep.py`) and reran a 45-config sweep (nfp∈{2,3,4} × aspect_ratio∈{6,8,10} × mirror_ratio_target∈{0.10,0.12,0.15,0.18,0.20}, same real-VMEC-validation path as the original `nae_pilot.py`). Result: 34/45 converged, 0 satisfy all 5 P3 constraints (same as order=1). Best mirror_ratio **0.2452** (nfp=3, ar=10, target=0.10) — a new project-best, edging past order=1's 0.2578 — but at the cost of **iota collapsing to 0.042** (vs order=1's comparable-seed 0.41, an order of magnitude worse on the C1 constraint) and no improvement to flux_compression. Read honestly: this reads as the optimizer settling into a different, not-better, local optimum of the same weighted objective (elongation/iota barrier terms unchanged, QI-residual term reweighted) rather than a genuine physics improvement — the marginal mirror_ratio gain is not worth the much bigger iota hole it would leave for ALM to climb out of. **Not turned into a new anchor/lane.** Open follow-up if revisited: rerun with the iota barrier weight increased specifically for the order=2 objective.

  **(B) Domain-adaptive latent generative probe**, following arXiv:2608.16938's explanation for why our first generative attempt (`nae_generative_wall_probe.py`, 0/480 qi-feasible, 29/480 even converged) likely failed: raw 90-dim Fourier-coefficient conditioning doesn't capture the nonlinear geometric constraints that make boundaries valid, and a single model trained once on the general population never gets pushed toward the wall specifically. Two-stage retry: (1) `scripts/train_vae_physical.py` — a VAE over the same 90 coefficients, but with an added *physical-space* (R/Z collocation-point) reconstruction loss, computed exactly (not approximated) since R/Z are linear in the coefficients for any fixed (theta,phi) grid at a given nfp — 5 fixed basis matrices, one per nfp value 1-5. Trained cleanly (150 epochs, `recon 4.58 kl 91.3 phys 0.00068`). (2) `scripts/train_latent_diffusion.py` — a DDPM operating in this VAE's 32-dim latent space rather than raw coefficient space, pretrained on the full 521,761-row merged pool (150 epochs, `loss 0.147`), then fine-tuned on a 500-row "HL set" (the lowest-worst-constraint-violation real rows pooled across all 5 active P3 lanes, `output/hl_nearwall_{X,Y}.npy`) with 30% replay from the general pool (150 epochs, `loss 0.258`), per the paper's own recipe. Final real-oracle validation (`scripts/latent_diffusion_wall_probe.py`, same beyond-wall targets/nfps as the original 0/480 baseline for direct comparability): **0/160 converged — worse than the baseline, not better** (baseline at least got 29/480 through VMEC++). Root-caused directly, not just reported as a bare number: sampled the fine-tuned model's own latents and decoded them — standardized latent samples reach `|z|`≈2031 (should be O(1-5) for a healthy DDPM posterior) and decode to raw boundary coefficients as large as 28.5, versus a real coefficient range of roughly ±1 (`coeff_mean`/`coeff_std` from the VAE checkpoint). The fine-tune (500 rows, lr=3e-4, 150 epochs) diverged the denoiser's reverse process when conditioned on the far-out-of-fine-tune-distribution beyond-wall target — VMEC++ can't even parse the resulting boundaries as valid geometry, let alone evaluate them, which is exactly why convergence went to zero rather than staying at some infeasible-but-valid rate. **Concluded negative: the domain-adaptive recipe as implemented here failed harder than the naive baseline it was meant to fix.** If revisited: lower the fine-tune LR substantially and/or clip sampled latents to the training-set range before decoding, and check whether the 500-row HL set is simply too small/too far from the beyond-wall target for this size of model to fine-tune stably.

- **Side-lane finding worth flagging, not a breakthrough**: `grounded_walk_p3_v4c_correlation_gpu1` (the earlier "does mirror_ratio trade against qi from a qi-passing anchor" probe, `grounded_walk_step_v4.py`, deliberately enforcing ONLY the qi constraint — see the script's own docstring) hit its own success criterion at round 15 (`qi=0.000235`, feasible) and halted itself. This is **not** a P3-feasible point — `edge_magnetic_mirror_ratio=0.672` and `vacuum_well=-0.036` both badly fail their real thresholds, and only 1/221 real rows in this lane's pool are even qi-feasible. Read correctly, this is the answer the docstring said to watch for: mirror_ratio got *worse* (0.672) than the qi-passing anchors it started from (0.48-0.56), i.e. pushing away from the anchor along directions that keep qi feasible pushes mirror_ratio the wrong way — reinforcing the hard Pareto wall reading rather than escaping it. Not re-armed with the other 3 constraints per the docstring's own stated follow-up condition, since that condition ("materially better mirror_ratio AND qi feasible") wasn't met.

- **Status check at round 65→911-2013 across the 5 still-active P3 lanes (2 weeks later)**: wall still holds, still 0 P3-feasible anywhere. `v4h` qi crept to a new best **0.000353** (from 0.00035, essentially flat) and `v4g` mirror_ratio held at its prior best **0.2634** — both still just outside their respective thresholds (0.0003162, 0.25). Per-lane qi-vs-mirror_ratio correlation over each lane's last 400 real rows (v4d -0.67, v4e -0.29, v4f -0.31, v4g -0.79, v4h -0.38) is confounded across lanes by differing distance-to-wall and range restriction — a corrected read, pooling all 5 lanes' real data (7,432 rows) and binning by `worst_violation` (distance to the P3 boundary) instead, shows the tradeoff is actually **strongest right at the wall** (worst∈[1,2): r=-0.575; [2,3): r=-0.478) and weakens/gets noisy further out ([3,5): r=+0.129; [5,10): r=-0.299; [10,20): r=-0.164; [20,50): r=-0.041; 50+: r=+0.193) — v4e's weak per-lane -0.29 is an artifact of its window straddling several of these bins (including the sign-flipped one), not evidence of a softer tradeoff near a solution. No lane has broken the tradeoff; if anything this sharpens the case that it's real and gets more binding as you approach P3-feasibility, not less. Both literature-driven experiments (A and B above) are now concluded negative; no new lane has been spun up from either.

- **Direct user question: is P3 even solvable, or could this be a hard wall the benchmark itself never actually closed?** Checked, not assumed. Fetched the actual paper (arXiv:2506.19583, NeurIPS 2025) and the actual `constellaration` package (already installed in `oracle-x86`): its own reference baseline, **"ALM-NGOpt"** (Augmented Lagrangian wrapped around Nevergrad's gradient-free `NGOpt` meta-optimizer, evaluated against real VMEC++ every iteration — no learned surrogate anywhere), reports Table 5 solutions for **4/4 attempted P3 instances** (aspect_ratio fixed at 6/8/10/12, one run each), normalized constraint violation as low as **0.0**. Confirmed `constellaration.problems.MHDStableQIStellarator` uses the exact same 5 constraints/thresholds this project targets. **So P3 is not impossible — it's been solved, just not yet by anything this project has tried.** The structural difference from every approach here so far: their method never routes a gradient through a frozen learned proxy. Every negative result logged above (staged-vs-free-push blind-spot exploitation, both wall-probe generative failures) has the same shape — a surrogate/generative model confidently wrong exactly where real data is thinnest, right at the boundary.

- **`scripts/ngopt_alm_p3.py`, launched same day**: direct reproduction of ALM-NGOpt — outer PHR augmented-Lagrangian loop (reusing `optimize.py`'s own `paper_feasibility_violation` for exact qi-log-transform/vacuum_well-divisor parity with the official benchmark code), inner loop a fresh `nevergrad.optimizers.registry["NGOpt"]` per outer iteration warm-started at the best real point so far, every candidate scored by a REAL low-fidelity VMEC++ call through the same `oracle.worker_fn`/`run_batch_with_timeout` harness every other script here uses (28 parallel workers). Seeded from the single best real point pooled across all lanes (nfp=2, aspect_ratio≈8.2, qi=0.000677, mr=0.534, worst_violation=1.14 — both qi and mirror_ratio tied at the wall). Both `nevergrad` and `desc` (a fast JAX-differentiable equilibrium solver, a real alternative worth trying later) turned out to already be installed in this project's own container, unused until now.
  - **Two real bugs caught and fixed before launch, not glossed over**: (1) `ng.p.Array` without explicit bounds silently ignores the per-dimension mutation sigma and falls back to a quasi-random opening batch — confirmed directly (0/8 smoke-test candidates converged, all VMEC "poorly-shaped boundary" failures); fixed with explicit `set_bounds`. (2) A direct sigma scan on the actual seed point found this near-wall real point sits in a **very narrow VMEC convergence basin** — sigma=0.005 broke all 8 test candidates, 0.002 broke 7/8, 0.001 converged 7/8, 0.0005 converged 8/8. A real, useful finding on its own: the near-wall points this project has found are themselves close to marginal/degenerate equilibria, not just close to the P3 constraint boundary — which may partly explain why gradient-based search near the wall has been rough (the true loss surface near real near-wall points may be far less smooth than a frozen surrogate believes). Set `--sigma0 0.0008` accordingly.
  - Launched: `docker compose run --rm train scripts/ngopt_alm_p3.py --tag ngopt_v1 --n-outer 200 --budget-per-outer 56 --n-workers 28`. First 7 real outer iterations: convergence rate through real VMEC++ held at 70-100% (39-56 of 56 per iteration), best_worst_violation dropped **1.14 → 0.956** — already past every one of the 5 retired lanes' final values, in 7 iterations rather than weeks. Too early to call a trend, but the direction and convergence-rate stability are both real signals, not a fluke first step. Numbers to follow.

- **`ngopt_v1` ran to completion, genuine stall, not success**: all 200 outer iterations, `best_worst_violation` flattened at **0.0917** for the last 33 iterations while `rho` exploded 16B→1.4T — the classic ALM signature of a local point the current search neighborhood can't escape, not a budget problem. No `ngopt_v1_success.json`, full P3 feasibility not reached. Root cause of the flat run found while trying to act on it further: `results.jsonl` never logged the candidate coefficient vector (`params`), only measured physics targets — so v1's 11,200 real-VMEC-labeled rows, including its exact stall point, can never be resumed from or reused downstream. A one-time, unrecoverable loss for v1 specifically; fixed going forward (see below).
- **Fixes added to `ngopt_alm_p3.py` and relaunched as `ngopt_v2`**: (1) per-row `params`/`nfp` now logged (`cand.value` with `oracle.ZERO_INDICES` zeroed) so future runs' full real data is reusable; (2) `<tag>_checkpoint.json` written every outer iteration (`x_best`, `nfp`, `lam`, `rho`, `best_worst`, `bound_mult`, `stall_count`), loadable via `--resume`; (3) adaptive stall-detection — track outer iterations since last improvement, and once `--stall-patience` (12) is exceeded, widen the search box (`bound_mult`, a multiple of `sigma0`) by `--stall-growth` (1.6x), capped at `--max-bound-mult` (60.0). Launched: `--tag ngopt_v2 --n-outer 250 --budget-per-outer 56 --n-workers 28 --timeout-seconds 45`.
- **`ngopt_v2` also stalled, at a worse value than v1 (0.0965 vs 0.0917)** — a real negative finding, not glossed over. The widening mechanism fired exactly as designed (`bound_mult` 10.0→16.0→25.6→41.0→60.0 across outer iterations 145/157/169/197), but `best_worst_violation` stayed completely flat at 0.0965 for the remaining ~50+ iterations even at 6x the original box width. **This rules out "search box too tight" as the actual cause of the stall** — points to a genuine local optimum in NGOpt's search dynamics for this seed, not something escapable by more local room alone.
- **`scripts/ngopt_to_pool.py` (new)**: converts an `ngopt_alm_p3.py` run's real-VMEC-labeled `results.jsonl` (post-fix, with `params`) into the project's standard 92-col `{X,Y}` pool schema, writing to a separate `output/bootstrap_seed_<tag>/` directory rather than merging into the master pool automatically (deliberate — broad, hard-to-reverse action on a pool many things depend on). Run on `ngopt_v2`: **13,640 converged (real "well" anchors), 360 rejected, from 14,000 total rows**; qi range 0.00063-0.0052, mirror_ratio range 0.264-0.543.
- **Cross-pollination test, per direct user request ("can we plug these into the bootstrapper... does this give us a different signal we can use constructively with our base approach")**: added `--well-extra-x` to `bootstrap_loop.py`, forwarding an external real-data X.npy as an additional `--extra-x` to every generation's `train_vae.py` retrain (on top of the lineage's own accumulating pool), following the same pattern `train_vae.py --extra-x` already used elsewhere. Launched a bounded 4-generation trial: `--tag ngopt_well_probe --well-extra-x output/bootstrap_seed_ngopt_v2_well/X.npy --generations 4 --seconds-per-generation 1800`. Gen 1 confirmed the well data folded in cleanly: 158,685 real + 13,640 extra = 172,325 rows into the VAE retrain.
- **New structural hypothesis for v1/v2's stall, found by re-reading `ngopt_alm_p3.py` closely per direct user request ("test whatever you feel we need to reliably get to valid P3 candidates")**: the script recreates a FRESH NGOpt optimizer every outer ALM iteration (budget=56, then discarded, recentered on a small box around x_best) with `mutable_sigma=False`. That means NGOpt's sub-optimizer never carries any internal model (CMA covariance/step-size adaptation, momentum) across the run — every outer step is architecturally closer to a small random-perturbation batch around x_best than genuine gradient-free search. This is a materially different design from what "ALM-NGOpt" means in the paper (one persistent optimizer, only the Lagrangian objective it's told changes between batches). Built `scripts/ngopt_alm_p3_persist.py`: same ALM lambda/rho update logic (unchanged, one-variable test), but ONE optimizer created for the whole run, `mutable_sigma=True` (nevergrad requires scalar sigma once mutable, so per-dim sigma freezing was dropped — ZERO_INDICES stay pinned via bounds regardless), fixed bounds for the whole run (sigma0*60, the same cap v2's widening eventually hit) instead of recentered/regrown per outer step. Smoke-tested clean (8/8 converged per batch, no crashes). Launched real comparative run at the same scale as v2: `--tag persist_v1 --n-outer 250 --budget-per-outer 56 --n-workers 28 --timeout-seconds 45`.
- **Result: hypothesis FAILED, decisively, in the opposite direction expected.** Head-to-head at identical outer/rho checkpoints (real VMEC++, 56/56 converged each iteration for both): outer 0 v2=1.109 vs persist=1.089 (comparable, as expected from the shared seed); outer 10 v2=0.867 vs persist=1.035; outer 20 v2=0.647 vs persist=1.031; outer 30 v2=**0.415** vs persist=**1.031 (already flat since outer 20)**. v2 improved 2.5x more over the same 30 iterations and the persistent-optimizer run had already stalled by outer 20 — killed early (`docker stop`) rather than run out the remaining 220 iterations proving the same point. **Root-caused, not just reported as a bare failure**: declaring the FULL 14,000-eval budget up front changes which sub-algorithm nevergrad's `NGOpt` registry actually selects, calibrated for long-horizon pacing against a *stationary* objective — but the ALM loss is deliberately non-stationary, changing every 56 evaluations as lambda/rho update. A long-horizon optimizer paced for 14k static evals is badly miscalibrated when the objective quietly shifts under it every outer step. The original recreate-per-outer design's real virtue, previously uncredited, is that declaring budget=56 to NGOpt every time keeps its algorithm selection/pacing matched to the actual eval-count-per-stationary-objective, at the cost of discarding state. **Refined next hypothesis, tested and ALSO FAILED the same way**: built `scripts/ngopt_alm_p3_persist_cma.py`, identical to `_persist.py` except using `CMA` directly instead of `NGOpt`'s meta-selector — CMA's population size/pacing is governed by dimension (~4+3ln(90)≈17), not declared total budget, so it should sidestep the budget-miscalibration theory above if that theory is what mattered. Result: **also stalled early**, outer 10=1.058, outer 20=1.053 (flat), essentially the same value persist_v1 stalled at (1.03-1.05) and still far behind v2 (0.647 by outer 20, 0.415 by outer 30). Killed early again. Two different sub-algorithms failing at nearly the same value rules out "which algorithm nevergrad picks" as the real variable. **Better-supported reading, found by re-examining what's actually different**: the recreate-per-outer design's real virtue isn't the small budget declaration, it's that it hard-resets the sampling center to the EXACT incumbent best point every outer iteration. Any optimizer with persistent internal state (CMA or NGOpt) updates its mean via weighted recombination over several candidates, not a hard snap to the single best — a small drift off the literal best point. Given the independently-confirmed finding that this near-wall region is an extremely narrow VMEC convergence basin (sigma=0.002 already breaks most candidates, `ngopt_alm_p3.py`'s own sigma-scan), even that small drift is enough to walk the sampling center out of a basin most nearby points don't converge in at all — which is consistent with both persistent variants stalling at almost the same value rather than at genuinely different local optima. Not committing to this as final without a direct test (queued: compare real-VMEC convergence rate of candidates sampled near a persistent optimizer's drifted mean vs. candidates sampled with a hard reset at the identical incumbent best, holding sigma fixed).
- **Pivoted to the actually-unexplored lever instead of continuing to poke at optimizer internals**: v1 and v2 both only ever searched from the SAME single seed point (`--seed-row 0` default, out of 500 real near-wall rows in `hl_nearwall_X/Y.npy`). Checked directly whether genuinely diverse seeds exist rather than assuming: the first 20 rows (sorted by worst-violation) are near-duplicates of row 0 (same lineage), but real diversity exists further in — row 126 (nfp=2, qi=0.00097, mr=0.584, L2 dist 0.245 from row 0) and row 14 (nfp=4, qualitatively different field-period count, qi=0.00071, mr=0.519) are both genuinely distinct basins. Using the best-performing architecture so far (`ngopt_alm_p3.py`'s recreate-per-outer/hard-reset design — now better understood as well-matched to this domain's narrow VMEC convergence basin, not a bug), launched two parallel lanes from these diverse seeds (`ngopt_v3_seed126`, `ngopt_v3_seed14nfp4`, 150 outer x 40 budget, 14 workers each to share the 32-core host with both lanes concurrently) to test whether v1/v2's ~0.09-0.10 stall is basin-specific (seed 0's own local optimum) or reproduces regardless of starting point — the latter would be a 5th independent confirmation of the structural qi-vs-mirror_ratio wall this project keeps finding by every method (NAE seeding, generative probes, gradient search, now direct NGOpt from multiple starts).
- **Result: both lanes stalled too, at DIFFERENT floor values, neither reaching P3 feasibility.** `seed126` (nfp=2): fast drop to ~0.30 by outer 60, exactly flat by outer 100 (0.2576), still flat through outer 150 (**final 0.2562**) despite stall-widening firing 4 times (bound_mult 10→41, rho climbing to 1.27B) — same dead-flat-despite-widening signature as v1/v2. `seed14nfp4` (nfp=4): also stalled, but at a materially better floor (**final 0.1522**, flat from outer ~120 on), better than `seed126`'s 0.256 but still far short of v1/v2's own 0.0917/0.0965 floor (though NOT a clean comparison — these lanes used budget-per-outer=40/n-outer=150 = 6,000 total evals to share the 32-core host with two concurrent lanes, vs. v1/v2's 56×200-250 = 11,200-14,000 evals; the worse floor here is at least partly a smaller-budget artifact, not necessarily a harder basin). **What IS clean regardless of the budget confound: every real starting point tried (3 so far — seed 0/nfp=2, seed 126/nfp=2, seed 14/nfp=4) stalls well short of full P3 feasibility, and rho reaching into the hundreds of millions to billions with zero movement is consistent across all of them.** This rules out "wrong starting basin" as the reason v1/v2 didn't reach feasibility — it reproduces from a qualitatively different basin (different nfp) too. Combined with the optimizer-architecture tests above (persistent-state NGOpt and persistent CMA both also failed, differently), the accumulated evidence now points away from "fix the search mechanics" and back toward the qi-vs-mirror_ratio Pareto tradeoff itself (independently measured elsewhere in this log at r≈-0.5 to -0.6 right at the wall) as the actual binding constraint — no single-point local search, regardless of optimizer or starting basin, has escaped it. **Open, not yet tried**: an explicit multi-objective/Pareto approach that treats qi and mirror_ratio as a frontier to trade along rather than two independent hard constraints attacked from one point; or reusing the grounded-walk project history's own finding that NAE-constructed seeds at specific (nfp, aspect_ratio, mirror_ratio_target) combinations reach mirror_ratio much closer to 0.25 than any gradient-search basin has (0.245-0.258 there vs 0.48-0.69 here) — those seeds were never fed into ngopt_alm_p3 specifically, only into the older grounded_walk_step_v4 driver.

**Major pivot: found the officially-shipped omnigenity-based construction recipe in the `constellaration` pip package itself, read directly from source rather than assumed.** `constellaration.data_generation.vmec_optimization.optimize_boundary_omnigenity_vmec` + `constellaration.omnigeneity.omnigenity_field_sampling.SampleOmnigenousFieldAndTargetsSettings` is very likely how the actual training dataset (and plausibly the paper's own baselines) were generated — and it is a FUNDAMENTALLY different search space from every single approach in this project so far. Every prior method (gradient search from a real point, generative-model probes, NAE first-order construction, direct NGOpt-against-real-VMEC from many seeds/basins/optimizer variants) searches or constructs directly in the raw 90-dim boundary Fourier coefficient space and hopes QI-consistency emerges from the numbers. This recipe instead: (1) samples a physically-structured OMNIGENOUS FIELD with `mirror_ratio`, `edge_rotational_transform_over_n_field_periods`, `aspect_ratio`, `n_field_periods`, and `max_elongation` as literal, directly-settable input targets (not properties to search for); (2) fits a REAL boundary to that field via NGOpt + real VMEC++ (the exact same nevergrad/NGOpt machinery this project's own `ngopt_alm_p3.py` reproduces, but scalarized log-sum-of-squared-residuals rather than ALM, and fitting a physically-meaningful field target rather than the raw 5 P3 metrics directly) — driving the true QI residual toward zero by CONSTRUCTION (the omnigenity residual is a close cousin of the actual `qi` benchmark metric, both from Goodman et al. 2023), not by search luck in an unstructured space. Separately, confirmed the real official `augmented_lagrangian.py` module also differs from `ngopt_alm_p3.py`'s hand-rolled ALM in two ways worth remembering if revisited: (1) `rho` only grows (2x) when progress on the worst violation is insufficient (`constraint_violation_tolerance_reduction_factor=0.5`), not unconditionally every outer step like our `rho *= 1.15` — ours needlessly explodes rho (into the billions) even while genuinely still improving, over-penalizing long before real stalling; (2) trust-region bounds SHRINK over the run (`bounds_reduction_factor=0.95`, floored at `bounds_min=0.05`), the opposite of our stall-triggered widening — not yet reimplemented, noted for a future revision of `ngopt_alm_p3.py` if the omnigenity route doesn't pan out on its own.
- **Tried it.** Confirmed the two best NAE anchors from the grounded-walk era are still on disk in the right 92-col format (`output/nae_seed2_nfp2_ar8_anchor.npy`, mr=0.258/qi=0.023/vw=-0.074/fc=1.125 — mirror_ratio near-feasible, everything else badly off, the OPPOSITE profile from every gradient-search seed tried in ngopt_alm_p3 so far; `output/nae_seed2_nfp4_ar10_anchor.npy`, mr=0.341, nfp=4, already satisfies flux_compression on its own). Smoke-tested the nfp2ar8 seed's local VMEC basin width directly rather than assuming the gradient-search-tuned `--sigma0 0.0008` would transfer: 12/12 converged, starting `best_worst_violation=0.735` (already better than every gradient-search seed's ~1.1 start, consistent with mirror_ratio already being close). Launched both as full runs, this specific combination (real-VMEC-direct NGOpt, not the older frozen-surrogate grounded_walk driver) never tried before: `ngopt_nae_nfp2ar8` and `ngopt_nae_nfp4ar10`, 200×56, 16 workers each (32 total, matches host core count). **Result: stalled too, same shape as every other direction.** `nfp2ar8` (mirror-ratio-near-feasible start): fast early drop, faster than any gradient-search seed's early pace (0.735→0.406 by outer 30, still ahead of v2's 0.415), but slowed and flattened by outer ~100-110 at **0.247**, essentially the same floor `seed126` (a totally different, qi-near-feasible starting seed) landed at (0.256) — a 6th independent basin converging to nearly the same wall value regardless of which direction it's approached from. `nfp4ar10`: slower throughout, convergence rate itself degraded (56/56 → 17/56 by outer 60) as the search pushed into less VMEC-stable territory, flattening around 0.53 by outer 70 (worse than every other lane, likely reflecting a genuinely harder nfp=4/aspect_ratio=10 basin). Both killed early (outer 120/70) once the flat pattern was unambiguous — full 6-way summary of every direction/seed/optimizer tried this session: **v1/v2 (seed 0, qi-near-feasible) → 0.09-0.10; seed126 (alt qi-near-feasible) → 0.256; seed14nfp4 (nfp=4, qi-near-feasible) → 0.152; nfp2ar8 (mirror-near-feasible) → 0.247; nfp4ar10 (mirror-near-feasible, nfp=4) → 0.53; persistent-optimizer/CMA variants (seed 0) → 1.03-1.05 (worse, different mechanism problem).** No single-point local search from any tested basin, direction, or optimizer architecture reaches full P3 feasibility — strong, repeated evidence the blocker is the underlying multi-constraint tradeoff itself, not search mechanics or starting-point luck.
- **Then actually ran the official omnigenity recipe found above, `scripts/omnigenity_seed.py`**: sampled 3 field-shape variants (fixed `mirror_ratio=0.18`, `edge_rotational_transform_over_n_field_periods=0.28`, `aspect_ratio=8`, `max_elongation=5`, `n_field_periods=2`, mpol=4/ntor=4 to match this project's own 90-dim resolution, `budget_per_design_variable=100`, the package's own recommended default) and fit each via `optimize_boundary_omnigenity_vmec`. **Result: real, honest, mixed.** All 3 samples land on exactly **2/5 constraints**: `edge_rotational_transform_over_n_field_periods`=0.280 and `edge_magnetic_mirror_ratio`=0.243-0.247 both pass — confirming these ARE directly controllable through this recipe, as designed. But `qi` (0.010-0.015) is NOT the hoped-for breakthrough — comparable to, not better than, the NAE first-order construction's own qi (0.0095-0.03) despite the omnigenity residual being fit directly; `flux_compression` (1.08-1.23) and `vacuum_well` (-0.03 to -0.06) both fail — the SAME two constraints every other real near-wall point in this whole project has struggled with, since neither is targeted by this fit's objective at all. **Bug found and fixed along the way, not glossed over**: first validation pass reported 0/3 even converged, looking like invalid geometry — root-caused directly rather than assumed: the boundaries were completely valid (re-checked in a fresh process, real sane physics). The actual bug: `optimize_boundary_omnigenity_vmec`'s internal `ProcessPoolExecutor(mp_context=forkserver)` silently corrupts the parent process's multiprocessing state, breaking any subsequent `run_batch_with_timeout` (fork-based) call made in the SAME process. Fixed in `omnigenity_seed.py` by shelling out to a fresh interpreter for the validation step. **Net: this is the best 3-way starting point found in the whole project** — 2/5 hard-passing, plus meaningfully better qi/fc/vw than the comparable mirror-near-feasible NAE seed (`nfp2ar8`, which had mr=0.258/qi=0.023/vw=-0.074/fc=1.125). Smoke-tested at `best_worst_violation=0.4245`, dramatically better than every other seed's start (0.6-1.1 range). Saved as `output/omnigenity_seed2_anchor.npy`, launched into the proven-best `ngopt_alm_p3.py` recipe for final refinement: `ngopt_omnig_v1`, 200×56, 28 workers.
- **Result: stalled too, at nearly the same floor as the plain NAE seed (0.28 vs 0.247), despite starting from the best combined seed found anywhere in this project.** Fast early drop (0.4245→0.322→0.292 by outer 20), then flattened hard by outer 30-40 at **0.2805**, dead flat outer 40→50. Killed there. **This is the 7th independent confirmation** (v1/v2, seed126, seed14nfp4, nfp2ar8, nfp4ar10, persistent-optimizer/CMA variants, and now the best-available omnigenity-fitted seed) that single-point local search — regardless of starting basin, direction of approach, optimizer architecture, or how good the starting point already is on 2 of the 5 constraints — cannot cross the remaining distance to full P3 feasibility from real, near-wall points in this coefficient space.

**Consolidated conclusion for this whole testing pass, stated plainly**: this session tested every reasonable lever for reliably reaching P3-feasible candidates via direct real-VMEC local search — optimizer internals (persistent NGOpt, persistent CMA, both failed worse than the original recreate-per-outer design), starting-point diversity (5 different real/constructed seeds spanning nfp=2/4 and both "qi-near/mirror-far" and "mirror-near/qi-far" starting profiles), and the actual official omnigenity-based construction recipe (which nails 2/5 constraints by design but still can't close the gap on the remaining 3). All seven attempts land in the same qualitative place: fast initial progress, then a hard wall somewhere between worst_violation 0.10 and 0.28 (or worse), never reaching 0. This is now strong, repeated, method-independent evidence that the real blocker is a genuine multi-constraint tradeoff in the P3 problem's feasible-point geometry (echoing the qi-vs-mirror_ratio r≈-0.5 to -0.6 tradeoff measured directly elsewhere in this log), not a fixable gap in search technique. **Not yet tried, and the most promising remaining direction**: reusing the official `augmented_lagrangian.py`'s own recipe (conditional rho growth, shrinking trust-region bounds) rather than `ngopt_alm_p3.py`'s hand-rolled version, PLUS treating this as a genuine multi-objective/Pareto search (explicitly trading constraints against each other along a frontier) rather than a single-point descent — both noted above but not yet implemented.

- **`ngopt_well_probe` result, all 4 generations complete, 4,229 accepted real-VMEC-validated candidates: 0/4,229 satisfy all 5 P3 constraints.** Only one candidate reaches 4/5 (at the cost of qi=0.097, nowhere close on that axis). Real signal worth keeping: best qi reached, **0.00042177**, is lower than anything in NGopt's own converged "well" data (0.00063 floor) — this VAE-based sampler, seeded with NGopt's real near-wall points, reached a lower qi than NGopt's own local search ever did. But it isn't free: every one of the low-qi candidates has badly blown mirror_ratio (0.60-0.86 vs ≤0.25 required) — the same qi-vs-mirror_ratio tradeoff documented throughout this log (binned r≈-0.5 to -0.6 right at the wall) reasserts itself here too. **Conclusion: the different exploration mechanism is real (reaches places NGopt's local search didn't), but hasn't been enough to clear the wall — same fundamental multi-constraint tension is the blocker, not a lack of near-wall samples.** Not merged into the master `output/X.npy` pool — no strong case for merging given 0 full-feasible and the low-qi points being badly infeasible elsewhere.

- **Compute reallocation, per direct user request ("feel free to turn some other stuff off if we're flatlining")**: checked recent-progress (not lifetime-progress) on each of the 5 active P3 lanes directly — running-best worst_violation over the last 150 real rows specifically, not the whole run. **4 of 5 (v4d, v4e, v4f, v4g) showed exactly zero improvement in their most recent 150 rows**; only `v4h` was still moving (0.618 recent gain). Retired the 4 flat lanes (`${TAG}_FAILED` marker files, the queue runner's own intended stop mechanism — confirmed live: `vega_queue_runner.sh`'s cron immediately relaunched all 4 on its next 10-minute tick before the marker was in place, caught and killed the relaunched drivers + their now-orphaned scorer-retrain containers rather than leaving them to run to no purpose). `v4h` and the new `ngopt_v1` lane are the only two P3 lanes running now. Nothing destroyed — every retired lane's full real pool stays on disk and can be resumed if `ngopt_v1` doesn't pan out either.

---

## Airfoils (XFOIL) — full parity with stellarators

**Task**: 16-dim CST (Class-Shape Transformation) coefficients → cl/cd/cm/l_over_d, conditioned on (Reynolds, alpha).

- XFOIL wraps cleanly (GPL-3, needed a `--recurse-submodules` git clone fix for the PyPI sdist's missing Fortran source). Genuinely faster and more forgiving than VMEC++ (85-92% validity vs. VMEC++'s 55-73%).
- **A real physical-sanity gap, caught before training on it**: a small fraction of "converged" XFOIL runs return spuriously near-zero `cd` (down to 1e-12), producing `l_over_d` outliers up to 9.8e10. Fixed with a `cd < 1e-6` rejection at the oracle level — same "convergence flag alone doesn't guarantee physical sanity at the tails" lesson VMEC++ already taught, now confirmed in a second domain.
- GAN > Diffusion > cVAE ranking replicates cleanly. `cd`/`l_over_d` are consistently the weakest-steered targets across every architecture, and are also the hardest to forward-predict (90-97% error reduction over baseline for cl/cm/l_over_d, only 13% for `cd`) — two independent methods landing on the same "hard" target, real signal.
- **Cluster-split generalization does NOT degrade the way VMEC++'s does** — every target improves under a cluster split, the opposite direction. Plausibly because this domain's dataset is bootstrapped from only ~5 archetypal seed shapes, so held-out regions aren't meaningfully harder than held-out rows. Confirmed on a second seed, not a fluke.
- Architecture search (parallel to VMEC++'s own): `half_siren` trunk + Adam beats a plain MLP baseline, confirmed 3-for-3 seeds on `cd`; SOAP loses on every trunk in this domain (opposite of VMEC++'s own SOAP win) — a genuine cross-domain difference, not assumed to transfer.
- NeuralFoil (a fitted XFOIL emulator) benchmarked and explicitly NOT adopted as a stand-in oracle — reliable at rejecting genuine garbage (~120x faster than real XFOIL) but not reliable enough in the moderate-perturbation regime to trust for real scoring.
- Real reference points added: NACA 4-digit airfoils fit to CST coefficients via closed-form least squares (RMS fit error ~0.015% chord after fixing a divide-by-zero-at-the-tips bug), then run through the real XFOIL oracle — confirms textbook-correct behavior (NACA0012 exactly antisymmetric, cambered sections lift at alpha=0 with the correct-sign pitching moment).

---

## TORAX (tokamak transport) — full generative pipeline, one real unresolved diffusion failure mode

**Task**: 10 continuous scalars (plasma current, density, heat diffusivities, heating power, 4 geometry params) → Q_fusion/tau_E/H98/T_e_volume_avg.

- Apache 2.0, clean pip install, but **hard-requires Python≥3.12/numpy≥2**, incompatible with this project's other numpy<2-pinned images — needed its own standalone Docker image.
- **Real, load-bearing architectural finding**: TORAX's cost is dominated by a one-time ~3-5s JIT-compile tax per process, not the physics itself (post-compile stepping is ~2-3ms). This project's subprocess-per-candidate harness (`oracle_harness.py`) would pay that tax on every single candidate — confirmed empirically (4.92s cold vs. 0.13-0.45s warm even under real parameter variation). Needed a genuinely new persistent-worker harness (`oracle_harness_persistent.py`, workers stay alive across many candidates) rather than a drop-in.
- Also has a real hang failure mode on degenerate input (contradicting an earlier "no known hang" assumption) — confirmed by deliberately testing a near-zero-minor-radius candidate, which ran past a 30s timeout rather than raising `SimError` cleanly. Per-candidate timeout+respawn in the persistent harness is required, not defensive extra.
- Bulk dataset (15,275 rows, 93% hit rate) has a real, flagged-not-fixed extreme-value tail (`Q_fusion` up to 19,130, physically absurd for ITER-scale devices) — distinguishing "genuinely optimistic real config" from "numerical artifact" needs physics judgment this project doesn't have a ready answer for. Confirmed via real reference devices (ITER/SPARC/JET at zero noise, all landing in a sane Q_fusion 0.19-3.16 range) that the tail really is noise-driven, not reachable physics.
- **A real, deep, mechanistically-traced diffusion failure mode, unique to this domain**: diffusion has perfect validity and the strongest directional steering signal of the three architectures, but by far the worst steer-candidate convergence (~48% vs. cVAE/GAN's 85-97%). Traced to real cause via a diagnostic that kept raw failing params: diffusion's failures are categorically different from cVAE/GAN's — physically nonsensical geometry (median R_major 170m vs. real devices' <6.2m, negative elongation, Ip up to 27x ITER's real value), not mild misses. Plausible explanation: a GAN's adversarial critic provides a "does this look real" pressure diffusion's denoising objective lacks — diffusion commits fully to a requested direction (hence its precision when it works) with no guardrail against overshooting into impossible territory. Not confirmed as THE mechanism (would need a controlled ablation), and not shown to reproduce in VMEC++/airfoil.
- Full A/B/C/D bar closed; 3D nested-flux-surface viewer built.

---

## Mug v1 (superseded — self-written FD conduction, v1 through v4)

Chosen specifically as a self-written (no license risk), cheap, intuitive 5th domain — the opposite motivation from TORAX/jax-cfd's GPU-native pick. Went through 4 real physics revisions (v1: wall+insulation+handle scalars → v2: named materials + wall profile + real transient handle fin physics → v3: variable body shape (frustum) + a lid/top-loss model, closing a real correctness gap where v1/v2 lost zero heat through the open top → v4+: axial/azimuthal/radial coupled diffusion, real radiative loss). Each revision found a genuinely new, real design axis (thermal performance, structural cost/weight, handle safety, and eventually body-shape cost) that stayed nearly separable from the others — validated via correlation analysis at 20K-row dataset scale each time, not assumed.

Full A/B/C/D bar closed at v4 scale (GAN > Diffusion > cVAE ranking replicated a 4th time here), plus a full interactive 3D viewer with live temperature-over-time animation.

**Superseded entirely** starting with a direct course reversal (self-written FD physics ruled out in favor of OpenFOAM, a real broadly-accepted solver) — see Mug v2 below, which is the actively developed version of this domain now. v1's code and dataset remain on disk for provenance/regression-check purposes, not deleted, but are not where new mug work happens.

---

## Mug v2 (current, active) — OpenFOAM-backed, free-form-deformed body + curved handle + coating + joint

**The core pivot from v1**: replaced the self-written lumped/1D thermal model with real OpenFOAM (`chtMultiRegionFoam`, solid conduction only) and replaced the revolve-based body (r_base/r_mid/r_rim profile) with a genuine **3D free-form-deformation (FFD) shell** — two independent FFD lattices (inner/outer surfaces), each `(2,2,3)` control points, meshed via `snappyHexMesh`. This was a deliberate architectural rejection of any body-of-revolution parameterization: "something *can be* radially symmetric, but there's a real lack of anything interesting happening when we enforce that." A body of revolution can never be genuinely novel/asymmetric no matter how its profile is parameterized; FFD can (including genuine self-intersection as a real infeasibility mode, not guaranteed away by construction).

**Current parameterization** (`mug_openfoam_oracle_v2.py`, `PARAM_DIM=88`): r_inner/r_outer/height + 72 FFD displacement components (inner+outer lattices) + struct/coating material + coating thickness + a real curved-arc (quadratic Bezier) handle with 2 attach points (body-relative theta/z-frac/radial-offset), handle material, and a **joint material** (a first-class categorical choice — 6 real joint types from a loose mechanical press-fit, h≈52 W/m²K, up to a welded metal fusion, h≈324,000 W/m²K — replacing an old fixed `H_HANDLE_CONTACT=200` constant). Materials: 21 structural / 27 handle / 10 coating / 6 joint, each real and food-safety-reviewed (9 of an original 20 structural materials removed for lacking real bare-hot-liquid-contact use, e.g. no bare aluminum/copper/brass — real drinkware in those metals is always lined).

**Real feasibility gates, each calibrated against actual behavior, not assumed**: self-intersection (`surfaceCheck`, threshold 20 vs. baseline noise 0-4), the background mesh's own `allBoundary` patch surviving `snappyHexMesh` (which does NOT reliably hard-fail on bad geometry the way `blockMesh` does), attach-point-to-surface distance (10mm tolerance), per-material wall-thickness plausibility (a 43mm calabash-gourd wall is not a thing gourds can be — caught by literally eyeballing accepted output, not derived), and — the deepest one, found by user inspection of the real viewer — **the handle's own Bezier ARC must stay outside the body's local surface radius all along its length, not just at its two endpoints**. The endpoint-only check let handles connecting near-opposite sides of the mug with insufficient bulge cut straight through the interior cavity ("stabbing through the mug"); confirmed 3 of 5 already-"accepted" designs in one small batch were actually invalid under the corrected check. Every dataset generated before that fix was discarded and regeneration restarted from zero.

**A real, cheap two-tier fidelity split** now exists where none did before: `check_feasibility_fast()` (pure numpy/scipy, ~2ms/candidate, zero Docker/OpenFOAM dependency) runs all the cheap gates above; only candidates that clear it get dispatched into the real OpenFOAM worker pool (self-intersection subprocess check, meshing, the actual 3-pass `chtMultiRegionFoam` solve, ~300-400s each). A self-retraining `GradientBoostingClassifier` trained on real worker-stage outcomes (accepted vs. failed-at-mesh/solve) further oversamples toward likely-successful candidates before dispatch — direct answer to "can we use the bootstrap/search approach we've got even on small data," though the real payoff (`bootstrap_generic.py`/a trained conditional generator) still needs a few hundred-to-1000 oracle-scored rows first, which production generation is actively working toward.

**Handle thermal physics**: a real 3-pass coupling (body baseline solve → probe real local temperature at both attach points → handle's own separate mesh/solve driven by that → localized Gaussian-kernel heat sink applied back to the body at both real attach points). The handle's two ends share one averaged internal driving temperature (a real, documented simplification forced by a still-unexplained `snappyHexMesh` reliability quirk where one of two small end-cap regions unpredictably vanishes during meshing — worked around by merging root+tip into one contact patch, not root-caused). Joint material genuinely changes outcomes: same aluminum handle geometry measured **21.5°C (press-fit) vs. 68.0°C (welded)** at 60s touch time, purely from attachment type.

**Current status**: production dataset generation (`generate_mug_dataset_v2.py`, target 3000 rows) restarted clean after the handle-arc-through-body fix; overall hit rate is low (~0.5-1%, most of it now correctly-rejected geometry, not a regression) but the fast-filter tier makes that cheap. A dedicated viewer exists at `/mug-v2` (separate page from the old `/mug`, since the geometry model is structurally incompatible — real client-side FFD reconstruction + `THREE.QuadraticBezierCurve3`/`TubeGeometry` for the handle, no live physics recompute since a real OpenFOAM solve takes minutes). Material-library growth (11→21 structural materials etc., done in a concurrent session) means the generative models (`train_mug_cvae/gan/diffusion.py`) still need retraining against the current tables — not yet done by any session.

---

## Bracket (topology optimization) — removed once, rebuilt on Warp, currently minimal-but-correct

**First attempt (removed)**: a 2D DCT-parameterized, scipy-sparse FEA + SIMP domain, built out to a real 150k-row dataset, a trained surrogate/VAE, and a viewer — but with a single-clamped-edge cantilever boundary condition that never produced anything a user would recognize as a real bracket topology, across four consecutive viewer-fix attempts. **Fully removed** on direct user judgment ("nothing is even slightly valid... you're not even remotely close to something physically sensible") — all scripts, checkpoints, datasets, and viewer pages deleted (this log's record of what was tried was kept, only the code was removed).

**Rebuilt from scratch on NVIDIA Warp** (`warp.fem`, GPU kernel/autodiff), per explicit instruction not to hand-write another solver, with the two real design fixes the first attempt lacked: genuine 3D geometry (`Grid3D`) and a real two-fixed-mount + one-load topology (not a single clamped edge). Real 3D linear-elasticity forward solve + SIMP optimization with the standard self-adjoint compliance-sensitivity shortcut, two real bugs caught by watching the numbers misbehave (a missing sign flip that was ascending compliance instead of descending it; a raw-integral-vs-mean units bug in the volume constraint) — both fixed and verified: compliance dropped 20-33x across two real, different cases (a symmetric 2-mount case and a harder asymmetric/angled-load case), with material genuinely concentrated along the straight-line mount-to-load paths, confirmed via marching-cubes mesh export and a real THREE.js render (not a density-grid colormap this time) directly verified live in Chrome, screenshots sent to the user for their own judgment.

**Real optimization gain confirmed, not just assumed**: a fair question after the first two cases ("the v-shaped trusses aren't actual optimal or anything, are they?") -- for a single point load connecting two point supports, a straight-strut answer is close to the textbook-obvious statics guess, so a V-truss coming out doesn't by itself prove anything non-trivial happened. Built a direct test: a naive density field (two straight tubes connecting each mount to the load, radius chosen so its volume fraction exactly matches the SIMP run's target) scored through the identical forward solver. First result was bad news, reported honestly: the naive guess (0.277 compliance) actually BEAT the "optimized" result (0.318) despite the SIMP run using MORE material -- the original 150-iteration default was genuinely under-converged, not actually optimal. Fixed by running longer (confirmed real convergence: flat to 5 decimal places by ~iteration 1420) and correcting the default to 1500 iterations. Once actually converged, SIMP genuinely beats the naive baseline -- 1.07x on the symmetric case, 2.37x on the harder asymmetric/angled-load case (more asymmetry leaves more room for a non-obvious layout to win) -- and this comparison now runs and prints automatically on every `bracket_simp_warp.py` call and shows in the viewer's stats panel, not just checked once by hand.

**Viewer brought up to par with the other domain pages** (direct request: "let's go forward and see if we can actually optimize one ourselves" -> then "I'd love to get this spun up to par with the other tasks"): added a wireframe overlay (a real second `THREE.LineSegments` from `THREE.WireframeGeometry`, toggleable independently of the shaded solid) and a von Mises stress shading mode. Stress is computed per-cell at the FINAL converged (rho, u) in `bracket_simp_warp.py` (same SIMP-scaled Hookean stress as the forward solve, so void cells read near-zero rather than reporting stress the material would carry if it were there — checked: correlation with density 0.84, mean stress in solid cells ~660x the mean in void cells), then trilinearly resampled onto the marching-cubes surface's own vertices in `bracket_export_mesh_warp.py` (`scipy.ndimage.map_coordinates` against an edge-padded stress grid, reusing the exact grid-index convention already established for density) and rendered as real per-vertex `THREE.BufferGeometry` vertex colors, not a decorative gradient. Verified live in Chrome on both cases: stress concentrates exactly where it should (the sharp bend under the load, the mount contact regions), legend range matches the solver's own reported min/max exactly (0.00-2.58 symmetric case, 0.00-12.05 asymmetric case), no console errors, `pytest` 14/14.

**16-candidate sweep, biased toward asymmetric configs** (direct request: "let's just like... make a whole bunch of candidates? I guess the asymmetric one is more interesting, yeah?"): `bracket_generate_candidates_warp.py` samples mount positions (left/right thirds of the domain, never mirrored), load position (off-center between the mounts), and load direction (10-35° off vertical, random azimuth) plus volume fraction, then runs each through the existing single-load-case solver at the same resolution/iteration count already verified to converge (res (40,20,6), 1500 iters). All 16 converged cleanly and all 16 beat their own naive two-tube baseline — ratios ranged 1.09x (a near-symmetric roll of the sampler) to 3.52x (highly asymmetric mounts + off-center load), confirming the asymmetry-vs-optimization-gain relationship already seen in v1/v2 holds across a real sample, not just those two cases. The index (`bracket_candidates_index.json`, ranked by naive-vs-SIMP ratio) is read directly by the viewer to populate a "Candidate sweep" dropdown group — no hardcoding. Visually inspected the top candidate (3.52x) live in Chrome: a genuinely non-obvious branching shape, not a simple V — confirmed both mount points present via direct density query (0.71 / 0.32 mean rho at each mount region) after one was initially camera-occluded, same false alarm as the original v1 render.

**Considered, not yet built**: extending to true multi-load-case optimization (e.g. a bridge with two end supports and several concurrent/alternating span loads) — mechanically straightforward (same K(rho), multiple RHS solves, sum the self-adjoint sensitivities per case, no new adjoint machinery needed) but deliberately deferred in favor of the parameter sweep first, per direct user choice.

**Real surrogate-training dataset, 3 fixed force layouts** (direct follow-up: "I would ideally like to do it for like... 2 or 3 force layouts?"). First clarified what the ORIGINAL (fully deleted) dataset actually was, since the user asked directly: one fixed single-clamped-edge BC, shape varied via random DCT coefficients, `(shape) -> (compliance)` rows — no force-layout variation at all, which was part of why it never looked like a real bracket. `bracket_generate_dataset_warp.py` reuses that shape-varies-under-fixed-BC structure but on 3 already-validated REAL layouts (v1 symmetric, v2 asymmetric, and candidate_12 -- the 3.52x sweep winner), each with two real sources of shape diversity: (1) the actual SIMP optimization trajectory (30 snapshots per layout, from the uniform start to the converged optimum -- real intermediate structure, not synthetic), and (2) 150 random smooth density fields per layout, synthesized from low-frequency 3D DCT coefficients (generalizing the original's DCT idea to 3D) and volume-fraction-matched via bisection on a logistic threshold. Every shape scored through ONE real forward FEM solve (`solve_u_for_rho`, same SIMP-scaled stiffness used everywhere else) against geometry/BC machinery built once per layout and reused across all 180 rows for that layout. Caught and fixed one real bug immediately: warp's own per-cell dof ordering for a degree-0 field is NOT a row-major flatten of the (i,j,k) resolution grid, so a naively-flattened random field silently scored the WRONG shape against the WRONG cells -- fixed by recovering the same index-via-physical-position mapping already used in the mesh exporter (`grid_to_dofs`), verified end to end with a small smoke test before running the real 540-row batch.

Real numbers, 540 total rows across 3 layouts (`bracket_dataset_{v1_symmetric,v2_asymmetric,candidate_12}.npz` + `bracket_dataset_index.json`): each layout's reference-optimum compliance in the new run matched its previously-logged value exactly (0.2586, 1.3697, 0.5043) -- a real reproducibility check, not just a hopeful assumption. Random DCT shapes score dramatically worse than the SIMP optimum at comparable material budgets (e.g. v2: optimum compliance 1.37 vs random-shape range up to 354) -- good, expected dynamic range for a surrogate to actually learn from, not a degenerate dataset where every row looks the same.

**Dataset scaled up, then a real generative pipeline (GAN + scoring surrogate + gradient-steered "direct new geometry") closes the domain's A/B/C/D bar** (direct request: "I want to like... generate geometry and score it and be able to like... direct new geometry - as close to parity as possible with the other problems"). Before building anything, flagged a real structural gap honestly rather than assuming parity was free: this domain's "shape" is a full voxel density grid (4,800-12,544 dims), not a compact parametric vector like stellarators' 92 Fourier coefficients or airfoils' 16 CST coefficients, so it needs proportionally more data for a generative model not to just overfit -- user chose to scale up the existing 3-layout dataset (150 -> 3,000 random shapes/layout, ~9,090 total rows) rather than add more layouts or skip the GAN.

Followed the project's own established generative-model convention exactly rather than inventing a new one: `train_bracket_scoring.py` (plain MLP, same shape as `train_mug_scoring.py`, log-space compliance target, 75-79% error reduction over a computed naive-mean baseline on all 3 layouts) and `train_bracket_gan.py` (WGAN-GP reusing `train_gan.py`'s Generator/Critic UNCHANGED, same convention `train_mug_gan.py` already established for a second geometric domain -- conditioned on a single scalar, target compliance). Added `warp-lang`+`scikit-image` to `Dockerfile.train` (verified both torch+CUDA and warp+CUDA import in one container) so the real oracle and the surrogate/GAN can be composed in one process, the same "oracle lives alongside its surrogate" pattern `Dockerfile.train` already uses for vmecpp/xfoil.

`bracket_direct_geometry.py` is the actual "direct new geometry" tool, two modes: `sample` (unconditioned generation, every candidate scored through the REAL oracle, not the GAN's own opinion -- calibration checked explicitly: predicted/real compliance ratio 1.2-1.3x across all 3 layouts, "well-calibrated" but not exact) and `steer` (gradient-guided latent walk -- backprop the trained scoring surrogate's prediction through the generator back to z, walk downhill, but the REAL oracle is still the sole accept/reject test every single round, same rule `gradient_walk.py` uses elsewhere, affordable here every round instead of periodically because this domain's real oracle is cheap).

**Caught a real, embarrassing-if-shipped bug before reporting any numbers (§102)**: the first version of `steer` had no volume constraint at all, so its v2 result looked like it BEAT the real SIMP optimum (0.80x) -- until checking the volfrac showed it used 89% material vs. SIMP's 25% target. Exactly the "more material always helps compliance" trap the naive-baseline check (§100) exists to catch, just in a new place. Fixed by adding a volume penalty to the steering objective (mirrors `bracket_simp_warp.py`'s own `vol_penalty_weight` term) and separating "best candidate within volume tolerance" (the only fair number) from "best candidate at any volfrac" (kept as a visible diagnostic, never exported or claimed as a result).

**Honest final numbers, all volume-matched**: unsteered GAN samples land 3.5-11.4x worse than the real SIMP optimum for their layout; gradient-steered candidates do better but are still 12.7-26.4x worse (one layout, candidate_12, found no volume-feasible candidate at all until step count/penalty weight were increased, then landed at 20.5x). This is a real, useful, working pipeline -- mechanically at parity with the other domains (real oracle validates every candidate, never trusts the surrogate alone) -- but NOT competitive with real SIMP at this dataset scale (~3,000 rows/layout is still small for a voxel-grid generative model, consistent with the scale gap flagged before building this). Framed honestly in the viewer itself (12 GAN-generated/steered candidates in a "Generated (GAN)" dropdown group, each labeled with its real ratio vs. the SIMP reference, explain text stating plainly that it's not yet competitive) rather than only in the log.

**Directed data augmentation closed most of the quality gap (§103)** (direct follow-up: "let's generate more data - explore in a directed way - yeah? See if we can get to a better spot"). Diagnosed WHY the first dataset underperformed before just adding more of the same: 3,000 random-DCT shapes/layout is dominated by mediocre-to-bad shapes (random fields rarely land anywhere near a real optimum), so the scoring surrogate and GAN had very few low-compliance examples to learn the shape of that region from. `bracket_augment_dataset_warp.py` instead perturbs already-known GOOD anchors -- the SIMP reference optimum, its own 30 trajectory snapshots, and the previously-exported GAN candidates -- with varying Gaussian noise, volume-rematched via the same bisection trick, +5,000 rows/layout (~8,000-8,050 total/layout), every one still scored through the real oracle (directed changes WHERE samples are drawn from, never relaxes the "always validate against real physics" rule). Real, immediate signal even before retraining: the perturbation sweep alone found shapes that slightly BEAT the original SIMP reference optimum on all 3 layouts (e.g. v1: 0.2473 vs. 0.2586) -- plausible local-search luck around a not-perfectly-global SIMP optimum, not claimed as more than that.

Retrained scoring (82.8-85.9% error reduction, up from 75-79%) and GAN on the enlarged datasets, reran `steer` with the exact same volume-tolerance-gated fairness fix from §102. **Real, large improvement, all still volume-matched against SIMP**: v1 12.7x -> 6.2x, v2 26.4x -> 2.6x, candidate_12 20.5x -> 4.1x. Calibration also improved (predicted/real compliance ratio 1.08-1.11x, down from 1.2-1.3x). Visually confirmed in Chrome: the re-steered v2 candidate is now a coherent, connected bracket-like solid, not the disconnected noise-blobs the pre-augmentation version produced. All 12 viewer candidates (mesh + index) re-exported and re-copied to the viewer's "Generated (GAN)" group, explain-box copy updated with the real before/after numbers instead of a stale dataset-size claim, `pytest` 14/14.

**Second round of directed augmentation, anchored on the first round's OWN improved candidates** (direct follow-up: "let's keep going?"). Same `bracket_augment_dataset_warp.py`, but this round's GAN-generated anchors were themselves already much better (the §103 round-1 steered candidates, 2.6x-6.2x vs. SIMP, not the original raw SIMP optimum alone) -- a real bootstrap loop, same shape as the stellarator domain's own "generated+validated designs feed back into training data" pattern, applied here for the first time. +5,000 more rows/layout (~13,000-13,050 total/layout), retrained scoring (79.0-83.9% error reduction) and GAN at 400 epochs (up from 300, since there's now enough data to use it), re-steered with more steps (80, up from 40-60).

**Further real improvement, reported completely honestly including the one regression**: v1 6.2x -> 2.1x, candidate_12 4.1x -> 2.5x -- but v2 actually got slightly WORSE this round, 2.6x -> 3.1x. Not hidden or explained away -- most likely ordinary WGAN-GP training noise (adversarial training is not monotonically improving run-to-run, a well-known property, not unique to this domain) rather than a real sign that more data hurt v2 specifically, but genuinely not confirmed either way. Calibration also improved further (predicted/real compliance ratio 0.975-1.023, effectively unbiased, up from 1.08-1.11x last round and 1.2-1.3x originally). Visually confirmed in Chrome: the v1 steered candidate is now recognizably the same V-truss topology SIMP itself finds, with one small floating disconnected fragment as the visible remaining defect -- a concrete, honest picture of "close but not there," not just a compliance number.

**Viewer rebuilt to mug-v2's own 3-pane convention, fixing a real discoverability bug** (direct report: "I'm not seeing the candidates in the viewer... bring the bracket viewer more in-line with the other viewers"). Diagnosed before touching anything: the sweep/generated candidates WERE loading correctly (confirmed via DOM query -- all 16 + 12 options really were in the page), they were just invisible, buried inside a collapsed native `<select>` with two `<optgroup>`s the user would have had to click open and scroll through to ever notice -- a real UX gap, not a data bug. Rebuilt around the exact 3-pane pattern `mug-v2.astro` already established (left pane: about/pool-switch/prev-next-random navigator with a numeric index input; center: 3D view + stats; right: a full scrollable, clickable list of every case in the current pool with its key metric shown inline) rather than inventing new conventions. Three pools (Curated/Sweep/Generated) as segmented buttons instead of dropdown optgroups. Verified live in Chrome: pool-switching, prev/next/random, direct row-click, and both display toggles (stress shading, wireframe) all work with the new layout, no console errors, `pytest` 14/14.

**Connectivity cleanup + real physical-unit metrics + a real tens-of-thousands-scale candidate pool** (direct feedback: "the very small number of candidates as well as all the non-physicality. The floating islands and stuff. SIMP compliance is also like... not an interesting metric... how much load can it take and what's the weight... shouldn't we have like... tens of thousands?"). Asked the user to pick a real material/scale (Aluminum 6061, 200x100x30mm bracket envelope) and where the scale-up should come from (GAN samples, real-oracle-filtered, not more expensive SIMP runs) rather than guessing.

`bracket_postprocess.py` (new): (1) connectivity cleanup -- 26-connected component labeling on the rho>=0.5 grid, keeps only material that actually spans BOTH mounts AND the load (a real load path), zeros everything else, always re-scored through the real oracle afterward so no reported number reflects a pre-cleanup shape. (2) Physical units -- the FEM solve itself stays in its existing well-conditioned dimensionless units (E0=1) rather than being rederived in real SI scale (would risk destabilizing Adam's step sizes for no physics benefit, and topology doesn't depend on absolute E anyway); real units are a clean post-hoc rescaling using the real fact that for a FIXED shape/load, stress is independent of E. First calibration attempt (FORCE_SCALE picked for a "~300N, someone hangs a shelf" nominal load) produced a real but absurd-looking number (545x safety factor, 16,000kgf max load) -- not a bug, a genuine consequence of SIMP optimizing compliance under a volume budget rather than a stress constraint, so it's routinely far stronger than it needs to be against yielding. Recalibrated to land reference cases at a more legible 3-11x safety-factor range instead of hiding the underlying finding.

**Caught a second real bug from the FIRST large-scale run, before trusting any of it (§104)**: connectivity cleanup's fallback ("if nothing spans mount-mount-load, keep the largest component anyway so there's something to render") let a candidate with almost no material (52 vertices, 0.23% occupied) rank #1 by strength-to-weight, because near-zero mass divided into any nonzero max-load reading produces a meaningless, enormous ratio. Fixed by returning `spans_load_path` from the cleanup function and filtering non-functional candidates out of ranking entirely (not just deprioritizing them) -- confirmed on a 100-candidate rerun: mass jumped from 4g/52-vertex garbage to a real 178g connected shape once the filter was in place.

**Caught a third real bug mid-run, this one costing real compute (§105)**: an early cleanup command deleted the `dataset_<layout>_ref_meta.json` reference files a batch's SIMP-comparison printout depends on; the first full 10,000-candidate v1 run scored EVERY candidate successfully through the real oracle, then crashed on that missing file BEFORE exporting any of them -- losing the entire batch's compute because the crash happened after the expensive part, not before it. Fixed two ways: made the reference-file load fail gracefully (`load_ref_meta`, returns None instead of crashing, callers degrade the comparison string rather than losing results) AND regenerated the actual missing files. Rerun succeeded end to end.

**Real numbers, 30,000 candidates scored across 3 layouts (10,000 each), real oracle + connectivity cleanup on every single one**: 29/10,000 (v1), 2,598/10,000 (v2), 1,464/10,000 (candidate_12) were non-functional (no real load path) and excluded from ranking -- a real, meaningfully different rate per layout, not noise. Top 100/layout (300 total, ranked by strength-to-weight = max_load_kgf/mass_kg) exported as real mesh candidates for the viewer, replacing the old 12. Calibration excellent across all three (predicted/real compliance ratio 0.975-1.013). Viewer's "Generated" pool now shows real weight/max-load pills on every candidate, a sort control (strength/weight, max load, lightest) for re-ranking the 300 client-side, and the stats panel leads with weight/nominal load/safety factor/max load before the abstract compliance numbers. Verified live in Chrome: sort-by-lightest correctly resorts across all 3 layouts mixed together (150g top result), real connected geometry, no console errors, `pytest` 14/14.

**A real connectivity bug caught by direct user inspection (§106): 26-connectivity was never the right definition, and it made "cleaned" candidates that weren't actually contiguous** (direct feedback: "the examples I saw weren't contiguous at all, so they were fundamentally not real"). Checked directly rather than defending the earlier fix: `ndimage.label` with 26-neighbor (corner-touching) connectivity called a specific exported candidate "1 connected component" -- under FACE (6-neighbor) connectivity, the physically meaningful definition, that same shape was actually 20 separate pieces (a 446-cell main body, a 249-cell piece touching only at a corner, plus 18 fragments). Two voxels sharing only a corner have ~zero real contact area and transfer essentially no load; 26-connectivity was simply the wrong tool for "is this one real part," not a tuning choice. Fixed in `bracket_postprocess.py` by switching to `ndimage.generate_binary_structure(3, 1)` (strict face connectivity) and re-verified directly on the same test case (now genuinely 1 component). Also added `spans_load_path` to the exported mesh JSON itself (it was in meta.json/the index but never reached the file the viewer actually fetches).

Also fixed the same reference-file-deletion mistake a second time (own cleanup command deleted `dataset_<layout>_ref_meta.json` again) -- this time `load_ref_meta`'s §105 fix caught it gracefully (comparison text just says "unavailable" instead of crashing), so no compute was lost, unlike the first time.

**Direct feedback: "without a comparable tsne or metric filtering like the other panes"** -- added the same feature `index.astro`'s own dataset explorer has: a client-side UMAP scatter (`umap-js`, already a project dependency) over the real metrics (weight, max load, volume fraction, z-scored), color-by selector, click-to-select, plus min/max range filter rows (mug-v2's own filter-row pattern) that narrow the browse list AND feed the map -- for the sweep and generated pools (curated only has 2 items, not worth mapping). Verified live: filtering to max-load>=6000kgf correctly narrowed 16->7 sweep candidates with the map/list/selection all staying in sync.

**Re-ran the full regeneration under corrected connectivity**: curated (v1/v2) and all 16 sweep candidates confirmed genuinely well-connected even under the stricter check (SIMP's own compliance-minimization naturally avoids islands; the corner-touching problem was specific to GAN output). The 30,000-candidate bulk generation, rerun with the fix, dropped far MORE candidates as non-functional than the buggy version did -- v1 232/10,000 (up from 29), v2 4,607/10,000 (up from 2,598), candidate_12 3,217/10,000 (up from 1,464) -- a real, large difference confirming the old check was letting through candidates that should have failed. 300 curated top candidates (100/layout) re-exported and verified genuinely single-component, calibration still excellent (0.922-0.997).

**Viewer layout brought into actual structural parity with the other domain pages** (direct request: "Can we try to get the UI more in line with the other tabs?"). Checked concretely rather than guessing at "more consistent" -- diffed bracket.astro's DOM structure against index.astro/airfoil.astro/mug-v2.astro and found two real, fixable gaps: (1) every other page shows a `<div id="subtitle">` line under the nav with a live "N candidates loaded" count -- bracket had none; added, wired to update whenever any pool's index loads. (2) airfoil.astro's own map+filter convention (confirmed identical in index.astro) puts the UMAP map paired WITH the candidate navigator in the LEFT pane, and Filters alone in the RIGHT pane -- bracket had built the opposite arrangement (map+filters+browse all stacked in the right pane, pool nav alone on the left). Moved the map card to sit with Pool/nav on the left, matching that convention exactly; right pane now holds only Filters + the Browse list. Also matched both side-panes to the project's common 340px width (airfoil's own value) instead of an ad-hoc 320/400 split. Verified live: subtitle populates correctly ("318 candidates loaded (2 curated, 16 sweep, 300 generated)"), map+nav+filters+browse all still function correctly in the new positions, no console errors, `pytest` 14/14.

**Real histogram filters (not plain min/max boxes), stress-on-by-default, and the flat candidate list removed entirely** (direct follow-up: "make sure we have the histogram filters too... have the stress color turned on should be the default... I also don't want... the list of candidates... get us as close to parity with the stellarator visualizer as possible"). Read index.astro's actual filter component source rather than approximating it -- collapsible metric cards (chevron, inline current-value, percentile-vs-pool pill), a live histogram canvas per metric with draggable amber range handles (click-drag on the bars, or click a numeric label to type an exact value), a "reset zoom" per metric and "reset all" for the card set, and a match-count progress bar -- ported essentially verbatim (same drag hit-testing, same live-preview-while-dragging redraw, same click-a-handle-to-edit pattern), swapping the 11 physics targets for this domain's 3 real metrics (weight, max load, volume fraction). The flat scrollable "Browse" list is gone -- neither index.astro nor airfoil.astro have one either; navigation is now filter + UMAP-map-click + prev/next/random only, matching how those pages actually work. Shading default flipped from flat material to von Mises stress (was an extra click before, now the first thing shown). Verified live end-to-end: dragging/editing a histogram handle correctly narrows the match count (300->199 on a max-load cutoff), cascades to the current candidate, the map, and the stats panel; clicking a UMAP point selects that exact candidate; the 16-item sweep pool (a real small-N edge case) renders and filters correctly too. `pytest` 14/14, no console errors.

**Contact validation tightened at the source, not just the render (§107)** (direct feedback: "it has to actually have contact points where we say it does"). Audited the actual connectivity-check geometry rather than assuming the §106 face-connectivity fix was sufficient, and found two real remaining gaps: (1) the mount/load "contact zone" used to seed the check was a `mount_radius x 1.5` 3D-sphere centered at mid-depth (z) around a single point -- a genuine mismatch with the solver's own boundary condition, which is actually an x-strip spanning the FULL z-depth at the y=0 (mounts) or y=max (load) face (`bracket_fem_warp.classify_boundary_regions`), no z-restriction and no radius padding at all; the sphere approximation could both miss real contact far from mid-z and credit material that was never in the solver's actual BC region. (2) "touching" only required ONE cell overlapping the zone -- a single corner-nick counted as full contact. Fixed both: `bracket_postprocess.boundary_strip_cells` now uses the solver's own exact BC region (no padding, no sphere), and `clean_disconnected_islands` now additionally requires >=20% of each contact strip's own cells to be real material (`MIN_CONTACT_COVERAGE`) -- genuine bearing area, not a token touch. Verified directly on real data before trusting it: a candidate showing plausible 29-92% coverage at each of its three attachment points, confirmed by direct query, not just by the code not crashing.

Re-ran the full pipeline under the stricter check: curated (v1/v2) and all 16 sweep candidates came back byte-identical to before (real SIMP results already had genuine bearing area, expected -- compliance minimization doesn't produce thread-thin contact). The 30,000-candidate bulk generation, rerun, rejected meaningfully MORE candidates than the connectivity-only check did -- v1 599/10,000 (up from 232), v2 5,165/10,000 (up from 4,607), candidate_12 6,218/10,000 (up from 3,217) -- real evidence the coverage requirement is catching genuinely marginal-contact candidates the connectivity check alone missed. Still 3,782-9,401 valid candidates per layout, plenty for a solid top-100 selection; calibration held (0.957-1.004). 300 curated candidates re-exported and re-verified, viewer confirmed live with no console errors, `pytest` 14/14.

**Current status**: forward solve + SIMP + mesh export + viewer are real, parameterized, self-checking per run, expose real solved stress (on by default) + a wireframe inspection mode + real physical-unit metrics (Al 6061, weight/max-load/safety-factor) instead of abstract compliance, automatically clean disconnected material using the physically correct (face-connectivity + minimum-coverage) definition of real contact and re-verify through the real oracle on every export, have a real multi-candidate sweep, a real 3-layout/~39,000-row surrogate-training dataset, a full real generative pipeline (scoring surrogate + WGAN-GP + oracle-validated latent steering + a real bootstrap augmentation loop), a real 30,000-candidate-scale bulk-generation pipeline (300 curated, sortable, genuinely-attached candidates currently in the viewer), and a viewer with real draggable-histogram metric filters + a UMAP map + 3-pane layout now structurally matching the other domains' own convention (map+nav left, histogram filters right, live subtitle count, no flat list). The domain's A/B/C/D bar is mechanically closed and has genuinely, repeatedly improved on quality, physical realism, explorability, and UI consistency -- generative quality still trails real SIMP. No `oracle_base.py`/`gym_schema.py` wrapper, no cross-layout conditioning (still 3 fixed layouts, each with its own model), no multi-load-case ("bridge") solver yet.

**Standing lessons from the whole arc, worth keeping regardless of which implementation is current**: (1) a topology-optimization problem needs boundary conditions that actually resemble the part being designed (two mount points + a load, not a single clamped edge) before its output can look like what its own name claims; (2) a density-field/topology render needs to show the reader a real reconstructed surface (or represent absence as genuine absence) — a colormap over a raw grid cannot show "material removed," because nothing in it is ever actually absent, and no amount of contrast-tuning fixes that; a real marching-cubes mesh does; (3) a plausible-looking converged result (monotonic loss curve, sensible shape, volume fraction near target) is not proof of near-optimality — compare against the simplest non-trivial baseline that could beat it, on every run, not just when something looks suspicious.

---

---

## Photonics (silicon grating coupler, MEEP) — 6th real domain, `gym_schema.py`'s own "unconfirmed" row now confirmed

**Task**: `[wg_thickness_um, grating_period_um, duty_cycle, etch_depth_um]` (PARAM_DIM=4) → `up_efficiency`/`down_efficiency`/`transmitted_efficiency`/`reflected_efficiency`/`energy_closure`, a real 2D silicon-on-insulator grating coupler at 1.55um (telecom C band), N_PERIODS=20 fixed.

- Real MEEP FDTD, not a self-written EM approximation — same "use the real accepted solver" call made up front here that mug only reached after its v1→v2 pivot off self-written thermal FD onto OpenFOAM. **The `meep` PyPI package is a squatted/unrelated stub** (imports fine, contains no simulation code at all) — the real package is conda-forge-only (`pymeep`, nompi build), needing its own standalone image (`Dockerfile.meep`, `condaforge/miniforge3` base) exactly like TORAX's hard version-pin forced a standalone image rather than a pip add to an existing one.
- **`gym_schema.py`'s own `CANDIDATE_TRIAGE` table had flagged this row "harness fit: UNKNOWN... per-call cost profile is genuinely unconfirmed either way"** — now measured directly, not assumed: low fidelity (resolution=10 px/um) ~1.26-1.31s/candidate (~43 credits, normalized to airfoil-low's 1-credit anchor), medium (resolution=20) ~3.60-3.81s/candidate (~123 credits) — both include the 2 real MEEP runs a single candidate needs (see below). No JIT-compile tax the way TORAX/JAX-Fluids/Warp domains have — repeat calls in the same process showed no warm/cold speedup — so `harness_fit="subprocess-per-candidate"` is confirmed, same shape as VMEC++/XFOIL/mug, not TORAX's.
- **Two real MEEP runs per candidate, not one**: a single monitor can't cleanly separate "forward launched power" from "reflected power" at one point, so each candidate first runs a calibration pass (the same waveguide with NO grating, for a clean input-power reference) then the real grating pass — MEEP's own standard normalization technique, not invented here.
- **A real physical sanity check confirms the setup isn't buggy, found by running it rather than assuming**: `energy_closure` (up+down+transmitted+reflected, should land near 1.0 for a real energy-conserving FDTD run) came out 1.078 at low resolution and 1.015 at medium — converging toward 1.0 as resolution increases, exactly the direction real FDTD numerical error should move, not a coincidence.
- Validity is the same character as mug's, not VMEC++'s: no non-convergence failure mode exists (a fixed-simulated-time FDTD run always completes), so `ok=False` only ever means a structurally invalid design (etch depth exceeding waveguide thickness, non-positive geometry, duty cycle outside (0,1)) — checked before ever calling MEEP.
- **Scope of this FIRST pass, deliberately**: oracle + `gym_schema.py` wiring only (direct user choice, weighed against full A/B/C/D parity with the other 5 domains) — dataset/training/viewer followed in the two sessions below. `wg_thickness_um`/period/duty-cycle/etch-depth is a real, standard silicon-photonics grating-coupler parameterization, but a genuine 2D-cross-section simplification (no lateral confinement) — a future 3D version is real future work, not attempted here.

**Follow-up: real 3080-row dataset (`generate_photonics_dataset.py`) + two genuinely hard targets found, not invented (`photonics_targets.py`)**

- 100% hit rate, 3080/3000 rows, 364s wall-clock (28 parallel workers, low fidelity) — confirms the earlier single-candidate cost measurement scales cleanly; no failures at all, matching the module's own prediction that `ok=False` only happens on a structurally-invalid design (none were sampled here since the generator only ever emits physically valid combinations).
- Five literature-grounded seed archetypes (`canonical_630nm`, `full_etch`, `shallow_etch_weak`, `thin_soi_150nm`, `near_bragg_reflective`) each perturbed, mixed 50/50 with full-range uniform sampling.
- **`near_bragg_reflective` confirmed as a real hard/adversarial region, not just a hypothesis**: mean `reflected_efficiency` 0.361 across that archetype's 281 rows vs. 0.026-0.104 for every other archetype, with individual rows up to 0.99 — and the single worst row in the ENTIRE 3080-row dataset (`reflected_efficiency`=0.998) also falls in this same narrow period band (~0.25-0.33um), independently reached via uniform sampling too, not just the seeded archetype. Real physics: grating period near lambda/(2·n_eff) couples predominantly into backward (Bragg) reflection instead of radiating.
- **One hypothesis from the oracle's own docstring corrected by the real data**: `full_etch` was expected to leak power mainly downward into the substrate (removing the etch asymmetry that biases scattering upward); the actual dataset shows the opposite dominant loss channel — `full_etch`'s mean `reflected_efficiency` (0.467) is actually the HIGHEST of any archetype, higher even than `near_bragg_reflective`'s own (0.361), while its mean `down_efficiency` (0.273) is lower than `canonical_630nm`'s (0.556). Kept as a real, reported correction rather than silently fixing the docstring's prior guess.
- **The literature-canonical design is not actually the best one in this space for pure up_efficiency** — a real, checkable finding: `canonical_630nm`'s own best row only reaches `up_efficiency`=0.457, while plain uniform sampling found designs up to 0.774 (thicker waveguide ~0.32-0.34um, larger period ~0.50-0.57um, larger duty cycle/etch than the canonical shallow-etch recipe). Consistent with the canonical recipe being optimized in the literature for FIBER-mode-matched coupling efficiency at a specific angle, not for this oracle's simpler "total upward flux" metric — a real reason for the gap, not evidence the oracle is wrong, but a legitimate reason a search method needs to actually search rather than start-and-stop at the textbook point.
- **A genuinely hard multi-objective target, found by querying the dataset rather than assumed**: requiring `reflected_efficiency`<0.03 AND `down_efficiency`<0.15 simultaneously is satisfied by only 371/3080 rows (12%), and the best `up_efficiency` among THOSE rows is just 0.127 — a 6x gap versus the 0.774 unconstrained best. Suppressing both loss channels while keeping useful up-coupling is a real, measured tradeoff in this 4-dim space, not a constructed difficulty; captured as `photonics_targets.HARD_CLEAN_DIRECTIVITY`.
- `photonics_targets.py` adds three named `gym_schema.TargetTask`s for future steerability/search evals, same role as `p1_report.py`'s fixed VMEC target: `EASY_HIGH_UP_EFFICIENCY` (the dataset's own best row, a sanity baseline), `HARD_CLEAN_DIRECTIVITY` (the joint-constraint finding above), `HARD_LOW_REFLECTION_NEAR_BRAGG` (low reflection specifically within the adversarial period band).

**Full generative pipeline (cVAE/GAN/diffusion) + steerability eval + live viewer — A/B/C/D bar closed**

- `train_photonics_{cvae,gan,diffusion}.py` reuse `train_cvae.py`/`train_gan.py`/`train_diffusion.py` unchanged (`n_nfp=0`, same no-aux shape as TORAX's own trainers, not mug's categorical-column case — all 4 photonics params are continuous). No LOG_TARGET_NAMES needed: all 5 targets are physically bounded to ~[0, 1.2], nothing spanning orders of magnitude the way Q_fusion does. All three trained clean on the real 3080-row dataset (300 epochs each, tiny MLPs, ~11K-13K params).
- `eval_photonics_steerability.py` (adapted from `eval_airfoil_steerability.py`, aux handling dropped) confirms real validity across all three architectures: cVAE 95.8%, GAN 98.6%, diffusion 98.6% (72 real MEEP calls each, 12 random anchors).
- **The project's own repeated cross-domain finding (GAN > Diffusion > cVAE on steering signal) replicates on a 7th domain**: mean correct-steering-direction rate across the 4 real physical targets (excluding `energy_closure`, a diagnostic, not an independent design axis) — GAN 74.3%, Diffusion 73.3%, cVAE 68.1%. Same ranking as VMEC++/airfoil/TORAX/mug, GAN's generator param-matched to the others as usual.
- **`up_efficiency` confirmed as this domain's own hardest-to-steer target, consistently across architectures** — cVAE's correct-direction rate on it (51.4%, a near coin-flip) is its worst of any target by a wide margin; GAN/diffusion do much better (76.7%/76.5%) but still not their best target. Consistent with the earlier dataset finding that `up_efficiency` depends on a non-obvious combination of all 4 design params rather than one dominant knob (recall: the literature-canonical design wasn't even close to the dataset's own best `up_efficiency` row).
- `photonics_physics_service.py` + `/photonics` viewer page: live MEEP FDTD in the browser, not a lookup table or surrogate — every slider move triggers a real 2-run simulation (debounced ~350ms) via the `physics-photonics` compose service, drawing the actual simulated 2D cross-section (waveguide + real grating tooth rectangles, to scale) alongside the 5 live efficiencies. Verified directly in Chrome: the canonical seed reproduces the exact numbers from the original single-candidate smoke test, and the `near_bragg` seed reproduces the adversarial finding live (`reflected_efficiency`=0.941, `energy_closure`=0.999).
- `Dockerfile.meep` extended with CPU torch + fastapi/uvicorn (same reasoning as `Dockerfile.torax`'s own additions) so one container can run real MEEP oracle calls AND load a trained checkpoint in the same process — needed by both the steerability eval and the physics service.

**Dataset scaled 3080 → 18,053 rows** (direct user question: "how much data do we have... should we be generating more"). At 3080 rows this was the smallest dataset of any domain in the project both in absolute size AND density (770 rows/dim vs. 1,500-2,800 rows/dim for VMEC++/airfoil/TORAX/mug) despite having the cheapest, 100%-hit-rate oracle of any domain — a real, checkable mismatch between "how much this domain COULD generate" and "how much it HAD," not a judgment call. Topped up with `generate_photonics_dataset.py --target-count 14920 --medium-fraction 0.15`: 14,973 new rows accepted, 99.9-100% hit rate throughout, 2705s (~45 min) wall-clock — matches the original run's measured 0.12-0.18s/attempt cleanly at 5x the scale. `photonics_fidelity.json` (new, parallel to the existing `photonics_source.json`) now tracks which tier scored each row (15,843 low / 2,210 medium, ~12.2% medium — close to the requested 15%, the difference being the original 3080 rows were backfilled as 100% low) since low/medium have real, different, measured numerical-error characteristics (energy_closure error ~7-8% vs. ~1-2%) a model reading this dataset should be able to condition on. Final density: 4,513 rows/dim — now the DENSEST dataset per dimension of any domain in the project, not just no-longer-the-thinnest. Generative-model checkpoints/steerability eval retraining on the full 18,053-row set (was 3080) — in progress as of this entry, numbers to follow.

**Real field visualization added to the viewer** (direct user feedback: viewer only showed a flat 2D cross-section with no way to see anything beyond the summary efficiencies) — `photonics_oracle._run_sim` now optionally captures a DFT (frequency-domain) field monitor for `mp.Ez` at the same `fcen` the flux monitors already use, NOT a raw time-domain snapshot (which would show near-zero after the pulse decays — the DFT integrates the field's own steady-state frequency component throughout the run, the physically correct technique, same idea as the flux monitors' own DFT machinery). Only requested by `photonics_physics_service.py` (`capture_field=True`) — the dataset-generation harness (`worker_fn`) never pays the extra cost. The viewer renders `|Ez|^2` as a log-scaled heatmap (intensity spans ~3+ orders of magnitude) in the field's own real coordinate system, with the silicon structure outlined on top — the grating's position relative to the field extent is an EXACT constant (`DPML_SRC_GAP_UM + CALIB_TAIL_UM = 1.5um`) derived from the oracle's own cell layout, not fitted. Verified directly in Chrome: the canonical design shows a clean diagonal radiation lobe pattern (light diffracting up/down off the grating, as expected); the `near_bragg` design shows a visually obvious standing-wave pattern concentrated near the input with almost no radiation lobes — a real, physically distinct field signature matching its `reflected_efficiency=0.941` number, not just a different bar-chart value. The genuinely 2D nature of this domain (no lateral confinement simulated at all, see the oracle's own docstring) was surfaced directly rather than papered over with a decorative 3D extrusion.

**Real-world framing + rigor pass** (direct user request: "I don't know what we're actually trying to optimize... bring the framing and context here up to a similar level" as the other domains, then, after a casual literature comparison read as an overclaim: "you're saying our evaluation/simulation produces meaningfully wrong numbers for a known domain?"):

- Published a primer explaining the real device (a grating coupler is one of two standard ways to get light on/off a silicon photonics chip), the real 3-priority objective (maximize `up_efficiency`; keep `reflected_efficiency` low because back-reflection destabilizes the driving laser, a real failure mode, not generic loss; keep `down_efficiency` low because it's permanently wasted power), and grounded "what good looks like" against real published numbers (uniform gratings ≈54-73% fiber-coupled, apodized ≈83-86%).
- **A casual side-by-side of our dataset's best `up_efficiency` (0.774) against those literature fiber-coupling numbers read as an overclaim once directly challenged** — correctly caught by the user. The two quantities are NOT the same axis: literature numbers are fiber-coupled efficiency at a tilted angle (~8-10°, chosen specifically to dodge the near-Bragg back-reflection this domain's own `near_bragg_reflective` archetype found) with a fiber-mode overlap integral folded in; our `up_efficiency` is total upward power at normal incidence with no angle filter and no mode overlap. A mismatch between them is a metric-definition difference, not evidence either simulation is wrong — this distinction wasn't stated clearly enough the first time and needed direct correction.
- **Four independent, real validation checks assembled in response, not just reassurance**: (1) a known-zero-case test — feeding the oracle a "grating" with zero-width grooves (duty_cycle≈1.0, physically identical to a plain waveguide, no scattering mechanism at all) returns `transmitted=1.0012, up=0.00008, down=0.00035, reflected=0.0` against the theoretically exact answer (1, 0, 0, 0) — 0.16% error, decisive evidence the flux-accounting logic (the calibration-run subtraction scheme underlying every number this domain reports) isn't systematically buggy; (2) MEEP's own official documentation reproduces analytic diffraction-grating theory to within 0.4-2.1%, the same order of magnitude as this oracle's own 1-8% energy-closure error, not orders of magnitude worse; (3) an independently published paper (Lomonte, Lenzini & Pernice 2021, real full-text read via PDF, not just an abstract) uses 2D MEEP FDTD with the IDENTICAL four-quantity accounting scheme (up/down/slab-leakage/back-reflected Poynting flux monitors) this oracle arrived at independently — real methodological corroboration; (4) literature confirms the up/down split is a genuinely design-sensitive quantity, not one with a single correct answer — published designs range from 80%up/8.7%down to 1.7%up/86%down depending on tuning, with the buried-oxide thickness (interference between direct-upward and substrate-reflected-then-upward light) as the dominant lever.
- **That last check surfaced a real, previously unflagged scope gap**: `BOX_THICKNESS_UM` is a fixed constant (2.0μm) in `photonics_oracle.py`, never exposed as a design parameter or swept, despite the literature identifying it as one of the more sensitive levers on exactly the up/down split this domain's primary objective cares about. Added to the primer's "what's out of scope" list and this log rather than silently noted — real future work (a 5th design parameter), not done here.
- Primer published as an artifact (grating-coupler cross-section diagram with the 4 real energy paths labeled, literature comparison table, the 3 named hard/easy targets reframed in plain engineering terms, the validation section above, sourced footnotes) rather than left as chat-only explanation, so it's a durable reference the way the other domains' EXPERIMENT_LOG framing already is.

**v2: PARAM_DIM 4→6, apodization + variable buried-oxide thickness + real fiber-mode-overlap target** (direct user follow-up: "I would love apodization and fiber-mode overlap and variable buried-oxide thickness... give us a lot more good variation and make it a more interesting optimization challenge" — a deliberate expansion BEFORE heavy optimization work, not scope creep found along the way). A breaking schema change, not additive — the v1 4-param/5-target dataset (18,053 rows) and its 3 generative-model checkpoints archived as `*_v1_4param_*` rather than silently overwritten (same discipline as every other domain's dataset-regeneration warning).

- **Apodization**: `duty_cycle` (one scalar) replaced by `duty_cycle_start`/`duty_cycle_end`, linearly tapered across the 20 teeth — the standard literature technique (matches Lomonte et al. 2021's own "linearly diminishing the FF from 85% to 25%"), not invented. `duty_cycle_start==duty_cycle_end` recovers v1's uniform grating exactly as the degenerate case.
- **Variable buried-oxide thickness**: `box_thickness_um` (v1's own fixed 2.0μm constant, the exact gap the v1 validation work flagged) promoted to a real 6th design parameter, range 0.5-3.0μm.
- **A real fiber-mode-overlap target, `fiber_coupling_efficiency`** — and a real debugging story worth keeping, not just the final answer: the FIRST implementation evaluated the radiated beam via MEEP's near2far transform at a physical 15μm fiber standoff distance, matched against a flat-tilted-plane-wave Gaussian fiber mode. Caught as wrong by a sanity check, not inspection: an apodized design (which the literature says SHOULD improve fiber coupling) instead collapsed the overlap by >30x versus a uniform design (0.017 vs. 0.46) — physically implausible enough to investigate rather than accept. Root cause confirmed directly: at 15μm from a ~12.6μm-wide grating aperture, the beam is nowhere near the far field (Fraunhofer distance ≈ aperture²/λ ≈ 100μm for this geometry) — it still carries real wavefront curvature a flat-phase model can't represent, and that curvature matters far more for a near-normal-incidence beam (the apodized case) than a strongly-tilted one (the uniform case), explaining the lopsided collapse. **Fixed by evaluating the overlap directly at the grating's own aperture instead** (no propagation at all) — which is also literally what apodization is designed toward in the literature (Lomonte et al.'s own "mode profile AT ITS BEAM WAIST"). Re-tested: uniform 0.75, apodized 0.69 — both plausible, comparable, no collapse. Cheaper too (reuses the same DFT-field technique as the viewer's heatmap, one 1D line instead of a separate near2far monitor).
- `fiber_coupling_efficiency = up_efficiency × mode_overlap_fraction` (matches Lomonte et al.'s own decomposition) is enforced `<= up_efficiency` by construction — verified as a real invariant across every test case (uniform/apodized/thin-box/thick-box), not just assumed.
- Per-call cost essentially unchanged (1.27s low / 3.62s medium, vs. v1's 1.26-1.31s / 3.60-3.81s) — the aperture-plane DFT line adds negligible cost, confirming it was the right implementation choice on performance grounds too, not just correctness.
- Two new seed archetypes added to `generate_photonics_dataset.py`'s existing five: `apodized_literature` (Lomonte et al.'s exact recipe, period=0.83μm, adapted to our 20-period grating vs. their 50 — genuinely underperforms in our simpler non-self-imaging setup, `fiber_coupling_efficiency`≈0.001, kept as-is rather than tuned to look good, a real finding that transplanting a recipe without its own supporting design tricks doesn't automatically work) and `thin_box_interference` (box_thickness_um=0.7, probing the up/down-split sensitivity the v1 validation work found).
- Viewer (`/photonics`) and `photonics_physics_service.py` updated for all 6 parameters (two duty-cycle sliders, a box-thickness slider) and the new `fiber_coupling_efficiency` bar; verified live in Chrome — apodized_literature's poor real numbers display correctly and consistently (fiber_coupling_efficiency still `<=` up_efficiency even in this weak case).
- Fresh 20,000-row v2 dataset generation launched (`--medium-fraction 0.15`, same as v1's own top-up); generative-model retraining and steerability eval to follow once it completes — numbers not yet in this log.

**v2 dataset generated: 20,018 rows, 99.3% hit rate, 4704s (~78 min)** — real analysis, same rigor as v1's own:

- **`fiber_coupling_efficiency <= up_efficiency` holds for all 20,018 rows, zero violations** — the internal consistency invariant from the implementation's own construction, now confirmed at full dataset scale, not just the 4 hand-picked smoke-test cases.
- **Apodization has NOT yet beaten a well-chosen uniform design on raw fiber-coupling efficiency at this dataset's scale** — a real, reported (not favorable-looking) finding: best uniform row reaches `fiber_coupling_efficiency`=0.661; best apodized row (duty_cycle_start/end differing by >0.15) reaches 0.653, essentially tied. Plausible reason, not yet confirmed: this domain's N_PERIODS=20 is short compared to the 50-70 periods real apodized designs in the literature use to gradually reshape the beam — apodization's real advantage may need more periods than this domain's fixed constant currently allows to show up. Kept as an honest result, not tuned to look better.
- **The joint "clean + high-coupling" constraint got real relief from the added parameters**: requiring `reflected_efficiency`<0.03 AND `down_efficiency`<0.15 simultaneously is satisfied by 1,864/20,018 rows (9.3%, similar to v1's 12%) with best `fiber_coupling_efficiency`=0.531 among those — but that's 80% of the unconstrained best (0.661), a MUCH smaller relative gap than v1's equivalent (0.127/0.774=16%, a 6x gap). Apodization/box-thickness genuinely opened up better jointly-good regions the 4-param space couldn't reach, not just added noise dimensions.
- **A real self-correction, worth keeping**: a first pass computed the linear correlation between `box_thickness_um` and up/down directionality across the whole dataset and got r=-0.04 — read initially as "no real dependence," which would have contradicted the literature-grounded reasoning that motivated adding this parameter in the first place. Binning `box_thickness_um` within one fixed design family (`canonical_630nm`'s own perturbation cluster) instead of across the whole heterogeneous dataset revealed a real, single-hump RESONANCE underneath the coincidentally-flat linear trend: mean directionality rises from ~0.31 (box=1.0-1.3um) to a peak of ~0.366 (box=2.0-2.1um), then falls back to ~0.27-0.32 above 2.9um — a real, physically-motivated Fabry-Pérot-style interference effect, not the "no effect" a naive linear-correlation check would have concluded. Caught by checking a binned/grouped view before trusting a single summary statistic, the same "verify from source, not summary" discipline this project's own header lesson names. `HARD_BOX_THICKNESS_RESONANCE` (`photonics_targets.py`) targets landing inside this measured peak specifically.
- `photonics_targets.py` rebuilt for the new 6-target order: `EASY_HIGH_FIBER_COUPLING` (dataset's own best row), `HARD_CLEAN_FIBER_DIRECTIVITY` (the joint-constraint finding above), `HARD_LOW_REFLECTION_NEAR_BRAGG` (unchanged in spirit — near_bragg_reflective's 1,423 v2 rows still average `reflected_efficiency`=0.372, more than double any other archetype), `HARD_BOX_THICKNESS_RESONANCE` (new — landing inside the measured resonance peak, not just anywhere in the box_thickness_um range).
- Generative-model retraining (cVAE/GAN/diffusion) on the full v2 dataset launched; steerability eval numbers to follow once complete.

**v2 retraining + steerability eval complete** (`train_photonics_{cvae,gan,diffusion}.py`, 300 epochs each on the 20,018-row/6-param/6-target dataset; `eval_photonics_steerability.py --n-anchors 12 --k-validity 6 --k-steer 3 --step-std 1.0`, `--out-tag photonics_v2_{cvae,gan,diffusion}`, real MEEP low-fidelity re-simulation of every steered candidate, no proxy scoring):

| model | validity_hit_rate | selectivity | mean correct_direction_rate (6 targets) |
|---|---|---|---|
| cVAE | 0.931 | **0.861** | 0.692 |
| GAN | 0.917 | 0.759 | **0.702** |
| diffusion | **0.958** | 0.815 | 0.690 |

- **The v1 "GAN > diffusion > cVAE" ranking does NOT clearly replicate on v2** — a real, reported (not favorable-looking) finding, not the result I was expecting to write down. On v1's simpler 4-param/5-target space GAN was unambiguously best across validity, selectivity, and direction-following; here each model wins on a different axis (diffusion best validity, cVAE best selectivity, GAN best mean direction-rate, and only by 0.01 over the other two — within noise at n_anchors=12). Plausible reason, not confirmed: the richer 6-param/6-target space (apodization + box-thickness resonance) may reward GAN's mode-seeking less now that "good" designs are more numerous and less concentrated in one narrow basin, but this hasn't been tested directly (e.g. by rerunning v1's own dataset/checkpoints with n_anchors=12 to rule out this just being a seed-count artifact of the eval itself, not a real architecture-vs-domain effect).
- Per-target detail worth keeping rather than just the summary: `up_efficiency` and `reflected_efficiency` steer cleanly for all three models (correct_direction_rate 0.79-0.95); `energy_closure` and `down_efficiency` are the hardest to steer for every model (0.45-0.65) — plausibly because both are downstream/coupled consequences of the other 4 targets rather than independent axes a latent-space nudge can isolate. `fiber_coupling_efficiency` (the new v2 target) steers unevenly: cVAE 0.758, GAN 0.625, diffusion 0.528 — the newest, most nonlinear target (product of `up_efficiency` and a mode-overlap term with its own resonance structure) is also the one with the widest spread across architectures, consistent with it being a genuinely harder steering target than the four "physically-averaged" channel efficiencies.
- Raw JSON: `output/eval_photonics_steerability_photonics_v2_{cvae,gan,diffusion}.json`.

**Direct user follow-up ("test whatever you feel we need... anything that might work is good")**: implemented the first of the two remaining named directions. Read the REAL official `constellaration.optimization.augmented_lagrangian` + `augmented_lagrangian_runner.run` source directly (not just the settings docstrings this time) and found it differs from both the docstring's own claims and this project's hand-rolled `ngopt_alm_p3.py` in ways worth stating precisely:
- **Per-constraint penalty parameters (vector rho_i), grown conditionally**: `rho_i <- min(rho_max=1e8, 2*rho_i)` only if `max(0,c_i) > 0.5 * max(0,c_i_prev)` (insufficient progress on THAT constraint specifically), else unchanged. Our version grows one global scalar `rho *= 1.15` unconditionally every outer iter regardless of progress -- explains why rho exploded to 1e12 in ngopt_v1/v2 while some constraints were still genuinely improving.
- **Growing per-outer budget** (`budget_initial` -> `budget_max` via `budget_increment` each outer iter), not a constant `budget_per_outer` forever.
- **Explicit `oracle.suggest(x_best)`** injected into the ask stream every outer iteration, on top of `param(init=x_best)`.
- **Correction to our own earlier reading**: the `bounds_reduction_factor=0.95` docstring turned out to be vestigial -- `update_augmented_lagrangian_state` only ever does `bounds = max(bounds_min, state.bounds)` unless a caller explicitly passes a shrunk value, and `augmented_lagrangian_runner.run` never does. Bounds are actually held CONSTANT at `bounds_initial` for the whole run in the real implementation -- "shrinking trust-region bounds" was never real behavior to reproduce. Kept our own proven stall-triggered widening logic instead.
- **Not grafted on** (explicit scope cut): the official code reparametrizes the search space by an infinity-norm spectral scaling per Fourier mode before optimizing (`compute_infinity_norm_spectrum_scaling_fun`) -- skipped, real lift for uncertain payoff, noted as a possible future lever if this run also stalls.

Implemented as `scripts/ngopt_alm_p3_official.py`, smoke-tested clean (10/10 converged, no errors). Launched `official_v1`: seeded from the best available point in the whole project (`output/omnigenity_seed2_anchor.npy`, 2/5 constraints already passing, smoke-tested worst_violation=0.42), 150 outer x budget 40->140 (+6/outer), 28 workers.

**Result: 8th independent confirmation of the same wall, via genuinely different mechanics this time.** Trajectory: outer 0=0.4227 -> 10=0.3104 -> 20=0.2802 -> 30=0.2708 -> 40=0.2674 -> 50=0.2648 -> 60=0.2635 -> 70=0.2633. Per-constraint rho hit the 1e8 cap on 4/5 constraints by outer 30 (qi, mirror_ratio, flux_compression, vacuum_well all failing the official "improved by >=50%" progress test almost every iteration once close to this point -- in practice not meaningfully gentler than unconditional growth once a constraint is genuinely stuck, just delayed by ~1 outer iteration per doubling). Unlike ngopt_v1/v2/omnig_v1's hard flat stalls, this one shows a **smooth, decaying, asymptotic crawl** rather than a dead stop -- a real qualitative difference in optimizer behavior from the mechanics fix -- but the asymptote itself (~0.263, converging toward but clearly not reaching 0) landed in the same place as `ngopt_omnig_v1`'s hard stall (0.2805) on the identical seed. Killed at outer 70 (`docker stop`) once outer 60->70 showed <0.001 movement.

**Updated consolidated conclusion**: the official ALM mechanics (per-constraint conditional rho, growing budget, explicit incumbent-suggestion) measurably change the *shape* of convergence (smooth asymptote vs. hard stall) but not the *destination* -- both land within 0.26-0.28 of full feasibility from the best seed found in the whole project. This is now 8 independent method/seed combinations, spanning optimizer internals (persistent NGOpt/CMA), starting-point diversity (5 real/constructed seeds), the official omnigenity construction recipe, and now the official ALM update rule itself, all converging to materially the same qualitative outcome. The one concretely untried lever from the official recipe is the infinity-norm spectral reparametrization of the search space itself (`compute_infinity_norm_spectrum_scaling_fun`) -- explicitly not attempted here, real engineering lift, uncertain payoff given how consistently everything else has landed in the same place. The other remaining direction (genuine multi-objective/Pareto search rather than scalarized ALM descent) is unlikely to add much beyond what `best_worst_violation` (already tracking the max of all 5 per-constraint violations every iteration across 8 runs) has already shown: the frontier this project can reach from real, physically-motivated starting points does not cross into all-5-simultaneously-feasible territory using local search of any tested kind.

**Direct user pushback, and it was correct: "people have gotten past it, so it should be possible."** Right -- the paper's own Table 5 reports 0.0 constraint violation for exactly this ALM-NGOpt recipe on P3. Went and fetched the actual published settings (arxiv:2506.19583 §A.4.1) rather than continuing to guess from the pip package's dataclass defaults, and found the real, quantitative, almost certainly-sufficient explanation for all 8 prior stalls: **the paper's NGOpt budget per outer iteration k is `min(20_000, 1500 + 300*k)`** -- starting at 1,500 real VMEC evaluations and growing to 20,000 per outer step, run on a 96-vCPU machine for 15-24 hours (order 10^6 total real evaluations for one ALM-NGOpt run). Every one of our 8 attempts used a per-outer budget of 40-140 -- **10-500x less compute per attempt than the paper's own winning recipe at the same outer-iteration index.** The paper's own reported settings also differ from the pip package's dataclass defaults in two more ways worth recording: `rho_i^0=10` (not 1), `penalty_parameters_increase_factor=5` (not 2), `constraint_violation_tolerance_reduction_factor=0.8` (not 0.5, i.e. LOOSER than the package default, growing rho less readily per-constraint), and trust-region bounds that genuinely DO shrink geometrically (`delta_0=0.33`, `gamma=0.95/outer`, floored at `delta_min=0.05`) -- confirming our own earlier "bounds_reduction_factor is vestigial" finding was correct for the *pip package's* generic runner specifically, but the paper's actual run clearly does shrink bounds somewhere, so this new script implements that shrink directly rather than relying on the (apparently unused-in-the-real-run) package mechanism.

Implemented as `scripts/ngopt_alm_p3_paper.py` (forked from `ngopt_alm_p3_official.py`): paper's exact budget schedule/rho/tolerance numbers as CLI defaults, monotonic bound-shrink (`bound_mult *= 0.95/outer`, floored) replacing reactive stall-widening (disabled by default here since the paper's recipe doesn't use it). Smoke-tested clean. Launched `paper_v1` from the same best-available seed as `official_v1` (`omnigenity_seed2_anchor.npy`), 100 outer iterations, 28 workers. **Estimated wall-clock: ~5-6 days** (back-of-envelope: budget schedule sums to ~1.42M real VMEC calls total across 100 outer iters at this schedule; ~10s/call / 28 workers ≈ 141 hours) -- by far the largest single compute commitment this project has made toward P3, but a direct, honest test of whether the wall really is compute-budget-limited (as the paper's own success implies) rather than a genuine structural dead end (as the previous 8-attempt "consolidated conclusion" section above suggested too hastily -- that conclusion is now understood to have been about search TECHNIQUE at a roughly fixed, badly under-scaled compute budget, not about the true reachability of P3 feasibility). Checkpointed every outer iteration, so resumable/killable without losing progress. Result to follow -- will report real intermediate numbers as they come in rather than waiting for completion, given the multi-day runtime.

---

## P3 was mis-specified for the entire project — corrected 2026-09-26

**`paper_v1` is stopped.** It ran 6 days / **680,300 real VMEC++ evals** and stalled at
`worst_violation=0.2036` (low fidelity). It was not stopped because ALM-NGOpt failed. It was
stopped because it was optimizing **the wrong problem**, and had been since the beginning.

### What P3 actually is (verified against the installed package, not recollection)

`constellaration.problems.MHDStableQIStellarator`:

* **Multi-objective**: minimize `(-minimum_normalized_magnetic_gradient_scale_length, aspect_ratio)`.
* **Scored by HYPERVOLUME of a SET of feasible designs** in that 2D space. `evaluate()` takes a
  **`list[SurfaceRZFourier]`** — you submit a Pareto front, not one design.
* Calls `ConstellarationSettings.default_high_fidelity()` **unconditionally**.

The paper (arXiv:2506.19583) decomposes it "into multiple single-objective problems by treating
**the aspect ratio as an inequality constraint**", A* ∈ {6, 8, 10, 12}, each "seeded from
**rotating ellipse** configurations", 15–24h per instance on 96 vCPU. Reported violations:
**{0.104, 0.00130, 0.0, 0.00210}** — three of four essentially feasible.

The leaderboard is real and solved: top entries ~0.974 hypervolume. arXiv:2608.28224 reached
**0.9763** by L-BFGS-refining the existing public top-5 and sampling the 2D MDS subspace those ten
solutions induce — and states its own limitation plainly: *"Our refinement method is local by
construction: it inherits the basin it starts in and **requires solutions worth refining**."*

### What we were doing instead

1. **No aspect-ratio constraint** — the search had a free direction to wander in.
2. **A single point, not a front** — even a perfectly feasible single design scores poorly on hypervolume.
3. **Low-fidelity search oracle** vs. a scorer hardcoded to high fidelity — and `fidelity_check.py`
   already measured that gap at **~0.017 on exactly the active constraints**.
4. **Wrong seed** — an omnigenity fit, not a rotating ellipse.

### Evidence the old basin was a dead end

Spread analysis over all 680k rows (sampled 1-in-20):

* Every candidate sat within **0.018** of the seed, against `||seed|| = 1.06` — a ball of radius
  **1.7%** of the design's own scale. Nothing ever left it.
* Only **3 of 90** coefficients had std > 0.001.
* **PCA effective dimension 2.4** (PC1 alone 64% of variance). 680k evals explored a ~2D slice of a
  90-dim space.
* Cloud center crept out monotonically (0.0024 → 0.0165 over outers 0→62) while spread about the
  center *shrank* — a fixed-size trust region (`bound_mult` floored at 9.0 since outer 36) dragging a
  rigid bubble downhill, not exploring.

Final incumbent violated **four of five** constraints: `qi` 0.00163 (≤0.000316, **5.2× over**, and the
binding one), mirror 0.2996 (≤0.25), flux_compression 1.0797 (≤0.9), vacuum_well −0.0168 (≥0); only
`iota/nfp` 0.2996 passed. This is consistent with the long-standing finding above that the low-`qi`
region and the region satisfying the other constraints barely overlap.

**Correction to an earlier claim in this session:** the active pair was reported as
mirror_ratio/flux_compression with "qi comfortably satisfied." That was an index-order misread —
`qi` was the binding constraint throughout.

### Corrective work (`scripts/ngopt_alm_p3_instance.py`, `scripts/rotating_ellipse_probe.py`)

`rotating_ellipse_probe.py` validated the paper's seeding recipe end-to-end over
A* × elongation × nfp. Findings:

* Round-trip through `initial_guess.generate_rotating_ellipse` +
  `smooth_and_set_max_mode_numbers(b, 4, 4)` into the 90-dim layout works; `aspect_ratio` measures
  **exactly** at the requested A*, so the sixth constraint is active-at-equality from outer 0.
* **nfp=2 dominates** — nfp 3/4 inflate flux_compression 3–15×.
* **A\* = 6 is fragile**: VMEC++/QI rejects every elongation except 1.5, and only at nfp=3
  ("Minimum of B is at the boundary").
* Chosen seeds: **A\*=6** (elong 1.5, nfp 3, worst 1.7314) · **A\*=8** (elong 2.0, nfp 2, **0.6013**)
  · **A\*=10** (elong 3.0, nfp 2, 0.6402) · **A\*=12** (elong 4.0, nfp 2, 1.2242).

These start **far worse** than paper_v1's 0.204 incumbent. That is the point.

**Trust region re-sized for exploration, not polishing.** The seeds have only **7 of 81** free
coefficients nonzero (mpol=1 shape zero-padded into mpol=4/ntor=4), so the search must grow modes up
from exactly zero. `sigma0` 0.0008 → **0.004**; `bound_mult` 60→9 becomes **25→5**, keeping the
paper's `delta_min/delta_0 = 0.05/0.33` ratio. Half-width therefore runs 0.100 → 0.020 versus
paper_v1's 0.048 → 0.0072.

**Hardware reality:** 32 cores vs the paper's 96 → roughly **45–70h per instance**, so the four run
**sequentially**, not in parallel. `a8` launched first (best seed) to validate the widened trust
region before committing the rest.

**Finalists must be re-validated at high fidelity** before any feasibility claim — the scorer uses it
unconditionally and it reads ~0.017 worse.

### Sequencing

A (reproduce the paper's protocol) is deliberately first, not as the destination but because both
alternatives need what it produces. Reparametrization (the landscape *is* badly conditioned — the 2.4
effective dimensions is evidence) is a multiplier on a working search and unmeasurable without a
feasible reference point. An RL / oracle-call-minimization framing needs a seed population of
successes and a reward that isn't near-universally infeasible; this project's prior learned-generative
attempt (VAE + latent diffusion) produced **0/160 converged, worse than the 29/480 baseline**, with
latents diverging to |z|≈2031. Per arXiv:2608.28224, the learned/latent layer works *on top of* a
population of good designs. We have none. A produces the first ones.

**Abandon-A criterion:** if all four instances stall at 0.1–0.2 the way `paper_v1` did — i.e. the
paper's own recipe does not reproduce here — then the problem is genuinely our landscape, and
reparametrization becomes the priority.

---

## The whole search program has been gradient-free, and that is the bottleneck — 2026-09-27

### Full inventory, measured

**981,285 designs with complete physics metrics**: 822,600 real VMEC++ evals we generated across 19
runs (96.7% converged) plus the 158,685 shipped dataset designs. **Zero are feasible**, so the
benchmark score has been exactly **0.0** for the project's entire history. Snapshot artifact:
`https://claude.ai/code/artifact/3fc82c16-bbda-49f7-85dd-a64e957b97f3`

### The finding that reframes everything

| run | evals | best official worst-violation |
|---|---|---|
| **ngopt_v1** | **11,200** | **0.0917** |
| ngopt_v2 | 14,000 | 0.0965 |
| ngopt_v3_seed14nfp4 | 6,000 | 0.1522 |
| **paper_v1** | **680,300** | **0.2036** |
| *(shipped dataset)* | *158,685* | *0.2031* |
| a8w / a6w / a10w (whitened) | 21.8k / 24.8k / 21.8k | 0.3283 / 0.3368 / 0.3444 |

**The project's best design came from an 11,200-eval run and beat the 680,300-eval run by 2.2x.**
More gradient-free compute stopped buying anything long ago. Only **36 designs out of 981,285** get
below 0.10, and every one comes from the early small runs.

An earlier claim in this session — "NGOpt never beat the dataset" — was **wrong**; it was based on
`paper_v1` plus the recent lanes only, missing `output/ngopt_alm_p3/`. `ngopt_v1`/`v2` beat the
dataset by ~2x.

### DATA LOSS: the best design is unrecoverable

`ngopt_v1_results.jsonl` rows contain only
`[converged, loss, measured_targets, objective, outer, violations, worst_violation]` — **no
`params`** — and it is the only one of 19 runs with **no checkpoint file**. The 0.0917 design's
boundary coefficients are gone; only its metrics survive. Best *recoverable* design is `ngopt_v2`'s
0.09653 (`ngopt_v2_checkpoint.json` has `x_best`). Every script written since stores `params` per row
plus a per-outer checkpoint.

### What blocks feasibility (113,669 sampled converged designs)

`qi` is the worst constraint in **52.4%** of designs, `edge_magnetic_mirror_ratio` in **44.1%** —
together **96.5%**. flux_compression 1.7%, vacuum_well 1.6%, iota 0.2%.

Best recoverable design's five violations, all within 0.10 of their bounds:
`qi +0.0917` (0.000662 vs 3.162e-4) · `mirror +0.0899` · `fluxcomp +0.0663` · `vwell +0.0248` ·
`iota −0.1501` (satisfied). A=8.287, L_gradB=3.666.

### Corrected dataset claim

The long-standing log claim that qi needs "1-1.5 orders of magnitude past anything in the real
dataset" is **wrong**. **169 of 158,685** dataset designs meet the qi bound (best 6.1e-5, 5x better
than required). The real obstacle is non-overlap: of those 169, **1** satisfies iota, **0** mirror,
5 flux_compression, 9 vacuum_well; their worst-of-the-other-four is min 0.41, median 0.80. Both
directions stall near 0.4 — we approach with qi bad and the rest fine, the dataset's qi-feasible
designs have the reverse. Saved best-first as `output/qi_feasible_seeds.npy`.

### Results that DO hold from the A/B work

**Whitening is real and measured.** Per-coefficient sigma and trust-region width scaled by each
coefficient's dataset std (540x dynamic range; 9 of 81 coefficients carry 90% of variance). Controlled
A/B on identical seed/A*/budget: `a8w` reached 0.4279 at outer 1, which flat `a8` needed until outer
3-4 to match — **~2.5x fewer outer iterations**, at the cost of 12-15% of evals to rejected geometries.
It preconditions a gradient step too, so it carries into L-BFGS. `output/coef_scales.npy`.

Everything else from that push was negative: the A* decomposition **leaks** (every instance drifted
outside its own box — A*=6 to 7.25, A*=8 to 10.38, A*=10 to 11.90 — because `qi` dominated the
worst-violation that `x_best` tracks), and all three whitened lanes stalled at 0.33-0.38 with qi
binding and rho in the millions.

### B2 (omnigenous-field parameterization) was assessed and rejected

`_generate_initial_guess(targets)` turns out to be **literally just a rotating ellipse** —
`make_rotating_ellipse` on `aspect_ratio`, `max_elongation`, `rotational_transform`, `n_field_periods`.
It ignores `x_lmn` and `modB_spline_knot_coefficients` entirely. The omnigenity information enters
*only* via `_refine_sample`, an inner NGOpt-against-VMEC fit at ~5 min/candidate that parallelizes
internally (~2 concurrent on 32 cores → order 24 candidates/hour vs 3,500/hour now). Nested
optimization at 150x the cost. Also note `quasi_isodynamicity_residual` requires a `BoozerOutput`, so
qi cannot be evaluated without solving VMEC — there is no cheap-qi shortcut anywhere.

An intermediate claim that B2 would cost one VMEC call per eval was **wrong and retracted** before
anything was built on it.

### Current direction: L-BFGS with FD gradients (`scripts/lbfgs_refine_p3.py`)

arXiv:2608.28224 topped the leaderboard at **0.9763** by replacing its evolutionary optimizer with
"local gradient based L-BFGS", gradients "in parallel using a forward, two-point finite-difference
stencil straight through the solver", starting from the existing public top-5 — and states the
limitation: the method "requires solutions worth refining". `output/lbfgs_seeds.npy` now holds 40
distinct such designs (worst 0.0965-0.16, deduped at 1e-5).

FD is sound here **because `fidelity_check.py` proved low-fidelity VMEC++ is bit-for-bit
deterministic** (two independent re-evals identical to 17 significant digits; single-threaded per
`VmecSettings.max_threads`). No noise floor. Cost: 81 free coefficients → 82 parallel evals per
gradient ≈ 30 s on 32 cores, so hundreds of iterations is **hours, not days**.

Phase 1 minimizes `sum_i relu(v_i)^2`; on the first feasible design phase 2 switches to maximizing
`(1 + L_gradB) * (20 - aspect_ratio)` — the actual scored quantity — with a stiff feasibility penalty.
Optimization runs in whitened coordinates. No A* box: aspect ratio is an objective in the real
problem, and the paper's boxes are its own decomposition device.

### Scoring, now implemented (`scripts/p3_front.py`)

`_score` = hypervolume of **feasible designs only** in (−L_gradB, aspect_ratio) vs reference
**(1.0, 20.0)**; `is_feasible` requires all five normalized violations ≤ **1e-2**;
`evaluate()` takes a **list** and calls `default_high_fidelity()` unconditionally. Single-point
contribution is `(1 + L_gradB) * (20 - A)`. **Density is worthless** — dominated points add exactly
zero; only genuine trade-offs count. `--validate` re-runs front members at high fidelity for an honest
number, since search runs low fidelity (~0.017 optimistic).

---

## First optimizer-driven improvement since ngopt_v2: minimax SQP — 2026-09-27 (later)

**NEW PROJECT BEST: worst_violation 0.09653 -> 0.092661** (low fidelity), **0.097115** at high
fidelity. Saved as `output/project_best.npy`. Still **score 0.0** — feasibility needs <= 0.01.

### Method: minimax SQP (`scripts/minimax_p3.py`)

Feasibility is a MAX condition, so scalarizing is wrong. Each iteration solves

    min t   s.t.  v_i + g_i . d <= t  (i=1..5),   ||d||_2 <= Delta

`p-norm L-BFGS` (p=8) stalled at 0.0965 after 13 gradients; sum-of-squares was worse still, driving
f down 2.6165e-2 -> 2.4602e-2 while worst went the WRONG way 0.09653 -> 0.11186.

**All five constraint gradients come free** from the same 82-eval stencil that previously produced
one scalar gradient — 5x the information at identical oracle cost.

**Proof the method is doing its job:** at the optimum the three active constraints are driven to
near-equality — qi +0.091519, mirror +0.092525, fluxcomp +0.092682 (spread 0.0012, from an initial
spread of 0.0094). Equalizing active constraints is precisely the signature of a true minimax
optimum.

### SIX configuration errors, all traceable to ONE unpropagated measurement

`fd_diagnostic.py` measured the objective's usable scale at **~1e-2 whitened units** (consecutive-
gradient cosine 0.91 between h=1e-2 and 5e-2; only 0.53 between 1e-3 and 1e-2; **negative (-0.14)**
between 1e-4 and 1e-3). Every part of a gradient method must respect that scale. They were fixed one
at a time as each surfaced instead of being derived together:

1. `fd_step=1e-3` — 20x too small, descending a half-random direction.
2. sum-of-squares surrogate — optimized the wrong quantity (see above).
3. 60s batch timeout — silently zeroed gradient components; the IDENTICAL deterministic base point
   gave fd_fail 0/81 and 7/81 in two runs. Fixed at 300s -> 0/81 thereafter.
4. Line-search ladder fixed at (1, .5, .25) — the LP saturates the trust region, so the smallest
   step ever tried was 0.25*delta, never reaching the valid scale. Now 9 geometric points down to
   fd_step/2.
5. **Trust region bounded in L-inf, not L2** — the LP drives all 81 coordinates to their bound, so
   `|d|inf=0.3` means `||d||_2=2.65`, i.e. **130x fd_step**. Measured: t_pred=-0.94 (absurd) and all
   large trials failed VMEC outright. Delta is now an L2 budget converted internally to the box.
6. **Trust region could only shrink.** The textbook `actual > 0.5*predicted` ratio test never fires
   when the linear model overpredicts by orders of magnitude, so delta ratcheted down and terminated
   AT THE FLOOR WHILE DESCENDING at 2e-4/iteration. Now keyed on where the winning step sat on the
   ladder — a direct observable that does not require a calibrated model.

Each of these initially looked like "the method doesn't work." None were.

### Seed diversity was an illusion

`output/lbfgs_seeds.npy` (top 40 by violation) had median pairwise whitened distance **2.08**, all
nfp=2, all A~8.43, all worst 0.0965-0.0997 — **40 samples of one basin**. Selecting on "best
violation" implicitly selects one basin. `output/diverse_seeds.npy` stratifies best-per-(nfp x
aspect-ratio bucket) across our runs, checkpoints AND the dataset: 23 seeds, median distance
**15.50**, nfp 1-5, A 6.97-14.96.

### Corrected: the high-fidelity penalty is smaller than assumed

> **SUPERSEDED 2026-10-05 — do not cite this.** n=1, conditioned on the design
> having converged, and measuring the wrong statistic. The paired n=22 measurement
> (see "How much the cheap oracle lies" at the end of this file) gives |shift|
> median 0.00954 and **max 0.05363 = 5.4× the feasibility bar**, with a signed
> median of −0.0007. The error is variance, not a "penalty": it cannot be carried
> as a margin and cannot be calibrated away. The L_gradB improvement noted below
> is real and general (17/22 designs, up to +194%) but it means our *objective*
> was also mis-measured, not that high fidelity is benign.

Measured on the new best: low 0.092682 -> high 0.097115, a gap of **0.0044**, not the ~0.017
previously carried. L_gradB also *improves* at high fidelity (3.979 -> 4.697), raising the
hypothetical hv contribution 57.6 -> 65.9.

### Honest assessment of the ceiling

The gradient method extracts roughly **4%** from a basin before the trust region legitimately
collapses. Reaching feasibility from 0.093 needs a **90%** reduction. If all 23 diverse seeds yield
similar ~4% gains, the best lands near 0.089 and **none becomes feasible**. The 23-seed sweep is
running because it is cheap and one basin may behave differently, but it is not expected to produce
a feasible design. Local refinement is not the tool that closes this gap.

---

## Diagnostics: ~50,550 evals were being discarded (fixed) — 2026-09-28

**Caught by the user asking whether trajectories were being retained.** They were not.
`minimax_p3.py` as originally written persisted only a per-iteration trace summary and a
single best-design `.npy`. Every individual evaluation — 91 per iteration, ~50,550 across 22
runs — was thrown away.

This repeats the `ngopt_v1` data loss documented earlier the same day (that run stored no
`params`, which is why the project's all-time best design at 0.0917 is permanently
unrecoverable). The script was written **after** that entry was logged. Persisting the
optimizer's path while discarding the boundaries it evaluated is exactly backwards: the
trajectory is incidental, the designs plus their physics are the durable asset.

**Now persisted per run:**

* `<tag>_results.jsonl` — every evaluation: 90-dim `params`, all eleven `measured_targets`,
  the five `violations`, `worst_violation`, `hv_contribution`, `nfp`, plus `iter` and `kind`
  (`stencil` | `linesearch`). Non-converged rows retained.
* `<tag>_jacobians.npz` — the **5 x 81 sensitivity matrix per iterate**,
  d(violation_i)/d(coefficient_j) in whitened units, with `z`, `v`, `free_idx`, `scales`,
  `nfp`. Previously discarded entirely, and the most reusable by-product of the whole
  exercise: usable for surrogate fitting, conditioning analysis, and determining which
  coefficients actually move which constraint — independent of any optimizer.

Verified on restart: 82/82 rows written with all fields on the first stencil batch.

## Did we break the Pareto wall? No — we walked down it

**We did not break through or sidestep it in any way that helps the score.**

1. **Active-constraint equalization IS the wall.** At every converged point the minimax solver
   drives the active set to equality — qi +0.091519, mirror +0.092525, fluxcomp +0.092682,
   spread 0.0012 from an initial 0.0094. That is the local Pareto frontier of the constraint
   trade-off by definition: no direction improves the worst without another rising to meet it.
   Reaching it validates the solver AND confirms we are standing on the frontier.

2. **The gains are descent ALONG the frontier**, 0.09653 -> 0.072328, not through it.

3. **Part of the gain is a sidestep that costs score.** Aspect ratio is correctly unconstrained
   (it is objective #2), so the optimizer raised it to make the physics constraints easier:
   d4 A=11.60 (hv potential 42.8), d1 A=16.11 (hv 29.7), versus the A~8.43 seed (hv 56.9).
   d1 bought a 51% violation reduction by nearly doubling aspect ratio, halving what the design
   would be worth if it ever became feasible. Screening seeds are now ranked partly on
   (1+L_gradB)*(20-A) rather than violation alone.

4. **The underlying non-overlap is untouched**: 169 of 158,685 dataset designs meet the qi
   bound, **zero** satisfy the other four. Nothing produced so far is evidence those regions
   intersect.

**The non-uniform part is the remaining hope.** Basin reductions range 4% (d0) to 69% (d4), and
screen seed 1 dropped 65.6% in 14 iterations. The frontier height varies by basin; if some
basin's local frontier sits near 0.02 rather than 0.07, feasibility is reachable there. That is
what the 54-basin screen tests.

## Two claims I adopted and then had to retract — 2026-09-30

Both were stated confidently in this log or in the artifact and both are wrong. Recording them
because the pattern is identical: a single run, a plausible mechanism, no replication.

### 1. The hypervolume-floor descent rule DID NOT REPLICATE

**The claim.** Adding a hard floor on measured hypervolume contribution to the minimax step
(`--hv-mode floor`) dominates the unconstrained rule on both axes. Basis: one controlled A/B on
screen basin s32 — `none` converged at 0.050484 (hv 29.6), `floor` reached 0.032098 (hv 33.3)
and was still descending at the iteration cap. 36% better violation and 12% better hv. I made
it the default.

**The replication.** Paired arms on 6 screened basins spanning L∇B 2.94–9.92, identical seed,
budget, δ schedule and worker count, arms run back-to-back on the same machine:

| basin | L∇B₀ | none | floor | floor vs none | hv none | hv floor |
|---|---|---|---|---|---|---|
| 32 | 2.94 | 0.050484 | 0.032098 | **−36.4%** | 29.6 | 33.3 |
| 13 | 5.25 | 0.097839 | 0.100747 | +3.0% | 71.0 | 71.1 |
| 21 | 6.88 | 0.083593 | 0.084535 | +1.1% | 68.4 | 69.2 |
| 37 | 7.27 | 0.086448 | 0.086448 | 0.0% | 68.0 | 68.0 |
| 4 | 7.70 | 0.214788 | 0.209144 | −2.6% | 92.2 | 92.7 |
| 9 | 9.92 | 0.086895 | 0.092689 | +6.7% | 88.9 | 90.5 |

**2 wins, 1 tie, 3 losses, median effect slightly negative.** s32's −36.4% is still unexplained
and is now the outlier, not the rule.

**What survives** is much smaller and worth keeping: the floor protects a little hv *reliably*
(ahead in 5/6 basins, +0.1% to +12%) at a violation cost of 0–6.7%. A small symmetric trade-off,
not free upside. Default reverted to `none`; the table is in `minimax_p3.py --help` so the
reverted conclusion cannot quietly return.

**The mechanism I offered was also wrong.** I explained the floor as preventing an hv collapse,
citing −52%. That figure came from `deep32`, a different run. This experiment's own control arm
(`hv_none`) degraded only −8.7%, in line with everything else. I had conflated two runs to
manufacture a mechanism for an effect that turned out not to exist.

**Also retracted:** `hv-mode weighted` stalls outright, and the reason is a units error, not
physics — `t` lives on the violation scale (~0.07) while hv is ~32, so any weight large enough
to matter lets the hv term dominate the minimax objective entirely.

### 2. "Starting violation barely predicts final violation" — WRONG, corr = +0.73

I generalized this from two memorable outliers (d0 started best and moved least; d4 started at
0.2324 and finished best). Across the full 54-basin screen the correlation between starting and
final worst-violation is **+0.73**. Starting point is the dominant predictor, as one would
expect. Diverse seeding still helped, but through the *residual* variance around a strong trend,
not because the trend was absent. The claim as written appears in `run_screen.sh`'s header
comment and overstates the case there too.

---

## Current frontier problem: the two things we want are in different designs — 2026-10-01

Ranking all 71 refinement tags that have retained metrics makes the real obstacle explicit.
Score is hypervolume of *feasible* designs only, single-point contribution (1+L∇B)(20−A):

| | best worst-violation | hv if feasible |
|---|---|---|
| near-feasible leader `floor2` | **0.03127** | 33.2 |
| best high-hv candidate `rp9_none` | 0.08408 | **89.6** |
| `s23` | 0.35701 | 99.5 |
| `s29` | 0.17547 | 92.8 |

Everything close to feasible is worth little; everything worth a lot is far from feasible. The
leader bought much of its descent by raising A to 12.885, which is precisely the axis the score
penalises — so its own success mechanism caps its payoff.

`floor2` is a dead end for depth: `floor2` and `floor3` started from the same point with 6×
different δ₀ and both stalled at exactly 0.031 with three constraints tied. The earlier d4 ladder
likewise returned 0.072328 bit-identically on re-run. `rp9_none` is the best joint point and has
had only 30 iterations.

**Running now** (`run_hv_ladder.sh`): 3-round restart ladder × 70 iterations on `rp9_none`,
`rp21_none`, `s29`, `rp4_none` with `--hv-mode none` (floor cost rp9 6.7%). rp9 needs an 8.4×
violation reduction versus the leader's 3.1×, but the leader's gradient is provably zero and
rp9's is not. Observed per-basin reductions were 6–71% (median 30%), so neither is comfortable.

## The exhaustion rule never fires, and the real lever was the unconstrained objective — 2026-10-04

### Exhaustion: 15 rounds, strictly monotone, no termination

The restart-until-bit-identical protocol was run on the leader (`floor2`) for fifteen rounds,
each re-seeded from the best EVAL of the previous round (not its `_best.npy`, which records a
worse design in 62 of 72 runs). Every single round returned a strictly better design:

| round | best worst-violation | round | best worst-violation |
|---|---|---|---|
| 1 | 0.030701014326020522 | 9  | 0.029408305874562668 |
| 2 | 0.030545782491734785 | 10 | 0.029343259158415957 |
| 3 | 0.030480247526839532 | 11 | 0.029053937948113300 |
| 4 | 0.030304771598560393 | 12 | 0.028936433692405840 |
| 5 | 0.029731429675224370 | 13 | 0.028771499796710058 |
| 6 | 0.029622197995104190 | 14 | 0.028653277596992766 |
| 7 | 0.029563368164009445 | 15 | 0.027873 (in flight) |
| 8 | 0.029443631784031420 |    |  |

So the stopping rule I designed **does not stop**. It fired exactly twice in this project, on
`rp9_none` and `rp21_none`, and both of those were being re-seeded from the wrong point — with
harvested seeding `rp9_none` went 0.085362 -> 0.082744, i.e. progress was available and the
"exhausted" verdict on it is RETRACTED. (`rp21_none` and `s29` held up; harvested seeding is NOT
a universal win and must not be reported as one.) `s32` behaved the same way: six rounds, strictly
monotone, -7.0e-5/round, heading for ~0.048. Killed as hopeless for feasibility.

Rate on floor2 is -1.3e-4/round at ~165 min/round, so the bar is ~140 more rounds ~ 16 days of
the whole box for ONE design. **I tried to fit an asymptote and it is not identifiable.** Fitting
w_inf + C exp(-r/tau) on prefixes gives w_inf = 0.0235 (8 rounds), 0.0285 (10), 0.0278 (12),
0.0269 (14) with tau swinging 32.7 -> 8.2 -> 17.3 and residual 1.1e-4, which is the size of one
round's step. The estimate is dragged by each new round instead of predicting it. **No claim
either way about whether floor2 has a floor above 1e-2.**

### Two measurement errors caught before they became claims

1. A first pass reported **91 feasible designs**. Recomputing all five official violations
   directly from `measured_targets` across 991,855 evals gives **0**. The 91 were P1/P2 rows whose
   stored `worst_violation` field is computed against a different constraint set. Never trust that
   field across lanes; recompute. (Conventions verified against the installed scorer source:
   `(0.25-iota)/0.25`, `(log10(qi)+3.5)/3.5`, `(mirror-0.25)/0.25`, `(fluxc-0.9)/0.9`, `-vw/1e-1`.)
2. The qi gap is **log-normalized**. Reading 0.0287 as "2.9% away" understates it 7x: it means
   qi residual must fall from 3.98e-4 to 3.43e-4, i.e. **-13.8%**.

Actual remaining work at the leader: qi **-13.8%**, edge mirror ratio **-1.8%**, flux compression
-0.12%; iota and vacuum well satisfied with 13.6% and 9% of unused margin.

### The lever: aspect ratio is an OBJECTIVE, so the minimax never controlled it

P3 minimizes `(-L_gradB, aspect_ratio)` subject to five constraints. Aspect ratio is therefore
never in the constraint set, and `minimax_p3.py` lets A float wherever descent leaves it. Result:
**all 991,855 of our evals with worst<=0.05 sit in A in [12.17, 13.10]**. The high-A region is
unexplored by construction, not by evidence.

Within that same neighbourhood (n=36,152 evals, worst<=0.05):

```
spearman(A, qi violation)     = -0.669     spearman(A, iota)  = +0.472
spearman(A, mirror violation) = -0.091     spearman(A, fluxc) = +0.546
spearman(A, WORST violation)  = -0.650     spearman(A, vwell) = +0.708
```

Raising A buys down exactly the two constraints that bind and charges it to the three with unused
margin. Same sign at every quality cut (worst<=1.0: -0.641; <=0.2: -0.421; <=0.1: -0.662).

Added `--aspect-min A` to `minimax_p3.py`: a SIXTH pseudo-constraint `(A_min - A)/A_min` in the
LP/Jacobian/candidate-selection only. `official_violations()` is left untouched and every
persisted `worst_violation` stays the scorer's 5-vector, because ~1M rows on disk and every
harvest in this project read that field. A unit test of the 6-row LP caught a hardcoded `5` in
the constraint-matrix assembly that would have silently dropped the new row.

### One iteration changed the structure of the problem

`asp_smoke`, seeded from the leader, `--aspect-min 14`:

```
it=0  A=12.894  official=0.028653   iota -0.1360  qi +0.0287  mirror +0.0286  fluxc +0.0113  vwell -0.0899
it=1  A=13.074  official=0.031897   iota -0.1465  qi +0.0319  mirror +0.0096  fluxc +0.0069  vwell -0.0887
```

A +0.18 in aspect ratio put **mirror and flux compression both under the 1e-2 bar**. Four of five
official constraints satisfied, and the three-way conflicting active set that the minimax was
built to handle collapsed to a **single binding constraint, qi**. The move on mirror (0.0286 ->
0.0096) is far larger than its -0.091 correlation predicted.

**Caveat, stated up front: the official worst got WORSE at it=1 (0.028653 -> 0.031897) and qi
itself got worse.** The bet is that qi as a lone binding constraint is tractable in a way a
three-way conflict is not; that is NOT yet demonstrated. One iteration is one iteration.

`run_aspect_ladder.sh` now maps achievable official worst against imposed aspect floors
13.5 / 14 / 15 / 16, with the read-out fixed in advance, to find the LOWEST A admitting a feasible
design. The trade is correct while the feasible set is empty — the scorer returns exactly 0.0 then,
so any feasible design beats the leader, and A can be walked back down from a feasible point
afterwards. It is bounded: A>=20 contributes zero hypervolume.

Score remains **0.0**. Zero feasible designs in 991,855 evaluated.

---

## THE SEARCH HAS BEEN MINING A FIDELITY GAP — 2026-10-05

**This is the most consequential negative result in the project and it invalidates
standing conclusions, not just today's run.** Read this before trusting any
low-fidelity number anywhere above.

### What happened

The aspect-floor lever (previous section) produced the project's first designs
satisfying all five official constraints — `asp_a13.5`, official worst 0.006549,
A=13.5548, 104 feasible evals, a 5-point front. At **low fidelity**. Verified
against the installed scorer, `MHDStableQIStellarator.evaluate()`:

| design | low-fid official worst | high fidelity |
|---|---|---|
| `asp_a13.5` best | 0.006549 | **VMEC++ did not converge** |
| `asp_a13.5` #2 | 0.007144 | **VMEC++ did not converge** |
| `asp_a13.5` #3 | 0.007602 | **VMEC++ did not converge** |
| `ex_floor2_r21` (1M-eval leader) | 0.026563 | **VMEC++ did not converge** |

Not infeasible. **Unresolvable.** The scorer cannot evaluate these boundaries, and
a design it cannot evaluate contributes nothing. Score remains **0.0**.

### The harness was exonerated first, and that is the only reason this is a result

Three alternative explanations were killed before concluding anything:

1. **Batch abort.** The first attempt passed 8 candidates to one
   `problem.evaluate()` call, which loops internally and propagates the first
   non-convergence — one bad boundary destroyed the batch and produced no data.
   `verify_feasible_official.py` now evaluates one design at a time and records
   non-convergence as an outcome. *My bug, not physics.*
2. **Wrong settings path.** Hypothesis: the scorer's
   `ConstellarationSettings.default_high_fidelity()` is harsher than the oracle's
   `VmecPresetSettings(fidelity="high_fidelity")`, and the project's one
   successful high-fidelity measurement (2026-09-27, low 0.092682 → high 0.097115)
   went through the gentler path. **Checked field-for-field: 0 differing fields of
   12.** They are the same settings. That 2026-09-27 success was simply a
   different design that happened to resolve, and it never licensed the general
   inference drawn from it.
3. **Broken harness.** Four ConStellaration dataset designs through the identical
   `problem.evaluate()` call: **4/4 converged** (scores 0.0, feasibility
   0.86–2.30 — correctly infeasible). `check_highfid_harness.py`. The call works;
   our boundaries are the problem.

### Mechanism, and why it indicts the method rather than the luck

`minimax_p3.py` optimises **81 free Fourier coefficients with nothing penalising
high-order content or resolution sensitivity**. ~1M evaluations of hard descent
against a coarse solver is precisely how one obtains boundaries that exist only at
coarse resolution. This is mesh dependence, and the ordering is the tell: the
*three best* low-fidelity designs all fail, and so does the leader. **The better a
design looks at low fidelity, the more suspect it now is.**

### The reasoning error, stated plainly

Low-fidelity search was justified on `fidelity_check.py`: VMEC++ at `low_fidelity`
is bit-for-bit deterministic to 17 digits, and the high-fidelity metric *penalty*
is small (0.0044 on the then-best design). Both facts are true. **Neither is the
relevant property.** Determinism makes finite-difference gradients sound; it says
nothing about whether the scorer can evaluate the result. A small metric penalty
was measured on designs that *converged*, so it is conditioned on exactly the event
that fails here — a survivorship artifact. "Low fidelity is reliable" and
"low-fidelity optima are admissible" were treated as one claim. They are two, and
only the first was ever tested.

The aspect ladder's "first feasible design" is that error cashing out. The lever
did exactly what it was built to do; the thing it optimised was not the benchmark.

### Running now

`survey_highfid_convergence.py` — high-fidelity convergence RATE across the
inventory, stratified by aspect ratio × low-fidelity worst violation, sampled
first-per-cell rather than best-per-cell (best-per-cell would bias the survey
toward the over-optimised designs whose resolvability is the question). Parallel
via the oracle, which is legitimate *because* of the 0-of-12 settings check above.

Pre-registered read-out:
- **flat rate** → the whole inventory is unusable and the oracle must change
- **rate falls as worst-violation falls** → the search itself destroys
  resolvability; every future run needs a convergence guard, not a better lever
- **rate falls with aspect ratio** → the aspect lever is specifically harmful and
  the sixth constraint needs a resolvability companion

### The fix is viable: high fidelity IS bit-for-bit deterministic

`fidelity_check.py` — the basis of every gradient run in this project — issues
`low_a`, `low_b`, `high`: **two** low-fidelity re-evals and exactly **one**
high-fidelity eval. So the 17-digit determinism result that justifies finite
differences was never tested at the fidelity that scores, and one evaluation
cannot test determinism. `fidelity_check_high.py` closes that gap, on dataset
control boundaries (ours cannot be used — they do not converge at high fidelity,
which is the finding above; determinism is a property of the solver, not the
design):

| control | determinism | high | low | ratio |
|---|---|---|---|---|
| d0 (nfp=5) | **BIT-IDENTICAL**, all 7 metrics | 442.2 s | 35.8 s | 12.4× |
| d1 (nfp=2) | **BIT-IDENTICAL**, all 7 metrics | 403.9 s | 82.2 s | 4.9× |

So FD gradients are sound at high fidelity: no noise floor, no lower bound forced
on the step size `h`, and `--fidelity high` (already an argument of
`minimax_p3.py`, no new code) is a genuine drop-in rather than a trap.

**Cost caveat, stated because the numbers invite over-reading.** Those six evals
ran concurrently on a box at load ~40 and the figures are batch wall-time, so they
are upper bounds on single-eval latency and the 12.4×/4.9× spread is contention
noise rather than a measurement of the ratio. Trustworthy claim: **roughly
5–12×**, ~400 s/eval under load. At 82 evals per gradient that is ~20 min per
iteration on 32 workers, so a 40-iteration run is most of a day — one honest run
per day, versus ~1M cheap evals that produced nothing scoreable.

**The guard is intrinsic.** A boundary the scorer cannot resolve returns a failed
eval, which `minimax_p3.py` already persists as `converged: false` and excludes
from candidates and from `best`. Searching at high fidelity makes the artifact
unreachable by construction — no penalty term, no heuristic.

**New prerequisite for seed selection.** A seed is unusable unless it converges at
high fidelity, and the project's own leaders do not. `eval_seed_pool.py` gained
`--fidelity` for exactly this; it is a gate now, not a diagnostic.

### How much the cheap oracle lies, measured properly (n=22 paired)

The project carried ONE data point on this — 2026-09-27, low 0.092682 → high
0.097115, gap 0.0044, logged as *"the high-fidelity penalty is smaller than
assumed."* That is n=1, it is conditioned on the design having converged, and it
measures the wrong statistic. `eval_seed_pool.py` was run over the 23 diverse
seeds at **both** fidelities (`--fidelity` added for this) and compared paired by
`compare_fidelity_gap.py`. **22/23 converge at high fidelity** (row 20 does not).

| quantity | result |
|---|---|
| worst-violation \|shift\| | median **0.00954 (1.0× the bar)**, p90 0.02844 (2.8×), max **0.05363 (5.4×)** |
| signed median shift | **−0.00068** — essentially zero |
| aspect ratio shift | **0.0000 exactly** (geometric, fidelity-invariant) |
| binding constraint flips | **1/22** (row 21: qi → iota) |
| L∇B (the objective) | understated in **17/22**, median **+9.5%**, max **+193.9%** |

**The error is VARIANCE, not bias.** A near-zero signed median with a 5.4× tail
means the cheap oracle cannot be calibrated — no offset, no scale factor, no
learned correction repairs it. Low fidelity **ranks** designs usefully and
**certifies nothing**: typical error ≈ the entire feasibility margin.

**The active set moves.** Where the binding constraint differs between fidelities,
the low-fidelity gradient aims at the wrong constraint. The minimax solves
`min t s.t. v_i + g_i·d <= t` and is *defined* by its active set, so this is not a
magnitude error — a high-fidelity gate on acceptance can reject a bad design but
cannot repair a wrong descent direction. **This is what makes `--fidelity high`
mandatory rather than a cost/benefit trade.** It also means the aspect lever's
headline mechanism ("collapsed a three-way active set to qi alone") was mechanism
on an active set that may not be the real one.

**The objective was wrong too.** L∇B understated in 17/22, up to 2.9× (row 4:
2.254 → 6.623). Every "hv if feasible" figure in this log is built on
low-fidelity L∇B, including the 2026-10-01 ranking that made `rp9_none` the best
high-hv candidate at 89.6. Those rankings are not trustworthy. Note the sign: real
hv potential is *better* than recorded, even as feasibility is worse.

**A pre-registered read-out that was wrong, and the correction.**
`compare_fidelity_gap.py` originally branched on *median* |shift| vs 1e-2. The
data came back at 0.00954 — **0.95×, a rounding margin** — and it printed "low
fidelity stays usable." Wrong statistic: certifying `worst <= 1e-2` is a claim
about the worst case, so the tail is what must be compared against the bar, and
the tail is 5.4×. The script now tests the tail, reports median/p90/max, and says
explicitly that variance cannot be corrected away. Recording this because
pre-registering a read-out does not help if the registered statistic is the wrong
one.

**Two limits held to.** (1) Survivorship: conditioned on high-fidelity
convergence, so it says nothing about designs that fail outright. (2) Every design
here sits at worst 0.097–0.365, far from the bar. **How the shift behaves AT the
bar is unmeasured, and unmeasurable from our optimised designs because those do
not converge.** No extrapolation to the final approach.

### THE SURVEY: descent is the mechanism, and the frontier is ~0.1

114 designs from `minimax_p3` (228,035 rows scanned), stratified by aspect ratio ×
low-fidelity worst violation, sampled **first-per-cell** not best-per-cell —
best-per-cell would have biased the survey toward exactly the over-optimised
designs whose resolvability is the question. Evaluated at high fidelity through
the oracle, which is equivalent to the scorer by the 0-of-12 settings check.

```
A \ worst      <0.01   0.01-0.05   0.05-0.1   0.1-0.2   >0.2
  0-8            -         -           -        5/6      6/6
  8-10           -         -          0/6       6/6      6/6
 10-12           -         -          1/6       6/6      6/6
 12-13           -        0/6         0/6       2/6      6/6
 13-14          0/6       0/6         0/6       3/6      6/6
 14-100          -         -          6/6       6/6       -
overall 65/114 = 57.0%
```

**The dependence is on the violation axis, not aspect ratio.** Monotone:

| low-fid worst | high-fidelity convergence |
|---|---|
| > 0.2 | **6/6 everywhere — 100%** |
| 0.1–0.2 | mostly 6/6, degrading to 2/6–3/6 at A 12–14 |
| 0.05–0.1 | 7/30 |
| **< 0.05** | **0/18 — zero** |

This is the pre-registered outcome *"rate falls as worst-violation falls → the
search itself destroys resolvability."* **Descent is the mechanism, not the aspect
lever** — aspect ratio is barely a factor. The better a design looks at low
fidelity, the less likely it exists at the fidelity that scores.

**The project's honest frontier is ≈ 0.10**, which is where diverse-pool row 0 sits
(0.10082) and approximately where things stood on 2026-09-27. Everything below
that was the optimiser walking into the unresolvable region — reliably, because
that is precisely where the cheap solver's errors are largest and most
exploitable.

**A binning artifact I reported and then had to correct.** The cell A≥14 /
worst 0.05–0.1 read 6/6, which I flagged as "the only place well-optimised designs
resolve" and went looking for a mechanism. All six designs sit at
**0.0990–0.0999** — pressed against the top edge of the bin, i.e. 0.1 designs that
the 0.10 edge filed as better than 0.1. No high-aspect exception exists; the
pattern is cleaner than first reported. `W_BINS` is now
`[0, .01, .03, .05, .075, .10, .15, .20, inf]` so a bin boundary cannot fake a
feature again.

**Mechanism attribution, from the lane composition:**

```
FAILED:    asp_a13.5 28, deep32 12, rep_s0_floor 6, asp_a15.0 1, asp_a16.0 1, s31 1
CONVERGED (worst<0.2): hl_s29_r1 15, hl_rp21_none_r1 6, hl_rp4_none_r3 6, s36 5, ...
```

Every failure is a **refinement** lane. Everything surviving near the frontier is a
shallower run sitting at ~0.1. Depth of optimisation is the discriminant, which is
the cleanest possible confirmation that the gradient method was mining the gap.

### Baseline non-convergence is ~1 in 20, not zero

Row 20 of the untouched diverse pool fails at high fidelity. So non-convergence is
not purely manufactured by our optimiser — but the contrast stands: **~5% of
untouched diverse designs vs 100% of our optimised leaders** (4/4 tested,
including 3/3 of `asp_a13.5`'s best). Optimisation pressure did not invent the
failure mode; it drove us into it reliably. A high-fidelity run should therefore
expect occasional failed evals as normal rather than as a signal of breakage.

### `scripts/run_highfid.sh`, and the 300-second trap

`minimax_p3.py --timeout-seconds` defaults to **300**. High-fidelity evals measured
**442.2 s and 403.9 s**. Running `--fidelity high` on the default would have timed
out *every* eval, recorded all of them as `converged: false`, and produced a
confident, entirely false "high fidelity doesn't work" result **with no error
raised anywhere**. `run_highfid.sh` sets 1800 s and hard-REFUSES any value below
900 s (tested). The aspect floor is **off by default** there: it produced the
low-fidelity artifact and is unvalidated at high fidelity.

**Running now:** `hf_s0` — high fidelity, 30 iterations, 16 workers, seeded from
diverse-pool row 0, the best design that actually resolves:
**worst = 0.10082** (A=8.4298, L=4.693, binding mirror). That is approximately
where the project stood on 2026-09-27. The ~1M intervening evaluations bought a
number inside the fidelity gap, not physics.

### `hf_s0b`: high-fidelity search is stable, the grind is hopeless, the lever's premise is real — 2026-10-06

First full high-fidelity minimax run. Seeded from `hf_s0`'s iteration-0 stencil
best (the only resolvable starting point available, since every previous project
leader fails at high fidelity).

```
1820 evals, 100% CONVERGED            <- not one failure in 1820
best worst 0.080991 (iter 19)          0 feasible
17.0 h / 20 iterations = ~51 min/iter  (32 workers)
trajectory 0.094011 -> 0.080991 (-13.8%), STILL DESCENDING at the cap
plateaus at iters 3-5, 12-13, 16-18, each broken by a later step
violations: iota -0.19563  qi +0.08099  mirror +0.07772  fluxcomp +0.07676  vwell -0.12406
```

**1. The resolvability guard is intrinsic and it works.** 1820/1820 converged.
Starting from a resolvable point the search never left the resolvable region. This
settles yesterday's open question — low-fidelity descent *drove us out*; the
resolvable region is not empty. Compare 81/82 on the first stencil from the
unoptimised seed, and 0/18 for low-fidelity designs below worst 0.05.

**2. Pure high-fidelity grinding does NOT reach feasibility.** −13.8% per 20
iterations and decelerating. From 0.081 to the 1e-2 bar needs ~87.7% more, i.e.
~280 further iterations ≈ **10 days of the whole box** — and that assumes the rate
holds, which the plateaus and the project's own history (90% of a basin's gain by
iteration 19–27) say it will not. A structural lever is required, not more compute.

**3. THE ACTIVE SET REPRODUCES AT HIGH FIDELITY.** qi/mirror/fluxcomp tied within
0.004 of each other, iota and vwell carrying 0.196 and 0.124 of unused slack. That
is the *same* structure as the old low-fidelity leader. So the aspect-floor
premise — aspect ratio is an unconstrained OBJECTIVE, and raising it buys margin on
exactly those three constraints while iota/vwell absorb the cost — **is valid at
the fidelity that scores.** The lever was previously demonstrated at a fidelity
where its result was fiction; its mechanism was never shown to be fiction.

Note also `best_worst` 0.080991 (true best eval) vs the reported accepted
0.082054 — the stencil-beats-accepted-step pattern holds at high fidelity too
(62 of 72 low-fidelity runs showed it).

**Running: `hf_asp13`** — `--aspect-min 13.5` at high fidelity, 24 iterations,
seeded from `hf_s0b`'s best. This is the direct test of whether the aspect lever
was *pure artifact* or *real mechanism measured at the wrong fidelity*. 13.5 is
deliberately the value that produced the low-fidelity breakthrough, so the
comparison is like-for-like. At low fidelity one iteration of it moved mirror
0.0286 → 0.0096 and fluxcomp 0.0113 → 0.0069; if anything of that order survives
at high fidelity it is worth far more than 280 grinding iterations.

### The fidelity ladder has no usable middle rung

`eval_seed_pool.py --fidelity medium` (`from_boundary_resolution`) over the same 23
seeds, compared paired against high:

| rung vs high | median \|shift\| | p90 | max | active-set flips | cost |
|---|---|---|---|---|---|
| low | 0.00954 (1.0×) | 0.02844 | 0.05363 (5.4×) | 1/22 | <70 core-s/eval |
| **medium** | **0.00813 (0.8×)** | 0.02699 | **0.05450 (5.4×)** | **2/22** | ~96 core-s/eval |
| high | — | — | — | — | ~614 core-s/eval |

**Medium is strictly dominated.** 15% better than low on the median, *identical* in
the tail, *worse* on the active set, and slightly more expensive than low. Its
handoff threshold computes to 0.0813 against low's 0.095 — the same place. Whatever
`from_boundary_resolution` refines, it is not what makes low fidelity wrong.

**Consequence for scheduling.** There is no gradual fidelity ramp available; it is
a two-rung cliff. Low fidelity reaches worst ≈0.095 in minutes, and *everything*
below that costs full price. The ladder therefore optimises only the cheap ~5% of
the journey, which is why per-iteration economics matters more than the schedule.

**Handoff rule, now encoded in `compare_fidelity_gap.py`:** step up when
`worst < k × (this rung's median error)`, k=10. For low that gives ~0.095, which is
independently where the resolvability survey shows convergence collapsing — two
unrelated measurements choosing the same threshold. **k=10 is a judgement, not a
measurement**; the errors are measured, the comfort multiple is not. At k=5 the
handoff would move to ~0.048, already inside the region where low-fidelity designs
stop existing, so k=10 is at least consistent with the independent evidence.

### Dimensionality is the available wall-time lever (measured, untested)

`analyze_jacobian_sparsity.py` reconstructs the real high-fidelity Jacobian from
`hf_s0b`'s iteration-0 stencil — 82 evaluations already paid for, no new compute.
**90% of the squared gradient norm sits in the top 29 of 81 coordinates.**

```
keep 81 -> 82 evals -> 3 waves on 32 workers -> 100.0% of gradient norm
keep 63 -> 64 evals -> 2 waves               ->  99.3%
keep 48 -> 49 evals -> 2 waves               ->  97.1%
keep 31 -> 32 evals -> 1 wave                ->  91.2%
```

Waves, not eval counts, are the wall-time unit: 82 evals on 32 workers is three
waves with the third carrying only 18 jobs. **63 coordinates costs 0.7% of the
gradient and removes a third of every iteration.**

**A hypothesis of mine that this refuted.** I proposed dropping the high-order
`r_cos m=3,4` modes on the grounds that they are where stencil evals fail (the
boundary becomes too sharp for VMEC) and therefore probably contribute little.
Wrong — three of the top six coordinates are exactly those modes: param 41
(r_cos m=4 n=+1) |col|=116.7 is #2, param 84 (z_sin m=4 n=−1) is #3, param 29
(r_cos m=3 n=−2) is #6. **The failure-prone directions are the most important
directions.** That is likely the mechanistic heart of the fidelity artifact:
descent is pulled toward precisely the modes that break the solver. What is
genuinely droppable is the low-order end — r_cos m=0 n=0 at |col|=1.24, z_sin
m=0 n=+1 at 2.22 — near-uniform scalings the normalised constraints barely see.

Caveat recorded in the script: one base point, one basin, column norms are local.
This is a reduction to TEST with a paired reduced-vs-full iteration, not to adopt.

### Killed on this result

- `run_aspect_ladder.sh` rung A≥16.0 — pushing deeper into the highest-aspect,
  most resolution-marginal direction available.
- `run_exhaust.sh` on floor2, at round 22 (0.02681982992351425, 22 strictly
  monotone rounds, never bit-identical). Its own question was already answered
  negatively; it was also refining a design the scorer cannot evaluate.

---


---

## The aspect lever at high fidelity: mechanism confirmed, my test mis-specified — 2026-10-06

`hf_asp13` was meant to be the like-for-like high-fidelity replay of the lever that
produced the low-fidelity `asp_a13.5` artifact. It was not like-for-like, and the
error was mine.

The floor enters the minimax through `search_violations` as one extra normalized
row, `(aspect_min - A)/aspect_min` (`minimax_p3.py:131`). Its magnitude therefore
depends entirely on where the seed already sits:

| run | fidelity | seed A | floor | pseudo-violation at iter 0 | real worst at iter 0 | ratio |
|---|---|---|---|---|---|---|
| `asp_a13.5` | low | 12.894 | 13.5 | **+0.045** | 0.0285 | 1.6x |
| `hf_asp13` | high | 8.408 | 13.5 | **+0.377** | 0.0804 | **4.7x** |

At 1.6x the floor is a pressure the minimax trades against the physics. At 4.7x it
IS the objective and the physics is collateral. `hf_asp13` was not testing the
lever; it was climbing aspect ratio. It behaved exactly as that description
predicts, over three high-fidelity iterations (~80 min each):

| iter | worst | A | iota | qi | mirror | fluxcomp | vwell |
|---|---|---|---|---|---|---|---|
| 0 | +0.080363 | 8.408 | -0.19591 | +0.08036 | +0.07967 | +0.07678 | -0.12402 |
| 1 | +0.090253 | 8.490 | -0.20441 | +0.08945 | +0.07816 | +0.09025 | -0.13049 |
| 2 | +0.137299 | 8.653 | -0.22741 | +0.13730 | **+0.02167** | +0.13604 | -0.14715 |

Killed at iteration 2. **I seeded a 5.1-wide aspect gap and then read the result as
if it were the lever.** Same class of error as the median-vs-tail read-out and the
bin-edge artifact: the instrument was pointed at the wrong quantity, and the number
it returned was perfectly real.

### What the run established anyway

**The aspect -> mirror coupling reproduces at the fidelity that scores.** Mirror fell
0.0797 -> 0.0217, a 3.7x reduction, for +0.245 of aspect ratio. That is the
mechanism the low-fidelity lever ran on, measured at high fidelity for the first
time, on a 100%-converging trajectory.

**It is a trade, not a free win.** qi went 0.0804 -> 0.1373 and fluxcomp
0.0768 -> 0.1360 over the same two iterations. At low fidelity the lever looked like
it bought mirror for nothing; that appearance was the fidelity gap, since qi is the
log-normalized constraint and the one whose low->high shift was largest. The honest
statement is that **aspect ratio buys mirror and charges qi/fluxcomp**, and whether
that trade closes depends on the local Jacobian, not on the lever existing.

### `hf_asp16`: the properly specified test

A seed for this experiment has two requirements that pull against each other, and
`harvest_best.py` satisfies neither, because it ranks by violation or by the
(worst, hv) front and both push toward LOW aspect — aspect is an objective, so every
unit of it is score given away. New script `extract_seed_by_aspect.py` selects on
aspect *and* cross-references the convergence survey, so a candidate is kept only if
the survey actually ran it at high fidelity and saw it converge.

Result: **`hl_s29_r1`, A=15.091, official worst 0.09897, nfp=4, high-fidelity
converging.** Note what this is: the high-aspect corner where the low-fidelity
breakthrough happened, except this design is real at the scoring fidelity. Its
violation (0.099) is the honest frontier, and its aspect leaves hv = 4.9*(1+LgradB)
against the (1.0, 20.0) reference, so feasibility here is worth having.

Floor set to **16.0**: a +0.057 pressure against real constraints at 0.099 — a 0.6x
ratio, gentler even than `asp_a13.5`'s 1.6x, chosen deliberately so a mis-sized floor
cannot be the explanation a second time.

> **Read-out, pre-registered.** The claim under test is the TRADE, not feasibility.
> CONFIRM if mirror falls materially while qi and fluxcomp do not rise enough to
> cancel it, i.e. official worst falls below 0.099. REFUTE if worst rises or stalls
> while aspect climbs, which is `hf_asp13`'s signature at a floor that cannot be
> blamed. Feasibility is not the bar here and must not be claimed without a
> high-fidelity evaluation from the installed scorer.

### The standing lesson, restated

Every one of my errors in this investigation has been **a correct measurement of the
wrong quantity** — the median instead of the tail, a bin edge instead of a feature, a
pseudo-constraint's magnitude instead of its presence. None was a bug; all three
produced clean numbers. The guard is not more care in reading output, it is checking
what the instrument is actually pointed at before it runs.

---

## `hf_asp16`: the lever is REFUTED, and the real blocker is the linear model — 2026-10-06

The properly specified high-fidelity aspect-lever run. 1729 evals, **1729/1729
converged** (third consecutive high-fidelity run at 100%), 570.5 min, terminated by
trust-region collapse: *"local minimax optimum reached"*.

| iter | official worst | A | iota | qi | mirror | fluxcomp | vwell |
|---|---|---|---|---|---|---|---|
| 0 | +0.099117 | 15.091 | -0.26090 | +0.09912 | +0.06779 | +0.09346 | -0.06700 |
| 1 | +0.097970 | 15.169 | -0.26469 | +0.09797 | +0.06526 | +0.09576 | -0.07192 |
| 4 | +0.096356 | 15.230 | -0.26919 | +0.09636 | +0.06908 | +0.09574 | -0.07667 |
| 5 | **+0.093147** | 15.307 | -0.27383 | +0.09308 | +0.07548 | +0.09315 | -0.07754 |
| 6-18 | +0.093147 (flat) | 15.307 | — | — | — | — | — |

**Verdict against the pre-registered read-out: REFUTED.** The criterion was "mirror
falls materially while qi/fluxcomp do not cancel it". Mirror *rose*, 0.0678 ->
0.0755. Total gain was -6.0% in five iterations, then thirteen iterations of exactly
nothing.

### Why the lever did nothing: it never entered the active set

`search` equals `worst` on every printed line. The floor contributes
`(16.0 - 15.09)/16.0 = +0.057`, which sits BELOW the real constraints at 0.099, so
the sixth row was never binding and the LP never saw it. **I sized the floor to be
gentle and sized it into inertness** -- the third variation on the same error
(median-for-tail, bin-edge-for-feature, magnitude-for-presence).

But aspect rose anyway, 15.091 -> 15.307, with the floor inert. **Raising aspect
ratio is the endogenous descent direction**; the optimizer does it unprompted. The
lever was never adding a mechanism, it was re-stating what the gradient already
wanted -- which also explains why `asp_a13.5` looked so effective at low fidelity:
it was taking credit for the search's own preferred direction.

### The actual blocker: the Jacobian is measured outside the trust region

| iter | predicted drop | actual drop | \|d\|inf | fd_step | ratio |
|---|---|---|---|---|---|
| 0 | +0.065017 | **+0.002419** | 0.01111 | 0.02 | **27x over** |
| 5 | +0.043048 | +0.004832 | 0.00478 | 0.02 | 8.9x over |
| 6 | +0.047104 | **-0.011401** | 0.00478 | 0.02 | wrong SIGN |
| 12 | +0.009143 | -0.009615 | 0.00056 | 0.02 | wrong SIGN |

From iteration 6 the LP promises a large drop and the measured step makes things
**worse**. The cause is visible in the table: steps of 0.011 down to 0.0001 against
a 0.02 finite-difference probe. Every high-fidelity gradient this project has
computed was secant-measured over an interval **2x to 200x larger than the step
taken with it**.

And `fd_step=0.02` is an inherited property. It comes from `fd_diagnostic.py`
("everything under ~1e-2 is noise"), which defaults to `--fidelity low` and whose
own header reasons from *low-fidelity* determinism. High fidelity is also
bit-identical (`fidelity_check_high.py`), so there is no noise floor to respect
here and no reason the low-fidelity step size transfers. **Running
`fd_diagnostic.py --fidelity high` at `hf_asp16`'s endpoint** (grad-steps 3e-4 ..
2e-2) to find the real plateau. Note the harness lesson re-earned: the first launch
reported `base point does not converge`, which was `No module named
'constellaration'` -- the `physics` service is not the oracle image, and a failed
eval is indistinguishable from a non-converging design. Use `train`.

### The barrier is real and basin-independent

| run | nfp | A | active set | final official worst | ended by |
|---|---|---|---|---|---|
| `hf_s0b` | 2 | 8.4 | qi, mirror, fluxcomp | +0.080991 | 20 iters, decelerating |
| `hf_asp16` | 4 | 15.3 | qi, mirror, fluxcomp | +0.093147 | local optimum |

Two basins with nothing in common -- different field-period count, aspect ratio
7 apart, independently seeded -- stall within 0.012 of each other at ~8x the
feasibility bar, both at 100% convergence. **This is not a resolvability problem and
not a compute problem.** The "~280 more iterations" projection from `hf_s0b` was
measuring the deceleration of a broken linear model, not a distance to feasibility.

### Two wall-time defects fixed (neither changes a search decision)

1. **Degenerate line-search ladder.**
   `a_min = min(1.0, fd_step/(2*dnorm))` saturates at exactly 1.0 once
   `dnorm < fd_step/2`, and `geomspace(1, 1, 9)` is nine copies of 1.0 -- so all
   nine trial points are BIT-IDENTICAL. That is what the nine-identical-numbers
   trial rows from iteration 10 onward were. Now deduped to the distinct alphas,
   verified all-or-nothing (only a_min=1.0 collapses, and to exactly one point, so
   `win` is 0 either way and the trust-region signal is unchanged). The
   trust-region thirds now index `len(alphas)`, not `args.n_line_search`, because
   the original code's own comment warned that compacting this list shifts them.
2. **`--max-stall N`** -- stop after N non-improving iterations instead of shrinking
   delta by 0.85x until it crosses `delta_min`. `hf_asp16` spent iterations 6-18
   (1183 high-fidelity evals, 6.5 of 9.5 hours) confirming an optimum that was
   unambiguous by iteration 8. Default 0 in `minimax_p3.py` to preserve the
   historical low-fidelity behaviour; default 4 in `run_highfid.sh`, where it is
   always right. `FD_STEP` is now overridable there too, pending the measurement.

**Score of record: 0.0.** Best high-fidelity-admissible design: +0.080991
(`hf_s0b`, A=8.4).

---

## The barrier is NOT the parameterisation, and we are far ahead of the corpus — 2026-10-06

`check_truncation_ceiling.py` (no VMEC++, so free and unconfoundable by the
convergence problem) tested the one hypothesis that `fd_step` cannot address: that
P3 feasibility needs Fourier content outside our `(5, 9)` window, in which case
every run has been optimising against a wall.

**Exonerated by construction.** All 3000 streamed ConStellaration records have
`boundary.r_cos` and `boundary.z_sin` of shape exactly `(5, 9)` -- m = 0..4,
n = -4..+4. The benchmark's own corpus is defined in precisely the parameterisation
`minimax_p3.py` optimises. There is no out-of-window amplitude to miss.

### Where we actually stand against the corpus

| | official worst violation |
|---|---|
| dataset min (best of 3000) | 0.3328 |
| dataset p1 / p5 | 0.4159 / 0.5411 |
| dataset p25 / median | 0.9546 / 1.2587 |
| **our best high-fidelity-admissible (`hf_s0b`)** | **0.0810** |
| dataset designs better than ours | **0 / 3000** |

Our stalled design is **4.1x better than the best of 3000 reference designs**. The
0.081 wall is not underperformance; it is unexplored ground with no nearby example
to learn from. This also retires the framing that the project is "behind" -- it is
past the corpus and stuck on the last factor of 8.

### Which constraint is the wall

| constraint | dataset min | fraction satisfying the 1e-2 bar |
|---|---|---|
| qi | -0.0444 | **0.002** |
| vwell | -1.1086 | 0.051 |
| fluxcomp | -0.7405 | 0.139 |
| mirror | -0.4825 | 0.227 |
| iota | -1.8675 | 0.232 |

**Every constraint is individually attainable**, qi included -- 6 designs in 3000
clear it alone. What is absent from the corpus is the INTERSECTION, which is exactly
consistent with both high-fidelity runs stalling with qi, mirror and fluxcomp
mutually binding. The problem is the joint feasible set, not any single metric.

Caveat: first 3000 streamed records, not a random sample of the full corpus, so the
fractions are indicative and the minima are upper bounds on the corpus best.

### The chain of elimination is now closed

| candidate cause | status | evidence |
|---|---|---|
| harness / scorer bug | ruled out | 4/4 dataset designs converge through the identical call |
| resolvability | ruled out | 1820/1820, 1729/1729, 268/275 converge at high fidelity |
| parameterisation ceiling | ruled out | corpus is the same `(5, 9)` window |
| compute / iteration count | ruled out | both basins reach local minimax optima, not a time limit |
| **the linear model** | **the remaining cause** | LP overpredicts 27x; wrong SIGN from iteration 6 |

And the concrete defect inside that last row is identified: `fd_step=0.02` against
steps of 0.011 down to 0.0001, i.e. a secant measured 2-200x outside the interval it
is used in, with the 0.02 itself inherited from a LOW-fidelity noise measurement
that high-fidelity determinism makes inapplicable. The high-fidelity
`fd_diagnostic.py` re-measurement is in flight; its first point, `h=3e-4 -> |g|=7.17,
nonzero 81/81, fail 0`, already contradicts the "everything under ~1e-2 is noise"
premise that set the step.

**Score of record: 0.0.**

---

## THE OBJECTIVE IS A STAIRCASE. There is no usable gradient — 2026-10-06

`fd_diagnostic.py --fidelity high` at `hf_asp16`'s endpoint (worst +0.093147). This
is the root cause of everything above it in this log.

### The scan: flat treads

`f(x + h e_i) - f(x)` holding CONSTANT as h widens means the function jumped once
and then went flat. It does this in every coordinate scanned:

| coord | df at h | df at wider h | agreement |
|---|---|---|---|
| 0 (real idx 4) | +1.076351e-4 @ 1e-2 | +1.074222e-4 @ 3e-2 | **0.2%** |
| 40 (real idx 44) | +4.589847e-4 @ 1e-2 | +4.490728e-4 @ 3e-2 | **2%** |
| 20 (real idx 24) | +5.618904e-4 @ 3e-4 | +5.665692e-4 @ 1e-3 | **0.8%** |

Below those thresholds df is ~1e-8 to 1e-7, i.e. nil. **Flat treads roughly 1e-3 to
1e-2 wide in whitened units, step heights 1e-4 to 1e-3, and non-monotone** -- coords
20 and 40 both step back DOWN at larger h (coord 40: +4.49e-4 at 3e-2 falls to
+2.95e-4 at 1e-1). `fd_diagnostic.py`'s own docstring predicted this mechanism:
qi runs through a Boozer transform, spline interpolation and bounce-point
root-finding, any of which is piecewise-constant, and "a deterministic staircase
produces gradients that are exactly zero almost everywhere and enormous at the
steps."

### No usable finite-difference step exists at any scale tested

| h | \|g\| | pair cosine | \|g_a\|/\|g_b\| |
|---|---|---|---|
| 3e-4 | 7.1729e+0 | — | — |
| 1e-3 | 2.7654e+0 | 0.7050 (vs 3e-4) | 2.594 |
| 3e-3 | 1.6241e+0 | 0.7398 (vs 1e-3) | 1.703 |
| 1e-2 | 1.2467e+0 | 0.7530 (vs 3e-3) | 1.303 |
| 2e-2 | 1.4942e+0 | **0.8737** (vs 1e-2) | 0.834 |

All 81/81 coordinates nonzero, 0 failures, at every h -- so this is structure, not
noise, and high fidelity is bit-identical so it cannot be noise. Cosine rises
monotonically with h and **tops out at 0.874, never approaching 1**: consecutive
gradients are ~29 degrees apart at the best pair. By the script's own stated
criterion there is no usable FD step in the range probed.

This explains, completely and quantitatively, the LP's 27x overprediction and its
WRONG-SIGN predictions from iteration 6. A direction built from step heights divided
by an arbitrary denominator is not a descent direction.

### RETRACTION: the "basin-independent barrier" was a shared artifact

> **The 2026-10-06 reading of `hf_s0b` (+0.080991) and `hf_asp16` (+0.093147) as
> evidence of a real physical wall is WITHDRAWN.**

Both runs terminated when delta shrank below the tread width. At that point every
probe lands on a flat tread, df is identically zero, the LP sees no available
descent, and `minimax_p3.py` prints `local minimax optimum reached`. **Neither run
reached a local optimum. Both ran out of resolution and misreported it as
convergence.** Two runs stalling in the same place because they fail by the same
mechanism is not two independent measurements of a barrier -- and I read their
agreement as corroboration, which is the bin-edge error again: structure in the
instrument mistaken for structure in the world.

What survives from that section: the corpus comparison (our 0.0810 beats 0/3000
dataset designs, min 0.3328) and the truncation exoneration (the corpus is the same
`(5, 9)` window) are independent of this and stand.

### Also retracted: my own "fd_step is too wide" diagnosis

I proposed that `fd_step=0.02` was the defect because steps ran 0.011 down to
0.0001 -- a probe 2-200x wider than the step. The falloff exponent killed it:
|g| ~ h^-alpha with alpha = 0.79, 0.48, 0.22 decaying toward zero as h GROWS, and
the cosine improving monotonically with h. Anything smaller than 0.02 is worse, not
better. `minimax_p3.py`'s own `--delta-min` help text had the right instinct --
"shrinking the trust region BELOW the finite-difference interval is meaningless" --
and I read past it while proposing the opposite.

The low-fidelity provenance of `fd_step=0.02` was still worth flagging; it simply
turned out to be right for a reason that happens to carry over, because the
roughness scale is a property of the physics pipeline rather than of solver
settings.

### Consequence: `--max-stall` is a correctness fix, not a wall-time saving

Flooring delta and stopping on stall were logged earlier as efficiency measures.
They are not. Letting delta collapse below the tread width drives the optimizer into
a regime where its model is undefined, produces sign-wrong predictions, and ends in
a false convergence report. `hf_asp16` iterations 6-18 were not merely 1183 wasted
evals -- they were 13 iterations of a search operating below its own resolution.

### Next: `es_gradient_check.py` -- is a SMOOTHED gradient reproducible?

Gaussian smoothing, `f_sigma(x) = E[f(x + sigma u)]`, is genuinely smooth once sigma
exceeds the tread width, and its gradient is estimable from function values with no
differencing. The test is deliberately the same one FD failed, so the numbers are
comparable: **draw two INDEPENDENT estimates at one sigma and take their cosine.**
Two estimates of a real direction agree; two draws of noise do not. Antithetic
sampling, 32 pairs = 64 evals per estimate, sigmas 0.02/0.05/0.10, at high fidelity
from `hf_asp16`'s endpoint.

> **Read-out, pre-registered.** cosine >= 0.95 at some sigma: a reproducible
> direction exists where FD has none, and that sigma is the method fix. 0.8737 to
> 0.95: report the margin and the N required, do NOT declare a fix on a rounding
> margin -- the comparison is against FD's BEST pair, 0.8737, not its median.
> Below 0.7: forming a gradient is the wrong move at all, and the next step is a
> method that never forms one (model-based DFO / CMA-ES over the 29 coordinates
> carrying 90% of the column norm).
>
> Cosine measures REPRODUCIBILITY, not descent. A reproducible direction can still
> be a bad one; confirming descent needs a line search along it.

**Score of record: 0.0.** Best admissible design: +0.080991, still 4.1x better than
the best of 3000 corpus designs.

---

## Smoothing fails, and the "wall" has never been measured at the scoring fidelity — 2026-10-07

### `es_gradient_check.py`: no estimated gradient is reproducible here

Gaussian smoothing was the principled repair for a staircase: `f_sigma(x) =
E[f(x + sigma u)]` is genuinely smooth once sigma exceeds the tread width, and its
gradient needs no differencing. Tested the way FD was tested -- two INDEPENDENT
estimates at one sigma, cosine between them -- so the numbers are directly
comparable with FD's 0.8737 ceiling. 32 antithetic pairs per estimate, high
fidelity, from `hf_asp16`'s endpoint (f=2.30380520e-02, worst +0.093147).

| sigma | cosine(A,B) | \|gA\| | \|gB\| | ratio | evals kept |
|---|---|---|---|---|---|
| 0.02 | **0.4109** | 4.7340 | 3.7120 | 1.275 | 62/64, 64/64 |
| 0.05 | **0.1055** | 7.0312 | 5.1064 | 1.377 | 50/64, 57/64 |
| 0.10 | **-0.0176** | 4.1218 | 5.0099 | 0.823 | **31/64, 33/64** |

At sigma=0.10 two independent estimates of the same gradient are ORTHOGONAL. The
collapse is monotone in sigma, 0.4109 -> 0.1055 -> -0.0176.

Worse than FD at every sigma, and getting worse as sigma grows -- the opposite of
the hypothesis. Two reasons, both measured:

1. **Undersampling.** For independent estimates the expected cosine is
   `|g|^2/(|g|^2 + s^2)`, so 0.4109 implies `s^2 = 1.43|g|^2`. Reaching 0.95 needs
   `s^2 = 0.053|g|^2`: a **27x variance reduction**, i.e. ~870 pairs instead of 32,
   **~1740 evals per gradient** -- about 9 hours for one descent direction. Outside
   the affordable range by an order of magnitude before direction quality even
   enters.
2. **Direction-biased censoring.** A sample perturbs all 81 coordinates at once, so
   its displacement is `sigma*sqrt(81)` -- 0.18, 0.45, 0.90 whitened units at the
   three sigmas, against single-coordinate stencil steps of ~0.02. Failures rose
   3% -> 22% -> 52%, and they are not random: they concentrate in whichever
   directions break VMEC++, the same direction-dependence behind the original
   fidelity-gap artifact. At 52% the estimator is no longer a gradient of `f_sigma`
   but of `f` restricted to the convergent half of the ball, and when one side of an
   antithetic pair survives and the other does not, the pairing's cancellation is
   gone. This was flagged BEFORE the numbers landed, so the read-out was not
   adjusted to fit them.

Pre-registered third branch applies: **forming a gradient at all is the wrong move
on this objective.**

### Correction to my own fallback recommendation

That branch named "DFO/CMA-ES over the 29 coordinates carrying 90% of the column
norm". **That coordinate set is invalid** -- it comes from
`analyze_jacobian_sparsity.py`, computed from FD stencils, which the staircase
finding retires. Ranking coordinates by FD column norm on a piecewise-constant
objective ranks probe artifacts. I pre-registered a fallback that depended on a
result the same experiment would invalidate.

### `corpus_pca.py`: the dimension cannot be bought from the data either

The gradient-free replacement -- PCA over all 3000 corpus boundaries, which are
exactly `(5, 9)`, whitened by `coef_scales.npy`:

| variance | components of 81 |
|---|---|
| 50% | 12 |
| 80% | 33 |
| 90% | 46 |
| 95% | **57** |
| 99% | 71 |

Participation-ratio effective dimension **32.86**. No strongly low-dimensional
structure. **And this corrects a figure this project has been carrying:**
`paper_v1`'s "~2.4 effective dimensions" was the dimensionality of one optimizer's
own SEARCH CLOUD -- a symptom of a collapsed search -- not a property of the
problem. Real stellarator boundaries occupy ~33 effective dimensions. Reading 2.4 as
intrinsic dimension would justify exactly the wrong reduction.

### THE CONFOUND: every "wall" confirmation is a low-fidelity measurement

`ngopt_alm_p3.py` and all its variants default to `--fidelity low`. So do the NAE,
omnigenity, generative-probe and grounded-walk lanes. Every stall value this project
has used to argue a structural wall:

| run | method | fidelity | floor |
|---|---|---|---|
| `ngopt_v1` | ALM-NGOpt, recreate-per-outer | **low** | 0.0917 |
| `ngopt_v2` | + stall widening | **low** | 0.0965 |
| `persist_v1` | one persistent optimizer | **low** | 1.031 |
| `ngopt_v3_seed126` | diverse seed, nfp=2 | **low** | 0.2562 |
| `ngopt_v3_seed14nfp4` | diverse seed, nfp=4 | **low** | 0.1522 |
| `ngopt_nae_nfp2ar8` | NAE seed | **low** | 0.247 |
| omnigenity-fitted seed | official recipe | **low** | 0.2805 |

After 2026-10-05 -- median |low->high| shift 0.00954, p90 0.02844, tail 5.4x the
bar, active-set flips, and 0/18 of designs below worst 0.05 converging at high
fidelity -- **a low-fidelity floor cannot certify anything about feasibility.** The
log's "7th independent confirmation" is seven measurements by an instrument this
project later showed unfit for exactly this question. They are not thereby wrong;
but the wall they agree on **has never been observed at the fidelity that scores.**

Set against that: the one method ever run at high fidelity, the FD minimax, reached
**+0.080991** -- better than all seven -- while crippled by a staircase that makes
its gradients meaningless.

| | low fidelity | high fidelity |
|---|---|---|
| gradient-based | 0.0965 | **0.081** (staircase-crippled) |
| rank-based (NGOpt/CMA) | 0.0917-0.2805, x7 | **never run** |

And the paper's own ALM-NGOpt baseline reports violation as low as **0.0** on 4/4 P3
instances at aspect_ratio 6/8/10/12. `hf_s0b` sits at A=8.4, inside that range. So
the 0.08-0.09 region is demonstrably crossable by this method family at our aspect
ratio.

### Running: `ngopt_hf1`

ALM-NGOpt at **high fidelity**, seeded from `hf_s0b`'s +0.080991 point (nfp=2,
A=8.4, 100% converging), 100 outer x 32 budget = 3200 evals, 32 workers, ~10 min per
outer, ~17 h.

Why this combination and not another lever: rank-based selection only ORDERS
candidates and never differences them, so a flat tread merely makes two candidates
tie instead of producing a zero gradient -- it is structurally immune to the defect
that broke every gradient method here. And the step size is in the right regime by
measurement, not hope: `--sigma0 0.0008` is in RAW coefficient units while treads
are 1e-3 to 1e-2 WHITENED, which at scales of 0.00023-0.0039 is raw treads of 2e-7
to 4e-5 -- so NGOpt's perturbations are 20-3000x wider than a tread and cross many
per step. Unlike all seven prior runs, which crawled up from ~1.1, it starts 10x
closer to the bar.

> **Read-out.** Any movement below 0.0810 is the first high-fidelity progress since
> `hf_s0b`, and the first evidence that the staircase -- not the physics -- was the
> blocker. A flat run at 0.081 is the FIRST honest high-fidelity measurement of the
> wall, which is worth having either way. Feasibility requires a high-fidelity
> evaluation from the installed scorer and may not be claimed without one.

**Score of record: 0.0.**

---

## `ngopt_hf1` killed at outer 0: a third inherited low-fidelity parameter — 2026-10-07

ALM-NGOpt at high fidelity from `hf_s0b`'s +0.080991 seed converged **7/32 at outer
0** (best_worst 0.0828). Killed immediately -- not because it was slow, but because
it was INVALID: rank-based selection over a 22%-surviving population ranks what
CONVERGED, not what is good. That is the same direction-biased censoring that
corrupted the smoothed-gradient estimates, and it defeats the one property that made
a rank-based method the right choice.

### Cause: a flat raw sigma against a 539x range of coefficient scales

`coef_scales.npy` spans **0.00023 to 0.1234** across the 81 free coefficients. The
script used `sigma = np.full(90, args.sigma0)` and a box of `sigma0 * bound_mult`,
both flat in RAW units, so at `--sigma0 0.0008` / `bound_mult 10` the box was 0.008
raw everywhere:

| coefficient | scale | box in whitened units | vs a tread (1e-3..1e-2) |
|---|---|---|---|
| largest-scale | 0.1234 | 0.065 | ~6 treads |
| smallest-scale | 0.00023 | **35** | **~3500 treads** |

The small-scale coefficients were searched in a box 3500 treads wide while the
large-scale ones got 6. And `--sigma0 0.0008` traces to a calibration recorded in
its own help text -- "sigma=0.005 broke ALL 8 test candidates, 0.002 broke 7/8,
0.001 converged 7/8, 0.0005 converged 8/8" -- taken on **8 candidates at low
fidelity**, where the convergence basin is far wider.

Shrinking a flat sigma cannot fix this: holding the smallest-scale coefficient to
0.02 whitened forces the largest to 0.0012, below a single tread, so it would stop
moving at all. The fix is `--sigma-whitened W`, setting `sigma = W * coef_scales` and
deriving the box from it, making the perturbation uniform in the units every other
measurement here uses.

### The pattern worth naming

| parameter | value | provenance | status |
|---|---|---|---|
| `fd_step` | 0.02 | low-fidelity noise study | right by luck (roughness is physical) |
| `sigma0` | 0.0008 | 8 low-fidelity candidates | **wrong at high fidelity** |
| flat-vs-whitened sigma | flat raw | never examined | **wrong given a 539x scale range** |

**The search was configured for a solver we stopped using.** Each of these was
defensible where it was set and none was re-derived when the oracle changed. This is
the inherited-property error applied to hyperparameters, where it is worst, because
nothing ever re-reads the justification.

### Running: `ngopt_hf2`

Same as `ngopt_hf1` but `--sigma-whitened 0.02` -- the single-coordinate stencil step
that converges 100% at high fidelity. NGOpt moves all coordinates at once, so typical
displacement is `0.02*sqrt(81) = 0.18` whitened, where the smoothing study measured
~3% failure. 100 outer x 32 budget, 32 workers, ~17 h.

> **Read-out, unchanged from `ngopt_hf1`.** Movement below 0.0810 is the first
> high-fidelity progress since `hf_s0b` and the first evidence the staircase rather
> than the physics was the blocker. A flat run is the first honest high-fidelity
> measurement of the wall. **Convergence rate is now a validity precondition, not a
> performance note:** below ~90% the ranking is censored and the run must be
> re-tuned rather than read.

Also corrected `es_gradient_check.py`'s own closing recommendation, which pointed at
the FD-derived 29-coordinate reduction -- text I wrote before the experiment produced
the result that invalidates it.

**Score of record: 0.0.**

---

## `ngopt_hf2`: the whitened fix works, and the wall is a THREE-WAY tie — 2026-10-07

### The sigma fix is confirmed

Identical seed, budget and fidelity to `ngopt_hf1`; only the sigma units changed.
**7/32 -> 32/32 converged**, and 32/32 has held for all 34 outers so far. The
validity gate (>=90%, below which rank-based selection is censored and the run must
be re-tuned rather than read) passes throughout.

### Trajectory: constant steps at lengthening intervals

| step at outer | best_worst | interval since previous step | step size |
|---|---|---|---|
| seed | 0.08099 | — | — |
| 2 | 0.0782 | — | — |
| 6 | 0.0780 | 4 | 0.0002 |
| 11 | 0.0778 | 5 | 0.0002 |
| 15 | 0.0773 | 4 | 0.0005 |
| 22 | 0.0766 | 7 | 0.0007 |
| 31 | **0.0761** | 9 | 0.0005 |

Net -6.0% over 32 outers. **Intervals grow (4, 5, 4, 7, 9) while step sizes stay flat
at ~0.0005** -- logarithmic convergence. This retires an idea I floated at outer 22,
that a longer plateau buys a proportionally bigger step (rho accumulating to pay for
a tread crossing): plateau 8 returned 0.0005, smaller than plateau 6's 0.0007. It
also means my earlier linear projection of ~0.060 at outer 100 was too optimistic;
**expect ~0.072-0.073**, i.e. this configuration does not reach feasibility with more
wall time, and the shortfall is ~7x rather than a budget away.

Worth noting what this run is NOT doing: `ngopt_v1/v2` went dead-flat for 33-50+
consecutive outers with rho into the billions, and `bound_mult` grew to its 60.0 cap.
Here rho is at 116 and `bound_mult` has never left 10.0 -- the stall-widening
mechanism has never needed to fire, because no plateau has reached
`--stall-patience 12`. This is slow descent, not the historical stall.

### The finding: a three-way tie with two slack constraints at pinned aspect

Per-outer best, official violations:

| outer | qi | mirror | fluxcomp | iota | vwell | A |
|---|---|---|---|---|---|---|
| 22 | +0.07665 | +0.07615 | +0.07601 | -0.20004 | -0.13021 | 8.440 |
| 26 | +0.07695 | +0.07694 | +0.07480 | -0.19890 | -0.12774 | 8.429 |
| 31 | +0.07568 | +0.07553 | +0.07606 | -0.19898 | -0.13170 | 8.441 |

1. **qi, mirror and fluxcomp bind in near-lockstep, within 0.001-0.005.** Which one
   leads rotates between iterations; when one falls another rises to meet it.
   Reducing the max requires reducing all three AT ONCE, which is the mechanism
   behind logarithmic convergence -- almost every direction helps one and hurts
   another, so only rare directions make progress.
2. **iota (-0.199) and vwell (-0.131) have large unused slack**, and vwell is
   drifting MORE slack over the run (-0.126 -> -0.133). Two of five constraints are
   free capacity that nothing is converting into progress.
3. **Aspect ratio is pinned at 8.42-8.45** across all 34 outers. The one trade
   measured at high fidelity (`hf_asp13`: aspect buys mirror, charges qi and
   fluxcomp) sits unused -- and against a three-way tie it would be a wash anyway.

### The basin map this creates

| run | A | active set | conflict | best worst (high fidelity) |
|---|---|---|---|---|
| `ngopt_hf2` | 8.43 | qi, mirror, fluxcomp | **three-way** | **0.0761** |
| `hf_asp16` | 15.3 | qi, fluxcomp (mirror slack 0.018) | two-way | 0.0932 |

Low aspect: better absolute value, harder three-way conflict. High aspect: weaker
two-way conflict, starts 22% worse. **This is the first time the wall has been
characterised at the fidelity that scores, with 100% convergence** -- every prior
account of it was low-fidelity and framed as a two-way qi-vs-mirror anticorrelation
(r=-0.95 along `ngopt` trajectories, r=-0.87/-0.73 in other basins). A three-way tie
with two slack constraints is a materially different object from a two-way
anticorrelation, and it is what the method has to be designed against.

**Score of record: 0.0.** Best high-fidelity-admissible design: **+0.0761**
(`ngopt_hf2` outer 31), superseding `hf_s0b`'s +0.080991.

---

## PAUSED 2026-10-07 — how to resume

All search containers stopped; compute is free. Nothing is mid-write.

**State preserved.** `ngopt_hf2` stopped at outer 33 of 100, `best_worst=0.07605712`,
rho=115.8, bound_mult=10.0, stall_count=2, 32/32 converged throughout.
- checkpoint: `output/ngopt_alm_p3/ngopt_hf2_checkpoint.json`
- all 1088 evals with params: `output/ngopt_alm_p3/ngopt_hf2_results.jsonl`
- best design as a ready seed: **`output/ngopt_hf2_best_seed.npy`** (92-col, nfp=2)

**To resume exactly where it stopped** (the script supports it; checkpoint carries
lam/rho/bound_mult/stall_count):

    docker compose run --rm --name vega-ngopt-hf2 train scripts/ngopt_alm_p3.py \
      --tag ngopt_hf2 --resume --fidelity high --timeout-seconds 1800 \
      --sigma-whitened 0.02 --coef-scales /work/output/coef_scales.npy \
      --n-outer 100 --budget-per-outer 32 --n-workers 32

Expected if resumed: ~0.072-0.073 at outer 100, NOT feasible. The trajectory is
logarithmic (constant ~0.0005 steps at lengthening intervals), so finishing it buys
the clean baseline, not the bar.

**Open threads, in the order they are worth picking up.**

1. **The three-way tie is the thing to design against**, not the trajectory. qi,
   mirror and fluxcomp bind within 0.001-0.005 while iota (-0.199) and vwell
   (-0.131) sit slack and aspect is pinned at 8.43. Any method that cannot reduce
   all three at once will converge logarithmically here regardless of its internals.
2. **Untested: whether the two-way basin is easier.** `hf_asp16` at A=15.3 has
   mirror slack by 0.018, so only qi and fluxcomp bind -- a weaker conflict starting
   22% worse (0.0932). Whether a weaker conflict beats a better starting value is
   unknown and is one high-fidelity run to find out, seeded from
   `output/aspect_seed.npy`.
3. **`--max-stall` and the whitened sigma are now defaults worth keeping.**
   `run_highfid.sh` defaults `MAX_STALL=4`; `ngopt_alm_p3.py` needs
   `--sigma-whitened` passed explicitly (default 0 preserves the historical flat
   behaviour, which is WRONG at high fidelity -- 7/32 convergence).
4. **Convergence rate is a validity precondition.** Below ~90%, rank-based selection
   ranks what converged rather than what is good; re-tune sigma rather than reading
   the run.

**Do NOT reuse, all invalidated 2026-10-06/07:** the FD-derived 29-coordinate
reduction (`analyze_jacobian_sparsity.py`); any "hv if feasible" ranking computed at
low fidelity; the "~2.4 effective dimensions" figure (corpus PCA gives 32.86); and
the seven low-fidelity stall values as evidence of a structural wall.

**Score of record: 0.0.** Best high-fidelity-admissible design: **+0.0761**.

---

## Watercap (electrospray + corona water recovery from cooling-tower exhaust) — 7th domain, partner-proposed, 2026-10-20

**Task**: a grounded vertical tube with saturated, mist-laden tower exhaust flowing up. An electrospray stage (lower) sprays charged drops down against the flow to capture vapor; a corona stage (upper, a stack of electrode discs; the partner's about-to-deploy prototype) charges what remains and drives it to the wall. Objective: minimize total water (vapor + liquid) leaving the top; also power per liter, pressure drop, arc margin. 15 design params + 5 operating-condition aux (airfoil convention), 13 targets. `scripts/watercap_oracle.py`, `generate_watercap_dataset.py`, `smoke_watercap_oracle.py`, `gym_schema.watercap_domain()`.

**Why a self-written ROM again (the mug v1->v2 rule, knowingly broken):** no accepted solver covers the coupling. Stock OpenFOAM (both forks) has condensing Lagrangian spray (ESI's `LiquidEvaporation` hard-clips condensation to zero, `max(kc*(Cs-Cinf),0)`; Foundation has a `condensation` switch; `liquidEvaporationBoil` cannot condense at all), but corona ion transport, droplet field/diffusion charging, Coulomb force on an evolving parcel charge, and the ion-drag body force are all custom code. ESI v2306's `Coulomb` particle force only supports fixed q(d). Closest open base: `swtbkim/electrostaticSimpleFoam` (GPL-3.0, ESI v2412, 2 commits; Poisson + ion transport + Kaptsov/Peek, no particles). So: ROM (low/medium) now; CFD tier `FIDELITY_PRESETS["high"]` raises until built and is deliberately NOT listed in `watercap_domain()`.

**ROM**: 1D axial, turbulent well-mixed cross-section. Mist co-flows (stiff LSODA march, quasi-steady drop temperature with Kelvin-Thomson). Spray classes the upflow can carry (v_t < 0.8U, i.e. essentially every electrospray drop) join that implicit march; only drops that genuinely fall get a time-traced PSI-cell counterflow. Cone-jet scaling (Fernandez de la Mora & Loscertales), Peek onset, Townsend I-V, Pauthenier + White charging (with bounded attractive-charging forms), Deutsch wall loss, unipolar Coulomb dispersion of the spray cloud, mixing-equilibrium thermodynamic ceiling. Water balance closes to <=1.4e-3 on 274/275 uniform designs (median 1e-8). Uncalibrated, named constants: `CORONA_IV_COEFF`, `DISC_EDGE_RADIUS_M`, `SPARK_E_*`; the prototype's I-V and sparkover data replace them.

**Three bugs the sanity battery caught, all of the "ran fine, numbers wrong" kind:** (1) spray step ~100x the drop's thermal relaxation time, so cold drops condensed at mid-step temperature for far too long (balance off 15%, "utilization" 1.18 > the ceiling); (2) lagged counterflow sources for entrained drops overshot until LSODA died (fixed architecturally, not by relaxation); (3) fine mist fully evaporating in subsaturated inlet air made dm/dt finite as m->0 (45% of uniform samples failed; smooth evaporation cutoff -> 1.8%).

**Physics findings (ROM, but each rests on an identity or a bound, not a fitted constant):**
1. **Charge cannot capture vapor.** At the Rayleigh limit the Thomson term cancels the Kelvin term to (1 - 1/eps_r): p_eq/p_sat >= 1 - 1e-4 at every radius 0.1-100 um (asserted in the smoke test). Charged spray at the saturated inlet temperature removes 0.000% of the vapor. Vapor capture is bounded by spray subcooling: at 2 L/min of 20 C spray into 0.15 m^3/s of saturated 35 C air the adiabatic mixing ceiling is 10.4% of the vapor; at 10 L/min of 10 C, 50%. The Auburn group (L. Cremaschi, DOE DE-EE0009161) claimed the opposite mechanism; their own MS thesis (Morcelli 2022) measured dehumidification "always limited and lower than 1%... mainly within the uncertainty of the dew point sensor", consistent with this. Their OpenFOAM v9 model (Yel Mahi PhD 2025) is embargoed to 2030.
2. **Charging the spray HURTS vapor capture.** Drop-size x charge sweep at fixed flow/T: neutral 5-100 um drops reach the ceiling (100%); at 10% of Rayleigh charge 24-53%; at 50%, 1-10% -- Coulomb dispersion puts the spray on the wall in milliseconds, before it exchanges heat.
3. **Scaling-law electrospray at useful flow is unrealizable.** Cone-jet currents at L/min give a launch space-charge field ~4.5e8 V/m, ~190x humid-air breakdown (a lower bound -- the cone is treated as filling the tube). 67% of uniform-sampled designs arc, almost all for this reason. Feasible charge is <~1% of Rayleigh at 30 um.
4. **What the spray actually needs is collectability, not charge.** Neutral 5 um spray leaks 22% out the top through the corona stage; 30-100 um is caught. Best designs in the sweep: neutral/weakly-charged 30-100 um spray + corona, outlet total water 0.85-0.86 at 2 L/min / 20 C. Corona-only (the prototype) captures 97% of a 15 um mist at 30 kV, 1.3 mA, 38 W (uncalibrated I-V).

**Fidelity**: low ~3.0 s mean (100 credits), medium ~6.3 s (211); they agree to median 2e-5 on the objective -- discretization is converged; the gap that matters is ROM->CFD.

**Surrogate plan (lit review, prioritized for "works" over novelty)**: ROM as the low fidelity; GP (ARD Matern-5/2) on the CFD-minus-ROM residual, or ROM outputs as GP inputs (NARGP-style), checked against AR1 co-kriging and an HF-only GP + TabPFN baseline (Brevault 2020: linear MF wins at few HF samples; Johnson 2026: GPs beat TabPFN on smooth simulator outputs at n=10d-40d). PCA+GP for axial profiles. Constrained BO on arc_margin for choosing CFD runs; Kennedy-O'Hagan calibration with strong discrepancy priors once the partner's instrumented inlet/outlet data exists. Explicitly not: PINNs, neural operators at n<300.

**Open, needs the user/partner:** see the decisions list in the session summary -- spray parameterization (electrospray vs. atomizer + charge-to-mass), the CFD tier's scope, and calibration data from the prototype.

**Running**: 20k-row low-fidelity v1 dataset, `output/watercap_*`, log `logs/watercap_gen_v1.log`.

### Resolved electric model (2026-10-20, same day): `stonelab.ehd` + `stonelab.ehd_particles`, Vega tier `watercap_ehd.py`

Direct user request: expand the simulation side, build a real electric model rather than leaning on the ROM's coaxial-equivalent corona. Built in StoneLab (validated reference physics; scipy as a new optional `ehd` extra), adapted into Vega as a second `OracleFunction` (`watercap_ehd`, tiers `ehd_coarse` 1500 credits / `ehd` 7000) over the same 13 targets, so ROM and EHD rows share one schema for multi-fidelity work.

**What it solves**: axisymmetric (r, z) Poisson + unipolar ion drift-diffusion + Kaptsov/Peek corona, on a graded tensor grid with Shortley-Weller boundaries (rounded disc edge resolved, not stair-cased); one periodic unit cell per disc, marched along the section. Lagrangian droplets: signed Pauthenier (exact per-step) + White charging, inertia-free drift, pipe-flow eddy diffusivity with van Driest damping at the wall AND the discs plus the full Ito drift, gas flow = 1/7-power pipe profile + potential correction around the discs. Two-way: drop space charge into Poisson, ion capture as a sink.

**Validation (tests, all passing)**: Laplace coaxial exact to 1e-14 (log-mean radial conductance); Kaptsov coaxial corona I-V vs the exact semi-analytic solution, first-order convergence in bulk spacing (+0.84/+0.43/+0.22% at 60 kV), converges 25-200 kV; negative corona the exact mirror; zero current below onset; Pauthenier exact; well-mixed condition; Deutsch-Anderson limit within 3%.

**Numerics that had to be found, not assumed** (each measured): (1) midpoint radial differences left a grid-independent +2.6% current floor -> log-mean conductance; (2) three fixed-point Kaptsov updates each worked in one regime and failed in another (limit cycle, stall, divergence to 1e296 at 80 kV) -> Newton on the coupled (phi, rho, injection) system with an exact (FD-checked) Jacobian; (3) plain Newton predicted rho = -9e5 C/m^3 from near-singular rows in ion-free cells -> pseudo-transient continuation + physical Einstein diffusion; (4) Kaptsov is a complementarity condition -> active set, one constraint dropped at a time; (5) a max-norm residual passed with 0.4% current imbalance -> conservation-based convergence; (6) voltage continuation from 1.08x onset. Particle side: drops falling straight through discs (11% "fouling"), undamped near-disc diffusion (2-3%), missing z Ito drift (0.5%/disc) -> now 0.175% over 15 discs (~1e-4/disc, upper end of a deposition-velocity estimate). And a handoff bug: the ROM state was sampled one cell INTO its own corona, so drops arrived pre-charged and got "collected" below onset.

**Findings vs the ROM (partner-baseline: 30 cm tube, 9 cm discs of 0.3 mm, 10 cm spacing, 15 discs, 2 g/m^3 of 15 um mist, 2.1 m/s)**:
- Onset is **~33 kV** (grid-converged 33.0-33.5), not the ROM's 13.6 kV. At the ROM baseline's 30 kV this geometry does not corona at all: ROM says 97% of mist captured, EHD says 0.3%.
- ROM corona current is 4-45x too high (45 kV: 3.66 vs 0.79-1.23 mA).
- Mist quenches the corona: 20-49% current reduction in the first period (2 to 5 g/m^3), recovering downstream as mist is collected.
- Collection is strongly size- and margin-dependent near onset: 36 kV leaves 13% of 6.7 um drops (medium grid); 38 kV / 4 m/s / 0.6 m collects 33% overall. Far above onset (45 kV) everything saturates at ~100% in < 1.5 m.
- Grid: coarse tier (8 cells/edge radius, 2 mm) within ~8% of medium on current near onset, ~2% at 45 kV.
- Grid uncertainty of the medium tier itself, disc unit cell at 40 kV: 48.5 / 46.0 / 51.6 uA per period (10 cells-1 mm / 20 cells-1 mm / 10 cells-0.5 mm) -- about +-6% on current. The 95k-cell grid needed two more active-set fixes (reset the pseudo-time step for each new active set; re-admit one link at a time).

**Implication**: the partner's real disc edge geometry (and sharpness/serration) is a first-order input, and their prototype I-V curve is the single most valuable calibration datum.


### Fully resolved tier + candidate campaign (2026-10-21)

Direct user request: raise simulation fidelity and run many candidates. Built `stonelab.spray_cfd` (axisymmetric RANS + Lagrangian spray + Eulerian mist/fog + implicit wall film), Vega tier `scripts/watercap_resolved.py` (spray CFD -> radial-profile handoff -> `ehd_particles.march_section(parcels=...)`), campaign driver `scripts/watercap_campaign.py`. The ROM gained an atomizer `spray_override` (lognormal drops, charge as a fraction of Rayleigh); the EHD tier now takes Peek's air density from the inlet T (35 C: delta 0.95) and disc thickness as an input.

**Why the spray stage needed a flow solve:** radial mixing time ~R^2/(5.8 D_t) ~ 1-3 s against ~1 s residence, so "well mixed" is not a given; and a useful spray carries as much momentum as the air (2 L/min at 10 m/s: 0.33 N vs 0.37 N). A prescribed-profile version converged to a state the spray never reached (core annulus starved). With momentum coupling: reverse flow -4.5 m/s below the nozzle.

**Validation:** Colebrook friction <3%; Gnielinski wall heat transfer (entrance-corrected) within 0.8-2.4% at Re 2e4-8e4; exact closure without spray; 8 pytest cases. **Independent OpenFOAM-10 cross-check** (3D, 78k cells, reactingFoam + kOmegaSST, `openfoam_cases/watercap_spray_validation/`): vapor removed 0.106 vs ours 0.104 (ceiling 0.104), outlet T 33.09 vs 33.14 C. Disagreements: OF reverse flow -7.7 m/s (ours -4.5: mixing length vs SST), OF puts 24% of spray on the wall (ours ~0). NOTE: OF-10's `liquidEvaporation` clips condensation to zero unless `condensation true` (default run: 0.000 removed, 147% RH outlet) -- any stock OpenFOAM spray-condenser result must be checked for this.

**Numerics found, not assumed (each measured):** relaxing the Patankar reference state pins the gas (~1%/iteration); cell-local linearization converges at ~G/(G+B)/iteration in a dense core (60+ its); Anderson on (h,w) erratic; DEFECT CORRECTION (Eulerian drop-temperature transport from the trace's own cell-to-cell capacity fluxes, solved with the gas, Lagrangian sources as the correction) converges in ~10. Mist enthalpy must not ride in gas h (settling mist piled up with too little enthalpy, T=3 C, S=7). Mist trapped in 30 um sublayer cells (thinner than the drops) grew without bound next to cold walls -> interception + Wood turbulent deposition into the film. Film energy must linearize the evaporating mass flux live (lagged Gout gave film T = -62 C). These three were caught by the campaign's first ~70 runs (17% failures); those runs are kept as `output/watercap_campaign/*_suspect` and were restarted.

**Physics findings so far:**
1. Charged spray is NOT simply bad at resolved fidelity: 5% Rayleigh charge puts all spray on the wall as a cold falling film that keeps condensing (11.0% vapor removed vs 10.4% neutral), with zero carryover to the corona. The ROM counted wall-deposited spray as lost. Campaign example charged_spray-0053: ROM-spray+EHD 0.853 outlet, resolved 0.728. Film result assumes full wetting (optional `film_min_wetting` exists, default off) -- optimistic, to be bounded.
2. Neutral entrained spray all reaches the corona; dense carryover quenched corona current by 72% (cold_spray-0180), though collection still saturated.
3. A passively cooled wall (U=50 W/m2K to 15 C ambient, no spray) removes 6.2% of vapor.
4. Recooling the spray dominates energy: below ambient+5 K it needs a chiller; total specific energy 61-145 Wh/L vs 6-28 Wh/L electrical+fan alone. `specific_energy_total_Wh_L` reports it.
5. Campaign v1 (1087 designs, ROM spray + EHD corona): corona-only saturates at outlet 0.952 (all mist, no vapor); spray designs ranked essentially by chilled-water L/G and temperature (best 0.28-0.43 at L/G > 1, where the ROM is least trustworthy).

**Running:** `v2_resolved` (608 new-concept designs: ring_spray, coflow_spray, multi_tier, charged_film, cooled_wall) and `v2_rerun` (462 non-arcing v1 spray designs at the resolved tier, for ROM-vs-resolved ranking). Logs `logs/watercap_campaign_v2*.log`; `watercap_campaign.analyze()` summarizes.


### Watercap Workbench: in-browser simulator + precomputed-design browser (2026-10-21)

Direct user request: a WebGPU artifact where the partner sets the parameters on their list and gets the targets, plus a Vega-style browser of the precomputed designs. Artifact https://claude.ai/artifact/MaXSthnMH9WWHwk4joeijT (supersedes the Design Explorer EwswydsocH781api5yRXWB). Source `watercap_web/` (wcmodel.js float64 CPU model, wcgpu.js WGSL port, corona_fit.json, workbench.src.html, build.py); data snapshot `scripts/export_watercap_workbench.py` -> `watercap_web/designs.json` (1,685 runs at export: v1 1084, v2_rerun 298, v2_resolved 303; re-run export + build.py + republish as the campaign finishes).

Model changes: spray generalized from 2 classes (main + satellite) to 4: lognormal equal-volume bins with per-bin Rayleigh-fraction charge when GSD > 1 (identical to the ROM's atomizer `spray_override`, n_bins=4), launch speed an input (was fixed 2 m/s). Legacy 2-class path bit-identical (max diff 0 on 60 random designs). GPU outputs now include wall field and onset. Electrospray mode = cone-jet scaling ported line for line (flow/nozzles/conductivity/voltage -> drop size, charge, current; spray V*I added to power, V vs sparkover(R) to arc margin). Corona can be set by current (closed-form inversion of the refit clean-air I-V).

Validation: browser model (fast-model corona) vs the Python ROM on 1,050 v1 designs (water/air <= 1): total water out median |err| 5.5e-5, p90 1.6e-3 (was 3.3e-4 / 6.1e-3 with the 2-class spray). GPU f32 vs CPU f64 p90 2.4e-4. Vs stored rows with refit corona: v1 (fast spray + resolved corona) within 2 pts on 85%; fully resolved within 2 pts on only 34% (median 5.8 pts). By family (signed median, browser - resolved): coflow +0.06, ring +1.0, multi-tier +1.4, cold spray +0.6 pts, but charged film +6.6, charged spray +5.2, cooled wall +4.9, rain curtain +24 -- the browser model has no wall film, no wall cooling, no spray-driven recirculation, so it is pessimistic exactly where the resolved tier found extra capture. 123 v1 designs blow spray out the top in both models (total out > 100%); excluded from the point-error stats and counted separately.

**Viewer spike (2026-10-21):** `viewer/src/pages/watercap.astro` (served at /watercap by the vega-viewer container) + `scripts/export_watercap_viewer_data.py` -> `viewer/public/data/watercap/`. All ~1,450 campaign designs (resolved tier where available) in a concept-filterable list and a per-concept strip chart; 10 curated designs (best per concept, the baseline stack at 40 kV, the thin/large/wide disc geometry at 30 kV) carry 3D scenes: spray parcel paths recorded from the resolved spray trace (`SprayCFD.trace(record=N)`, new optional arg), mist paths traced through that design's resolved corona field (no mist coupling; display only), spray-stage T / saturation / speed / spray-density fields, and the E-field of one disc gap. Not linked from the other pages' nav yet (those files carry other sessions' uncommitted edits).


### The resolved tier in the browser: TS port of stonelab.ehd + ehd_particles + spray_cfd (2026-10-21)

Direct user request: the full physics of the multi-minute resolved run in the browser. Ported (not approximated) to TypeScript in StoneLab worktree `~/Projects/StoneLab-ehd`, branch `ehd-web` (uncommitted): `packages/physics/src/ehd/` (sparse.ts Gilbert-Peierls LU, frontal.ts multifrontal LU on a nested-dissection tree, linsolve.ts, electrostatics.ts, corona.ts, flow.ts, particles.ts, section.ts) and `src/spray/` (thermo.ts, cfd.ts, trace.ts, watercap.ts = Vega's build_cfd/corona_parcels/simulate). Worker entry `apps/watercap/worker.ts`, bundle `apps/watercap/dist/watercap-worker.js` (86 kB), inlined by `watercap_web/build.py`. Workbench v2 runs it in a Web Worker ("Run the resolved model"; designs tab "Re-run at full fidelity here").

Validation (all in `packages/physics/test/ehd|spray`, fixtures from the Python): coaxial Laplace + Kaptsov exact cases; disc unit cell (3 geometries) current/phi/rho to 1e-12 rel vs stonelab.ehd; Pauthenier/well-mixed/Deutsch; coupled march within the Python march's 4-seed spread; spray CFD with no spray reproduces Python to 1e-8..1e-7 (eps x cond floor of the graded grid); with spray inside the 3-seed spread (charged_film-0029, ring_spray-0063, cooled_wall-0000); end to end vs stored campaign rows: charged_film-0029 outlet 0.8062 vs 0.8080, current 1.5149 vs 1.5150 mA, no-mist current exact; ring_spray-0063 0.92176 vs 0.92180. In-browser re-run of charged_film-0029: 50 s (Python 37 s).

Speed: 66% of a run is dense front factorization (82 Newton factorizations for a 9-period march, ~0.75 s each at ~0.5 Gflop/s in JS); parcel tracking is ~4%, so WebGPU particle kernels are not the lever. Next: worker-parallel subtree factorization (~3x on the critical path), WASM SIMD dense kernel (~2x), both exact.

Bugs found in the Python reference along the way (not fixed there; files are untracked in ~/Projects/StoneLab):
1. tests/test_ehd_particles.py::test_pauthenier_exact_update is vacuous: pytest.approx's default abs=1e-12 dwarfs the 1e-15 C charges. field_charge_step actually returns 3.90/6.28/30.0x the exact field charge at t = 0.1/1/10 tau (explicit, unbounded diffusion-charging term over a long step). The field part is exact; the claim "Pauthenier exact" in the EHD section above holds only for it.
2. spray_cfd runs away for a dry cooled wall with no spray (cooled_wall-0000 with spray_flow=0, U=35 W/m2K): outlet w 0.0328 -> 0.0049 in 4 outer iterations (86% of the vapor 'removed'), NaN by 40. Every campaign cooled_wall row has spray, so stored results are unaffected; finding 3 above (6.2%, U=50, no spray) came from a different setup.
3. The well-mixed test's fixed 6% per-bin criterion fails ~1 seed in 10 in the centre bin (counting noise ~3.6%); the port uses a 4-sigma counting criterion.

---

*Full section-by-section history, every exact number, every reverted idea: `EXPERIMENT_LOG_ARCHIVE.md`.*

## Watercap: in-browser full-model compute (2026-10-22)

The /watercap viewer can now solve any design, or an edited one, at the campaign's `resolved_coarse` tier inside the browser tab. Nothing is precomputed.
- **How it works:** `viewer/public/watercap/compute-worker.js` runs Pyodide 0.27.7 (CPython + numpy 2.0 + scipy 1.14 in WebAssembly) in a web worker. It executes the *same* Python, `scripts/watercap_browser.py` → `watercap_resolved.simulate` + the exporter's `scene_from_solve`. The sources are served from `data/watercap/pybundle.json`, rebuilt with `python3 scripts/watercap_browser.py --bundle`.
- **Why not a WebGPU port:** a profile of one design (20 s native) shows about 50% in SuperLU sparse direct solves on about 3k cells and about 30% in the parcel tracer. Neither gains anything from a GPU at this size, and a port would drift from the reference.
- **Parity:** `charged_spray-0100` in Chrome reproduces the campaign record on all 16 outputs to the exported precision, in 72 s (57 s solver). Node+Pyodide gives the same result in 79 s, and native takes 41 s.
- **Porting fix:** wasm32 has a 32-bit `intp`, so `np.bincount` rejected the int64 class-index arrays. `spray_cfd.py:787` and `spray_tower.py:607` now use `np.intp`. Native behavior is unchanged; StoneLab's 8 spray-CFD tests pass.
- **Page:** the design parameters are editable. "Compute full model" re-solves the selected design and checks it against the campaign record. "Compute edited design" adds a new `<id>·edit<n>` row with a 3D scene and its own dot in the strip chart.
- **Inputs:** `design_inputs.json` holds the full-precision campaign inputs, because the 4-digit rounding in `designs.json` would break parity.
- **Timing:** `o.solve_s` (campaign wall time) drives a time hint, since some designs (e.g. `charged_spray-0161`, 1,269 s in the campaign) take tens of minutes.
- **Example edit:** `charged_spray-0100` with the spray at 17.9 °C instead of 13.9 °C recovers 10.6 L/h instead of 12.5 L/h, and the all-in energy drops from 131 to 108 Wh/L.

### Resolved tier: parallel factorization (2026-10-22)

StoneLab-ehd `ehd-web` 1f0749d. The corona's sparse LU now runs on a pool of
workers (parfrontal.ts): assembly subtrees below a cut go to one worker each,
the fronts above are list-scheduled by critical path. Same per-front kernel as
the serial path -> bitwise identical results (checked end to end). No
SharedArrayBuffer on claude.ai (not cross-origin isolated), so it's message
passing and the corona chain is async.

- Newton system (36k): 550 ms serial -> 191 ms (4 workers) / 162 ms (6); 8 is no
  better. Bound: critical path 0.187 of 0.864 GFlop (4.6x); one 544-wide front is 10%.
- The Jacobian pattern changed every Newton step (SparseBuilder dropped exact
  zeros of upwinded terms): 69 symbolic analyses per run -> 7 with keepZeros.
- charged_film-0029: Node 46.2 s -> 23.5 s (6 workers); browser 50 s -> 30 s.
  Python 37 s.
- Rail default design (4 L/min, 60 um spray, 2.1 m/s air): 95 s -> 67 s in Node;
  particle tracking is ~35% of the main thread there (next lever, exact with the
  per-parcel streams if the reductions keep a fixed order).

Physics finding, not a port bug (Python agrees: 1137% vs TS 1152%, current 0 vs
0, no-mist 0.80427 mA both): at the Workbench's default rail design the spray is
entrained up into the corona, quenches it completely (0 current in all 15
periods) and leaves the top -- "total water out" 11x the inlet water. The fast
model says 72%. Another instance of the fast/resolved gap at high spray loading.

Also fixed: sparse.test.ts's corona-sized system was singular (two border
constraints drawn on the same cell, seed 2); it had been failing.

## Watercap: one simulation for sweeps and the browser (Python + wasm-compute-kit) (2026-10-22)

- **Decision (user):** the browser runs the campaign's own Python, not a TS port. The Workbench's resolved tier is now Pyodide running `scripts/watercap_browser.workbench()`, which calls `watercap_resolved.simulate` and then `stonelab` spray_cfd/ehd/ehd_particles. Pyodide 0.27.7 with numpy/scipy is served as supporting files of the artifact (`watercap_web/build.py --pyodide-from`).
- **Solver:** every StoneLab grid solve (SuperLU before) goes through `stonelab/gridsolve.py` to wasm-compute-kit's `python/wck`, a multifrontal LU on the grid's nested dissection.
  - The same Rust runs natively (ctypes, SSE2) and in the browser (kernels.wasm). Solutions are bitwise equal between the two, and with StoneLab's TS FrontalLU.
  - The solver embeds patterns into a superset it has already analysed, because scipy drops zeros. That gives 57 analyses for 1,205 factorizations.
  - A global cache budget of 192 MB keeps browser memory at about 340 MB.
- **Parity:** a stored design re-run reproduces its campaign record on every exported output. Checked: charged_spray-0100, charged_film-0029 and ring_spray-0063, natively, in Node+Pyodide and in Chrome. Native and browser runs of the whole program agree to about 1e-8 relative; numpy's exp/log differ between the builds.
- **Speed:**

  | Run | SuperLU (before) | wck (now) |
  |---|---|---|
  | charged_spray-0100, native | 41 s | 27.8 s |
  | charged_spray-0100, Node+Pyodide | 79 s | 53 s |
  | charged_spray-0100, Chrome | 72 s | 40 s |
  | charged_film-0029, Chrome | | 31–34 s (the TS+wasm port took about 13 s) |
  | ring_spray-0063, Chrome | | 46 s |

## Watercap: corona particle tracking in Rust; a power undercount in the section march (2026-10-22)

- **Kernel:** `track_period` now runs wasm-compute-kit's `ehd_particles.rs` (native .so or kernels.wasm) whenever it can. The Python stays as `track_period_reference` (STONELAB_PARTICLES=python).
  - Each parcel is stepped to its fate on its own xoshiro stream, and libm provides the transcendentals.
  - Against the reference: the charging step matches to 1e-12, and wall deposition and carried space charge agree statistically (tests/test_ehd_particles.py). Paths differ by Monte Carlo.
  - Speed on charged_spray-0100: native 27.8 → 19.1 s, Node+Pyodide 53 → 37 s. Native and wasm agree to about 1e-8.
- **Bug fixed:** `march_section` broke out of the period loop once no parcels were left, and never counted the corona current of the remaining periods.
  - On charged_spray-0100 only 7 to 9 of 35 periods were marched: current 2.64 → 10.30 mA, power 135 → 529 W, energy 12.2 → 43.7 Wh/L.
  - In the stored campaign, 474 of 1,383 designs have Ima more than 20% below (1 − quench)·Ima0 (v1 392, rerun 29, new 53). Their electrical power and Wh/L are understated, so the optimizer was biased toward designs that collect the mist early.
  - Stored records need a re-run before energy numbers are quoted.

## Watercap: spray trace in Rust, a worker pool, and iph.so/newwater (2026-10-22)

- **Spray kernel:** `SprayCFD.trace` now runs wck `spray_trace.rs`, with the droplet thermodynamics ported. The Python stays as `trace_reference`, and a design run agrees with it within Monte Carlo (outputs within about 0.4%; water closure within the reference's seed-to-seed range of −1e-4 to 9e-4).
- **Parallel chunks:** both particle kernels split the parcels into 32 fixed chunks, combined in order, so the thread count never changes the bits (tested).
  - Native: ctypes threads, opt-in with WCK_THREADS.
  - Browser: a pool of helper workers, each with its own kernels.wasm, and results through a SharedArrayBuffer. This needs cross-origin isolation.
- **Timing, charged_spray-0100:**
  - Native: 41 s (morning) → 15.8 s on one thread, 14.7 s on 8.
  - Chrome, isolated page with the 8-thread pool: 22 s, was 40 s.
  - charged_film-0029: 16 s (the TS port took 13 s). ring_spray-0063: 27 s.
  - Browser-to-native ratio is about 1.35×, was 2×.
- **Hosting:** iph.so/newwater, behind Cloudflare Access through a fail-closed Pages Function, with COOP/COEP. Built by `watercap_web/build.py --site`.

## Realism spike: disc wakes, ionic wind, turbulent deposition (2026-10-22)

The roadmap is in StoneLab `docs/realism_roadmap.md`: audit, validation ladder, technology shortlist, OpenFOAM comparison.
- **Ionic wind:** the corona's force builds 10–100 Pa across the gap. But in a resolved disc-cell flow (new `stonelab/ehd_flow.py`), it changes mist collection by only about 1.5 points; pressure balances most of it.
- **Disc wakes matter much more.** Resolving the separated flow behind the discs cuts fine-mist (1–5 µm) collection by 16% (relative) on a sparse stack and roughly halves it on dense stacks of large discs (cold_spray-0126: 5 µm 49% → 28.5%). The fast model and the library over-predict collection there. Next is an OpenFOAM k-ω SST/LES cross-check of the cell.
- **Liu & Agarwal deposition:** StoneLab predicts zero, against measured V_d⁺ of 1e-4 to 0.15. Inertia-free mist can't reach the wall. Needs inertial drops with a Langevin model of the turbulence.

## watercap: realism push 2 — physics with a clear path, and a coupling bug (2026-10-22)

Details: StoneLab `docs/realism_roadmap.md` (Experiments 2–3, rungs 1–2, the Experiment 1 correction).

- **Inertial drops** (Langevin fluid velocity seen, lift, Brownian): wck `track_inertial`, native and wasm.
  - Liu & Agarwal within 2× for τ⁺ ≥ 8; low for τ⁺ 0.5–4 (the Gaussian limit).
  - Disc impaction becomes first order on dense stacks: up to 56% of the corona-section liquid lands on the discs.
- **Humidity mobility** (`stonelab.corona_air`, calibrated to Nouri 2011, validated on Ait Said 2019): corona power −4 to −26%.
- **Resolved disc-cell flow** with a Newton–Krylov solver: 4–30 s instead of 400–1,700 s. SIMPLE had falsely converged on ring_spray-0017 (G 70% low).
- **New `resolved_coarse_plus` / `resolved_plus` tiers** carry inertia, humidity mobility, growth, the resolved cell flow and self-consistent coupling. The plain tiers are unchanged.
- **Bug: corona-mist coupling.** Three fixed relaxed iterations could stop on the "quenched" side of a swing.
  - **129 of 990 stored resolved designs** showed a dead corona and outlet water above the inlet because of it. With the fix (`march_section(adaptive_iters)`), their median outlet goes from 6.5 to 0.86.
  - None beats the library's best, so the top rankings are unaffected. The library has not been regenerated yet.

## Watercap: the partner's real electrode, and how far the model is from it (2026-10-27)

Partner feedback (Brad) with a STEP of the emitter (Onshape AP242). Files + parse/onset scripts: `partner/brad_2026-10-27/`.
- **Device:** 150 mm ID grounded SS tube, 350 mm long; 8 plates at 31.25 mm pitch (stack 219 mm, centred); positive polarity, ~12 kV (30 kV supply at ~40%). Bench fan ~130 m³/h (~2 m/s, residence in the stack ~0.11 s).
- **Plate (from the STEP):** 0.5 mm sheet, an annular ring OD 90 / ID 70 mm (open centre), 3 x Ø4.3 tie-rod holes at r = 40 mm, 6 hooked arms ending in tabs bent 40° out of plane; the tab corners are the emitters, at r = 55.7 mm (gap to wall 19.3 mm), 4.4 mm above the plate.
- **Measurement:** 10.63 g/min leaving without corona, 3.73 with: 65% reduction. At 130 m³/h that is 4.2 g/kg, below any ambient humidity, so it must be liquid only (or the flow differs) -- ask. Deutsch-equivalent migration velocity 0.37 m/s.
- **The model cannot represent this device yet.** Axisymmetric smooth-disc onset (ionization criterion, 30 C, 25 g/m³): plate as a Ø90 disc 28.8 kV; as a Ø111 disc out to the tips 23.1 kV. So the current tiers predict zero corona and zero capture at 12 kV. An isolated hyperboloid tip at 19.3 mm: 4.8 / 6.0 / 8.5 / 11.6 kV for tip radius 0.05 / 0.1 / 0.25 / 0.5 mm (neighbour shielding will raise these). The tips are the whole device; they need the 3D unit cell (60° sector x one pitch).
- **Core bypass hypothesis:** the r < 35 mm core inside the rings is near field-free and carries 25% of the flow (1/7-power profile); radial mixing time (~1 s) >> residence (0.11 s). Most of the 35% that escapes may be core flow. Testable: blank the centre or measure the outlet radially.
- **Seawater ceiling:** exhaust saturated 27 C (Jan) / 34 C (Aug), seawater at 20 m 15.2 / 22.3 C: vapour ceiling 52% / 51% of the exhaust vapour if cooled to seawater itself, 42% / 41% through a closed fresh loop with a 3 K exchanger approach (`watercap_site.py` prints every month: 32-49%). Fresh water must stay in a closed loop (direct seawater contact contaminates the product).

### Seawater recooling and the pilot site (2026-10-27)

- `scripts/watercap_site.py`: the partner's monthly table as aux (`site_aux(month, intake="20m", base=...)`): saturated exhaust at the tube inlet, ambient, seawater at the intake depth. Exhaust T is partner data only for Jan (27 C) and Aug (34 C); other months are our linear interpolation in the ambient wet bulb, flagged `exhaust_interpolated`.
- `watercap_resolved`: aux `seawater_T_C` adds seawater recooling options. Spray >= sea + 3 K: seawater pumping only (20 m head, 5 K rise, eff 0.7, ~0.014 W per W rejected) plus the fresh loop's exchanger loss (50 kPa). Colder: chiller with its condenser on seawater. The cheapest option is taken (`recool_mode`). Design key `wall_coolant="seawater"` cools the wall at sea + 3 K and charges the wall heat's pumping (`wall_cooling_power_W`). StoneLab `spray_cfd` now exports `wall_heat_W` (one additive outlet key). Without `seawater_T_C`, every number is unchanged (the stored library stays reproducible).
- Check, cooled_wall-0070 at resolved_coarse (spray 2.2 L/min, wall U 60):
  | case | recovered L/h | recool mode | recool W | wall pump W | Wh/L total |
  |---|---|---|---|---|---|
  | stored aux (35 C exhaust, 25 C ambient) | 5.47 | chiller_air | 267 | 0 | 216 |
  | Aug site, spray 18.3 C | 4.72 | chiller_seawater | 293 | 0 | 255 |
  | + seawater-cooled wall | 5.07 | chiller_seawater | 291 | 14 | 240 |
  | + spray at sea + 3 K (25.3 C) | 4.00 | seawater_hx | 19 | 14 | 237 |
- **Finding:** with seawater-only recooling the whole thermal side (recool + spray pump + wall pump) is ~38 W, < 10 Wh/L; 899 W of the 237 Wh/L is the corona (this library design's ~40 kV disc operating point). Once seawater is in, energy per litre is a corona-power question, i.e. set by the electrode model. The seawater wall rejects ~1 kW for 14 W of pumping.
- Plant constants (approach, head, rise, exchanger loss) are order-of-magnitude placeholders, not a design.

## Watercap: the partner's literature, reviewed (2026-10-28)

Brad sent 38 DOIs (Cremaschi/Auburn, Reznikov, modified Kelvin-Thomson, corona condensation, MD). None had been read before; finding 1 rested on the classical bound plus Auburn's thesis. Four parallel reviews, per-paper notes stating what was actually read, synthesis in `partner/brad_literature/README.md` (uncommitted with the rest of `partner/`).

- **Finding 1 holds.** No paper shows net vapour removal from sub/saturated air without a cold sink or supersaturation. All sub-saturation theories use a dipole term added to Kelvin-Thomson (fitted to 1-10 molecule clusters; double-counts surface vapour enrichment on um drops); even at face value it gives <=1e-4 at corona-achievable charge. Auburn measured 0.6-3.1% vs 1.7% uncertainty; their 2026 growth law has no evaporation term (predicts condensation at 50% RH). Both scripts re-run and reproduce.
- **Partner's "asymptotic curve" quantified:** single-ion clusters hold ~9-100 H2O, 260-2950x latent heat at 12 kV; a 1 mA corona of such clusters is ~1e-3 g/min vs 6.9 g/min removed in his rig.
- **"Corona intensifies what's already happening" is what the literature shows:** cold walls (+16-57%, vanishing as cooling rises), nozzle expansion (ions reach but never exceed equilibrium wetness), steam-jet mixing. Ion nucleation needs S ~4 (Wilson 1897).
- **Steam-vent test bed** sits at S ~3-11, the ion-nucleation regime; cooling-tower plumes at ~1.0-1.4, so vent results will overstate tower performance. Model would need an ion-nucleus class (S >~3), steam-jet mixing with corona suppression, and an EHD multiplier at sub-dew-point walls.

---

## Blanket (CFS partnership pitch): gate 0, reproducing the BABY 1L TBR (2026-10-31)

**Goal.** A newwater-style simulator for a FLiBe immersion blanket in the ARC/CFS style, aimed at a partnership pitch to CFS's chief scientist. Blanket only; the TORAX plasma work stays separate. Same strategy as newwater: build on what we have, validate on public experiments, make fast evaluation in the browser the priority, run OpenMC reference jobs on AICR.

**Experimental anchor.** LIBRA BABY 1L (MIT/CFS): ~1 L of ClLiF salt (a FLiBe surrogate) irradiated by a 14 MeV A325 DT generator in the MIT vault. Open repos LIBRA-project/BABY-1L-run-{1..4} plus libra-toolbox, cloned to blanket/ext/ (gitignored, not ours). Each run has a measured TBR, the neutron rate, the irradiation schedule, cumulative tritium release in the bubbler (IV/OV, soluble/insoluble), and fitted k_top/k_wall mass-transfer coefficients. That supports a chain validation (neutron source → TBR → tritium release over time), not just one number.

**Setup.** `Dockerfile.openmc` (micromamba, conda-forge openmc>=0.15, libra-toolbox, openmc_data_downloader) and compose service `openmc`. ENDF/B-VIII.0 (NNDC) neutron data for all elements goes in blanket/xs/ (2.9 GB, 290 files, gitignored).

**Result** (`blanket/baby1l_tbr.py`, their model verbatim, 100 batches x 1e4, 24 threads, 113 s wall):

| | TBR |
|---|---|
| ours (their model, our data install) | 2.137e-3 ± 0.034e-3 |
| LIBRA's published modelled value | 2.080e-3 ± 0.027e-3 |
| measured run 1 / 2 / 3 / 4 | 2.53 / 2.15 / 4.03 / 2.58 e-3 |

Ours vs theirs differs by 1.3σ combined (most likely data-library version; not chased). Model vs measured: runs 1, 2 and 4 come out 0-17% above our model; run 3 is 1.9x and is LIBRA's own outlier. Leakage fraction from the 50 cm sphere is 0.005. **Gate passed: our OpenMC install and data reproduce their model.**

**Next.** (a) Measure how much of the TBR comes from neutrons returning off the vault walls (BABY with the vault removed), because a browser tier can't carry the vault. (b) Generate multigroup cross sections from OpenMC for the browser tiers. (c) A parametric ARC-class blanket reference model (first wall / VV / Be / FLiBe tank) to sweep on AICR.

### Blanket, 2026-10-31 later: ARC reference model, geometry parity, FLiBe-1L found

- **Room return in BABY 1L** (`blanket/baby1l_novault.py`): with the vault removed (vacuum at the 50 cm sphere) TBR is 1.969e-3 ± 0.029e-3, vs 2.137e-3 with it, so the room adds about 8.5%. A browser tier models BABY in free space and multiplies by 1.085.
- **ARC reference model** (`blanket/arc_model.py`, parametric OpenMC CSG, axisymmetric). Built from Sorbom 2015: the Fig. 2 inboard build, the §5.4.3 VV layers (1 cm W, 1 cm Inconel 718, 2 cm FLiBe, 1 cm Be, 3 cm Inconel), 90% Li-6, and a squared tank/TiH2/coil box as in the Fig. 27 MCNP model.
  - Assumptions the paper doesn't fix: first wall Miller R0=333, a=113, kappa=1.84, delta=0.1. Divertor and support columns omitted. Tank and shield extents read off Fig. 27.
  - Baseline (1M histories, photons on): **TBR 1.136 ± 0.001** vs the paper's 1.10 at 1 cm W.
  - Heating (MW): fw 54.8, vv_in 29.9, channel 74.5, be 18.4, vv_out 63.9, blanket 239, tank 1.7, shield 3.8, coil 0.010; total 486, i.e. M = 1.16 on 420 MW of neutrons.
  - Table 6 matches for inner VV (26), shield (2.8) and TF (0.014). It doesn't for channel, multiplier or outer VV (33/81/18). An 81 MW deposit in 1 cm of Be is implausible, so the table labels are suspected. Open.
- **Benchmarks file** `blanket/benchmarks.json`: BABY 1L, FLiBe-1L, ARC Fig. 30 digitised (+/-0.005), Table 6, ARC thermal figures, FESTIM ARC (Dark 2026: 243 mg inventory, ~30 min to steady state, D0=6.75e-6 m2/s, ED=0.615 eV, Sc_t 0.5).
- **Fig. 30 sweep (in progress)**: W first wall, ours/paper: 0.2 cm 1.077/1.065, 0.6 1.112/1.087, 1.0 1.136/1.099, 1.4 1.153/1.108. Our TBR rises about twice as steeply with W thickness. The leading hypothesis is a stronger W (n,2n) in ENDF/B-VIII than in their 2015 library; to check with the other materials.
- **Browser transport started**: StoneLab branch `blanket` (worktree ~/Projects/StoneLab-blanket), `packages/physics/src/neutron`. It holds BlanketGeometry (SDF grid + boxes) and a CPU reference multigroup delta-tracking Monte Carlo (implicit capture with multiplicity, P3 to tabular cosines, PCG32, collision estimator).
  - **Geometry parity passed**: 20,000 random (R, Z) points against OpenMC's `geometry.find` on the identical model, 0 mismatches (test/neutron/geometry.test.ts, data from `blanket/geom_points.py`).
- **Lit review** (agent; `blanket/refs/lit_review.md`). Biggest find: **LIBRA FLiBe-1L runs 1-2**, real natural-Li FLiBe, MIT license, repo data with no paper yet. Measured TBR 3.33e-3 ± 0.25e-3 (run 1, 2.6e8 n/s) and 2.48e-3 ± 0.21e-3 (run 2, 1.9e9 n/s), vs their OpenMC 3.23e-3. The two runs differ by ~2.6 sigma.
  - Other leads: MSRE tritium balance (ORNL-CF-71-7-8), OKTAVIAN LiF sphere plus LLNL pulsed spheres, HTM property sets, Ambrosek 2009 FLiNaK heat transfer.
- **Compute**: 8 vega-train containers (another workstream, ~14 h old) hold all 32 cores, so OpenMC runs here crawl. Plan is to move OpenMC to AICR.
- **Gate 1 attempt 1 VOID**: run with `VITAMIN-J-42`, which is the VITAMIN-J *photon* group structure (1 keV-50 MeV), not a neutron one. Neutrons below 1 keV fell outside every tally, so the CE TBR read 1.068 instead of 1.136 and MG-vs-CE read +17%. Neither number means anything. Rerunning with VITAMIN-J-175 (1e-5 eV to 19.6 MeV) and ECCO-33. Check a group structure's range before using it.
- **FLiBe-1L reproduced** (`blanket/baby1l_tbr.py - FLiBe-1L-run-1`, LIBRA's model verbatim): ours **3.2305e-3 ± 0.063e-3** vs their 3.2286e-3. Measured run 1 is 3.33e-3 ± 0.25e-3 (+3%, inside 1 sigma); run 2 is 2.48e-3 ± 0.21e-3 (−23%, 3.6 sigma). Run 2's deficit is LIBRA's open question (it used a different generator, see data/neutron_generator). Show both runs.
- **Gate 1 with VITAMIN-J-175, P3 Legendre, no transport correction**: CE TBR 1.1352 (matches the baseline). OpenMC MG on the same geometry gives **1.2475 (+9.9%)**. Heating is high near the plasma (fw +11%, channel +13%) and low deeper in (vv_out −12%, blanket −9%, shield −39%, coil −73%): MG neutrons don't penetrate. Suspect: P3 plus clipping can't carry the forward-peaked 14 MeV elastic scattering, so too much large-angle scattering. Next: a 64-bin cosine histogram (mgxs_gen.py FMT=hist64), which is also simpler to sample on the GPU.
- vega-train containers (8, ConStellaration grounded-walk SOAP runs, started ~01:00 UTC 10-31) **paused** with `docker pause`, not killed. The user wasn't sure they're needed. `docker unpause $(docker ps -q --filter name=vega-train-run)` resumes them.
- AICR: OpenMC image as apptainer sif at /scratch/slater_victoroff_aihub/blanket/img/openmc.sif; data in blanket/xs; `sbatch -c N -J name run.sbatch blanket/<script>.py args` (sources in ~/runs/blanket/aicr/).
- **Fig. 30 sweep done** (`blanket/fig30_sweep.py`, 40 runs x 300k histories, TBR sd ~0.002; results in runs/fig30_sweep.json). Ours minus paper, 0.2 to 2.0 cm:
  - Inconel +0.001 to +0.010, CFC +0.001 to +0.010.
  - W +0.012 to +0.060, Be +0.009 to +0.074.
  - Linear slopes (TBR/cm), ours/paper: Inconel −0.033/−0.037, CFC −0.023/−0.028, W 0.052/0.025, Be 0.092/0.055.
  - **Non-multiplying first walls match to <=0.01 everywhere**, so the base model (source, geometry, FLiBe breeding) agrees with the paper's MCNP. **Multiplying walls gain about 1.7-2x the paper's TBR per cm.** Be shows it too, so it's not W data alone.
  - Candidates, untested: extra neutrons are worth more in our model (no 8 cm W divertor over 17% of the lower VV, no support columns, guessed outboard tank depth), and ENDF/B-VIII vs their 2015 library.
  - Open, logged; to be shown as such.
- **Fast thermal tier** (StoneLab `src/neutron/thermal.ts`, test/neutron/thermal.test.ts): Sorbom eqs. 30-33 on the paper's own inputs give channel outlet 826 K (paper 823), peak Inconel 1036 K (1030), bulk outlet 887 K (900, using our 239 MW bulk heating; the paper has no bulk figure). Re 25.9k, Pr 14.4, Nu 227, film dT 57 K, inner-VV conduction 154 K.
- **Browser transport verified** (StoneLab `blanket`, src/neutron/gpu.ts):
  - **Exporter bug fixed first**: OpenMC's XSdata.scatter_matrix already holds nu-scatter. Multiplying by multiplicity_matrix counted (n,2n) twice and gave TBR 1.87.
  - **CPU reference on the 175-group P3 pack** (converted to a 64-bin histogram, negatives clipped): TBR 1.148 ± 0.002. That is +1.1% vs CE (1.135), vs OpenMC's own MG mode at 1.248 on the same moments. The OpenMC MG gap is likely in how each code turns P3 into a sampling table; the hist64 library settles it, since both codes then sample identical bins.
  - Heating vs CE: fw +13%, vv_in +11%, channel +8%, be +6%, vv_out +1%, blanket −7%, shield −23%. That is still the penetration deficit, expected to shrink with hist64.
  - **WGSL kernel vs CPU reference**, same seed and histories (test/neutron/gpu/transport.test.ts, Dawn in Node, 40k histories): TBR 1.147517 vs 1.147508; every layer's heating within 0.03%. Histories track nearly identically despite f32. Speed is **203k histories/s on the RTX 5000 Ada** (4096-history dispatches) vs 7.5k/s for the CPU reference, so 1M histories take ~5 s.
- **Gate 1 PASSED with 64-bin cosine histograms** (VITAMIN-J-175, `mgxs_gen.py VITAMIN-J-175 hist64`, pack `neutpack/VITAMIN-J-175_hist64`, 72.8 MB). GPU transport, 1M histories in **0.38 s (2.65M histories/s**, 65k-history dispatches, RTX 5000 Ada via Dawn), vs OpenMC CE on the same ARC baseline:
  - TBR **1.1340 ± 0.0005** vs 1.1352 (−0.1%).
  - Heating (MW, GPU / CE): fw 51.31/51.07, vv_in 40.54/40.41, channel 73.05/73.06, be 15.59/15.61, vv_out 74.72/74.55, blanket 224.20/224.27, tank 1.084/1.090, shield 4.06/4.01. Every layer within 1.3%; the coil has too few counts.
  - **P3 was the problem**: the clipped Legendre pdf can't hold the forward-peaked 14 MeV elastic scattering, so P3 under-penetrated (shield −23%) and over-heated the layers near the plasma.
  - Caveat to measure next: cross sections weighted on the baseline's spectrum. Accuracy for other designs (first-wall material and thickness, enrichment) must be checked against CE.
- **Tritium fast-tier sanity check vs FESTIM ARC (Dark 2026)**:
  - Their outlet flux is 1.0 mg/s at 0.90 mg/m3, so Q ≈ 1.1 m3/s. That matches Sorbom's 18 x 0.3 m2 x 0.2 m/s = 1.08 m3/s.
  - Our production from TBR 1.135 at 525 MW is 1.06 mg/s.
  - Our FLiBe volume is 300 m3 (blanket 295 + channel 4.4; plasma region 153 m3 vs Table 1's 141), so tau = V/Q ≈ 270 s.
  - Inventory limits: plug flow P tau/2 = 143 mg, well mixed P tau = 286 mg. Their 243 mg sits between, near the mixed end, consistent with the turbulence-dominated transport they report.
- **OpenMC's own MG mode is the outlier, not our transport.** On the identical hist64 library: OpenMC MG TBR 1.233 (+8.6% vs CE), heating vv_out −12%, shield −20%. Our GPU transport on the same data: 1.1340, every layer within 1.3% of CE.
  - Most likely our MG-mode setup gets an absorption/multiplicity convention wrong (OpenMC MG samples scatter, then weights by multiplicity_matrix; how it pairs with our 'absorption' and 'total' tallies is the suspect). Not chased: nothing downstream uses OpenMC MG mode.
  - The "match OpenMC MG within noise" gate is replaced by "match OpenMC CE", which is the physics reference anyway.
- **Generalisation, W first-wall thickness, baseline cross sections** (scripts/neutron-fw-sweep.ts, 1M histories each vs the Fig. 30 CE sweep at sd ~0.0023): diff −0.002 to −0.003 for 0.2-1.4 cm; −0.006, −0.010, −0.008 at 1.6, 1.8, 2.0 cm (thicker W self-shields beyond what the 1 cm spectrum weighting carries).
- AICR library jobs submitted (VITAMIN-J-175 hist64; fw_material Be/CFC/Inconel; li6_pct 7.5/30/60), waiting on the sif build. In apptainer, call /opt/conda/bin/python: the micromamba image only puts python on PATH through its docker entrypoint.
- **Sparse neutpack v2**: only 17% of (g, g') pairs transfer, so rows are stored sparse (row_ptr, tr_g, tr_cdf, a cosine CDF per transfer). 73 MB → **12.45 MB raw, 3.2 MB gzip -9**. Results unchanged (GPU TBR 1.13405 both ways). GPU vs CPU test still passes (1.13398 vs 1.13377, within errors). **4.26M histories/s** (1M in 0.23 s).
- **Design evaluation in the browser stack** (StoneLab src/neutron/design.ts: transport, then fast thermal, then residence-time tritium; plus an (R, Z) heating/tritium map at 2 cm and fast flux on the TF face and first wall). ARC baseline, 2M histories, **0.86 s**:
  - TBR 1.1341 ± 0.0003, M 1.158, nuclear 486 MW.
  - Heating (MW): fw 55.1, vv_in 30.0, channel 74.5, be 18.4, vv_out 63.9, blanket 238.5. That matches the OpenMC photon-coupled baseline after the per-cell **photon redistribution factors** (coupled n-gamma heating / local kerma heating, baseline run): fw 1.07, vv_in 0.74, channel 1.02, be 1.18, vv_out 0.86, blanket 1.07, tank 1.53, shield 0.95. Without them, local deposition overstates vv_in by 35%.
  - Our vv_in (30 MW) is close to Sorbom's Table 6 "Inner VV" (26 MW). So Table 6 most likely leaves out the 1 cm W tile's own ~55 MW (consistent with the earlier suspicion about its rows).
  - Thermal: channel outlet 837 K, bulk outlet 904 K (paper 900). **Peak inner-VV 1207 K vs paper 1030 K**: we also send the W tile's 55 MW through the inner VV, so q is 0.60 MW/m2 vs their 0.32. On the paper's own inputs the same model gives 1036 K. This is a stated modelling difference, not a bug.
  - Tritium 1.06 mg/s; inventory 147-293 mg (plug to mixed), tau 277 s.
  - **Peak TF fast fluence** (inboard face, 5 cm, |Z|<1 m): 5.3e17 n/cm2/FPY, so 5.7 FPY to 3e18, vs Sorbom's 9 FPY. Same order; the coil/shield geometry is ours.
  - FW fast flux 5.4e14 n/cm2/s.
- Sparse pack + map: 3.55M histories/s.

### Blanket, 2026-10-31: reduced thermal-hydraulics model (StoneLab branch `blanket-thermal`, 69633f0)

- Worktree ~/Projects/StoneLab-blanket-thermal. Generic core in `packages/physics/src/thermal/` (exact 1-D multilayer slab conduction with T-dependent k, Dittus-Boelter/Gnielinski, FLiBe/Inconel 718/W/Be property sets, duct energy balance). Thin ARC layer in `src/blanket-thermal/`. 1.8 ms per evaluation, 164/164 tests pass. Validation note: docs/blanket-thermal.md.
- Verification: closed-form slabs to 1e-16; T-dependent k matches an independent finite-volume solver at second order; energy balance residual ≤ 5e-16.
- **Given Sorbom's own inputs it reproduces his numbers**: peak Inconel 1032 K vs 1030/1034, outlet 826 K vs 823/826. Sorbom took FLiBe viscosity at 950 K (6 mPa·s), but the channel runs at 800-835 K (11-12 mPa·s), so the film drop is ~23% larger than he assumed.
- **With our OpenMC baseline heating: peak Inconel 1202 K, peak W 1232 K**, i.e. 279 K over a 923 K long-term Inconel limit. The cause is the inner wall: OpenMC puts W 54.8 + inner VV 29.9 MW there, vs Sorbom's 26 MW with no W row. **Open item for neutronics**: W photon heating, and whether Sorbom's "inner VV" includes the tile.
- Sensitivities on peak Inconel: inner Inconel 0.5 cm -138 K, W 0.5 cm -83 K, flow x2 only -61 K, film-coefficient ±15% gives +21/-15 K.
- Assumed: exponential-in-depth heating shape (OpenMC gives region totals only), planar slabs, no ribs/columns/divertor, unirradiated k. Romatoski/Inconel/W/Be property values were taken from recall, not re-read from the sources; the ORNL-4658 values were checked against the local copy.
- **Library packs vs their own CE runs** (scripts/neutron-variants.ts, 2M histories, local-deposition heating; runs/variant_check.json). TBR GPU/CE (rel):
  - base 1.1340/1.1352 (−0.11%)
  - Be wall 1.1424/1.1429 (−0.04%)
  - CFC wall 1.0298/1.0292 (+0.06%)
  - 30% Li-6 1.0815/1.0849 (−0.31%)
  - 60% Li-6 1.1223/1.1247 (−0.21%)
  - Worst layer heating per pack: ≤1.1% (fw).
  - Mixed combinations (e.g. a Be wall at 30% Li-6 = enrichment pack + Be-wall fw cell) are not yet checked against CE.
  - Variants use the baseline's photon factors (no per-variant photon run yet).
- **Simulator page v1** (Vega blanket_web/: index.html, app.js, build.py; engine = StoneLab apps/blanket, 60 KB; packs ~3.2 MB gz each). Served locally on :5195 and checked in the Loom harness Chrome.
  - ARC baseline Fast tier (1e5 histories) 0.32 s incl. geometry: TBR 1.132 ± 0.003, peak VV 1207 K, 146-293 mg, M 1.155, tank outlet 904 K.
  - The engine refuses designs whose first-wall material or Li-6 enrichment has no pack (it used to snap to the nearest one silently).
- **All 7 library packs vs their own CE** (Inconel wall 1.0209/1.0201 +0.08%; natural Li 0.9594/0.9647 −0.55%, the worst; others as above). Every pack is within 0.55% on TBR and 1.2% on any layer's heating.
- **TF peak-fluence tally needed variance reduction**: 4M-history runs scattered 46% (heavy tail). The roulette floor alone did nothing.
  - **Geometric splitting** inboard of the tank wall (one level per 10 cm, up to 2^6, 12-deep per-thread stack): first version **BIASED +140%** (1.21e-4 vs a 400M-history unsplit 5.09e-5 ± 0.25e-5 track/source). It split at a tentative-collision point before the collision was decided, so the copies skipped it and over-penetrated.
  - Fixed by splitting at the start of each step, from the fully processed state: 5.27e-5 ± 0.23e-5 with 40M (agrees, 0.5 sigma), about 10x cheaper. GPU and CPU still agree to 7 digits; TBR unchanged.
  - Converged ARC TF-face life ≈ 8 FPY vs Sorbom's 9. A single 4M browser run read 10.8 ± 12%: batch errors understate this heavy tail, so Resolved is now 8M.
- **Converged TF-face life** (10 x 8M histories, split): 3.41e17 n/cm2/FPY, rel sd 8% per run, so **8.8 ± 0.2 FPY vs Sorbom's 9 FPY**. The browser's single 8M runs read 10.1-10.8, slightly high draws of the same estimator.
- Page with all 7 packs: ARC baseline Fast 0.19 s, Resolved (8M) 4.5 s in the harness Chrome; Resolved TBR 1.1343 ± 0.0002 vs OpenMC 1.1360 ± 0.0012.

### Blanket, 2026-10-31 evening: the LIBRA experiments in the browser tier

- `blanket/libra_simple.py`: LIBRA's crucible stack only (generator tube, lead bricks, HDPE supports and table → air), free space (vacuum at the 50 cm sphere). Outputs: OpenMC CE TBR, a per-material 175-group hist64 library, an (R, Z) material raster (0.05 cm, from OpenMC's C++ id_map), and the A-325 source as 9 angle bins x group spectra. `export_neutpack.py --libra <repo>` packs it (6.7 MB + 2 MB raster).
- StoneLab: RasterGeometry plus a point source as **mode 1** of the same kernel (geom buffer now u32: packed bytes plus bitcast floats). Breeding regions are configurable; no map, splitting or TF tally in mode 1.
- Results (test/neutron/gpu/libra.test.ts):
  - GPU vs CPU reference, 200k histories: 1e-4 (BABY) and 1e-8 (FLiBe) relative.
  - GPU at 20M histories vs OpenMC CE on the identical simplified model: **BABY 1.7458e-3 ± 0.0039 vs 1.7205e-3 ± 0.017 (+1.5%)**, **FLiBe 2.9708e-3 ± 0.0052 vs 2.9265e-3 ± 0.027 (+1.5%)**. 0.13-0.18 s each.
  - The +1.5% appears in both cases. Suspects: 0.05 cm raster at the 0.3 cm Inconel walls, and the Air domain averaged over 10 cells. Open.
- **Chain to measurement**:

  | | BABY 1L (ClLiF) | FLiBe-1L (FLiBe, nat Li) |
  |---|---|---|
  | browser, simplified | 1.746e-3 | 2.971e-3 |
  | OpenMC CE, simplified | 1.721e-3 | 2.927e-3 |
  | OpenMC CE, LIBRA full model (vault, tube, lead, table) | 2.137e-3 (x1.242) | 3.231e-3 (x1.104) |
  | LIBRA's published model | 2.080e-3 | 3.229e-3 |
  | measured | 2.53 / 2.15 / 4.03 / 2.58 e-3 | 3.33 ± 0.25 / 2.48 ± 0.21 e-3 |

  The browser times the full/simplified factor gives 2.168e-3 (BABY) and 3.279e-3 (FLiBe).

### Blanket, 2026-10-31: 2-D (R, Z) vessel temperature field (StoneLab `blanket-thermal` fe68674)

- New core solver `packages/physics/src/thermal/axisym.ts`: steady axisymmetric finite-volume conduction on a curved periodic band, T-dependent k by Picard iteration, mixed boundary conditions. The linear solve reuses StoneLab's `GridSolver` (multifrontal LU, wasm `Multifrontal` when installed). HeatSolver (explicit, uniform grid) and the FFT Poisson kit don't fit 1 cm curved layers with k(T). Blanket wiring: `src/blanket-thermal/field2d.ts` `evaluate2D(design, {map})`. The map is a plain array plus grid (GpuTallies.map layout); gpu.ts is not imported.
- Verification: manufactured solution converges at second order (0.063 to 0.0011 K); matches the 1-D model to 0.05 K in the flat limit; energy balance closes to ≤ 1e-14. Mesh-converged to ≤ 0.7 K. 170/170 physics tests pass.
- **Result, on a 64M-history heating map: peak inner Inconel 1236.9 K, peak W 1269.5 K, both at the outboard just below the midplane (R 4.46 m, Z −0.31 m).** The page's uniform 1-D gives 1207 K at the bottom of the inboard outlet. Breakdown: +37 K from the map's poloidal shape (outboard-midplane heating 1.23× the mean; 1-D with the same shape gives 1241 K), −4 K from genuine 2-D effects (wall curvature, poloidal conduction). With uniform heating, 2-D is 9 K below 1-D: the 1-D peak sits on a flow-junction step that 2-D conduction smooths out.
- Main uncertainty: poloidal smoothing width of the heating map, 0 to 40 cm, gives 1244 to 1232 K. Depth-profile assumption ≤ 3 K.
- 30-68 ms per evaluation (Node, warm). Field export follows the MapGrid convention (`T` in K, region codes).

### Blanket, 2026-10-31 night: validation page, tank tritium, 2-D vessel temperatures

- **Validation page** (blanket_web/validation.html + validation.js; data assembled by build.py from benchmarks.json, OpenMC runs and runs/validation_browser.json, which StoneLab scripts/validation-collect.ts writes in ~90 s).
  - Sections: LIBRA chain to measurement (live "run in this browser": FLiBe-1L 0.55 s, BABY 0.64 s for 20M histories incl. pack load); browser vs OpenMC on all 7 ARC sets; Fig. 30 small multiples; magnet life; temperatures; tritium vs FESTIM; open items.
  - Palette validated for dark mode (OpenMC #3987e5, measured #d95926, browser #199e70, published #c98500), plus marker shapes.
- **LIBRA release curves tried and dropped.** In 5 of 6 runs our port of LIBRA's 0-D release model reproduces the counted total exactly with their own TBR (measured TBR is counted tritium over fluence, so this is circular). BABY run 4 fails (31.8 vs 54.9 Bq): two generator configurations, one published neutron rate. The curve shapes come from LIBRA's fitted k_top, and the FLiBe runs release in two stages one k cannot describe. Totals only; release dynamics listed as unvalidated.
- **Tank tritium transport** (StoneLab src/neutron/tritium.ts, on the EHD tier's sparse solver):
  - Model: potential flow through the tank (inlet bottom, outlet top, VV an obstacle), mixing-length nu_t (I 0.1, l_max 0.07 m, Sc_t 0.5), upwind FV steady transport of the bred-tritium map, clean inlet, Sieverts permeation through the 3 cm Inconel tank wall (HTM data).
  - ARC baseline: **133 mg** in the salt (FESTIM 243), outlet **0.98 mg/m3** (FESTIM 0.90), mass balance 1e-9, 4 cm grid converged (2 cm 166 / 4 cm 165 / 8 cm 150 mg before the channel change), turbulence knobs < 2%, 0.25 s.
  - The cooling channel's tritium (~25% of production) goes straight to the outlet: seconds of residence; FESTIM finds the channel exhaust is a low-concentration jet. Seeding it into a few top cells made a hotspot artifact. With it in the tank the inventory was 165 mg.
  - **Permeation 0.073-3.5% of bred**, spanning the FLiBe solubility sources (Calderoni 2008, Nakamura 2015, Field 1967, Malinauskas 1974: ~3 decades apart at 850 K). Selectable on the page.
- **2-D vessel temperatures** from session sl8rv-41's `blanket-thermal` (merged into StoneLab `blanket` at cd9c9e8). design.ts calls evaluate2D with our per-layer heating as totals and the map's poloidal shape.
  - ARC baseline: peak inner Inconel **1240 K** at R 4.45, Z −0.31 (outboard, below the midplane); W face 1273 K; Be 945 K; outer Inconel 1069 K; energy closure 1e-14; 68 ms. The 1-D estimate is 1207 K.
  - Flag: peak channel velocity 2.46 m/s > Sorbom's 2 m/s corrosion limit (equal-dp branch split).
- Harness Chrome (port 9333) lost WebGPU ("Failed to create WebGPU Context Provider", GPU process disabled) late in the session. Restarting it would kill another session's Loom tab (5213), so it was left for the user.

### Blanket, 2026-10-31: vessel dpa and He

**Goal.** Report what limits vacuum-vessel life, dpa/FPY and appm He/FPY in the inner VV (Inconel 718), peak and location, live with the design. Until now the simulator reported only fast flux.

**CE reference** (`blanket/damage/arc_damage.py`; imports arc_model.py unchanged; neutron-only, 4M histories baseline local, 4M per variant on AICR; results in `blanket/damage/runs/VITAMIN-J-175*/result.json`):
- Tallies per cell x VITAMIN-J-175: flux, `damage-energy` (MT 444, NJOY HEATR Lindhard damage energy), `(n,Xa)` (MT 207). The inner VV is split into 4 radial sublayers of 0.25 cm (offsets of the FW polygon). A 1 cm cylindrical (R, Z) mesh x sublayer tally is summed into 10-degree poloidal sectors about (R0, 0). Element volumes are subsampled, then rescaled to the exact sublayer volume.
- NRT: dpa = 0.8 T_dam / (2 E_d), with **E_d = 40 eV** (Inconel 718: Ni/Fe/Cr, ASTM E693 practice), applied to the summed damage energy. Volumes come from shoelace solids of revolution of the mitred offset polygons, exact for OpenMC's geometry.
- Inconel 718 as arc_model.py: wt% Ni 52.5, Cr 19.0, Fe 18.5, Nb 5.1, Mo 3.05, Ti 0.9, Al 0.5, Co 0.47, Mn 0.18, Si 0.18, C 0.04; 8.19 g/cm3 = 8.527e22 atoms/cm3. 525 MW, 1.864e20 n/s, FPY = 3.15576e7 s. Neutron wall loading on our 213 m2 FW: **1.97 MW/m2**.
- **ARC baseline (W 1 cm, 90% Li-6), per FPY, layer averages:**

| | dpa (NRT) | He appm | Sorbom 2015 Tab. 9 (MCNP) | Kuang 2018 (avg) |
|---|---|---|---|---|
| inner VV (1 cm Inconel) | **15.5** | **233** | 44 / 280 | 27.7 / 208 |
| outer VV (3 cm) | 9.3 | 125 | 26 / 140 | 16.4 / 104 |
| tank wall | 0.051 | 0.62 | 0.14 / 0.58 | |
| W first wall (E_d 90 eV) | 3.3 | 3.2 | | |

- **Inner-VV peak: outboard midplane (theta 350-10 deg, theta = atan2(Z, R-R0)).** Sector average 18.8 dpa / 297 appm; plasma-facing 0.25 cm of that sector 19.6 dpa / 313 appm (sd 0.2%). Peak/average 1.216 (dpa), 1.274 (He). Poloidal minimum near the top/bottom (theta 100 and 250 deg: 12.2 dpa); the inboard midplane is 17.1. Radial drop across the 1 cm: 16.2 to 14.8 dpa (−9%).
- **Peak/average is design-stable**: 1.208-1.227 (dpa) and 1.249-1.296 (He) over all 9 designs (W/Be/CFC/Inconel walls, Li-6 7.5-90%, FW 2 cm, inner VV 2 cm). The peak is always the outboard midplane sector.
- Design trends (inner VV dpa / He): FW 2 cm 13.8/185; inner VV 2 cm 14.6/211; Be wall 16.8/278; CFC 16.3/279; Inconel wall 15.2/245; Li-6 7.5% 16.0/234. Enrichment barely matters (+3%); a non-W wall raises He 20% (W's (n,2n) softens the spectrum below the (n,alpha) thresholds).
- **Sanity**: Fe-56 MT 444 at 14.1 MeV is 2.58e5 eV·b, i.e. 2580 b NRT dpa. The inner VV's spectrum-averaged sigma_dpa is 700 b (total flux 7.0e14, 66% > 0.1 MeV), so ~1.1e21 n/cm2 per dpa. That is the textbook fusion-FW scale (~10 dpa/FPY per MW/m2 in steel; we get 7.9 per MW/m2 behind 1 cm W). **He agrees with both MCNP studies (−17% vs Sorbom, +12% vs Kuang), and the tank He matches Sorbom (0.62 vs 0.58). dpa is 1.8x below Kuang and 2.8x below Sorbom.** Our He/dpa is 15 appm/dpa (Kuang 7.5, Sorbom 6.4). For a Ni-rich alloy (Ni-58 (n,alpha) is large) a higher He/dpa than steel's ~10 is expected. Neither paper states its dpa method or E_d. Our MT 444 scale is checked directly and the flux-to-dpa ratio is standard, so we attribute the gap to their dpa definition (e.g. a damage cross-section set or E_d) and treat it as open, to be shown. Not chased further.
- Ni-58 (n,gamma) Ni-59 (n,alpha) two-step He: thermal flux in the inner VV is ~0 at 90% Li-6 (< 1e11 even at 7.5%), so only the epithermal 203 eV Ni-59 resonance remains. 9% of the inner-VV flux is in 1 eV-10 keV. A crude 1/E estimate gives ~1 appm in the first FPY, growing ~t², a few % of direct He over a 5 FPY life. Not computed: Ni-59 isn't in the local data library.

**Browser tier** (StoneLab branch `blanket-damage`, worktree ~/Projects/StoneLab-blanket-damage, c4f0129 + 5fa47a6; src/neutron/damage.ts, scripts/neutron-damage.ts, test/neutron/damage.test.ts):
- Sidecar `blanket/damage/runs/<VITAMIN-J-175{TAG}>/coeffs_damage.npz` (+ `.json` manifest; `damage_sidecar.json` for TS). Per cell, in coeffs.npz's order (fw, vv_in, channel, be, vv_out, blanket, tank, shield, coil), [9, 175], group 0 highest:
  - `sig_damage` = CE damage-energy/flux, eV/cm
  - `sig_he` = CE (n,Xa)/flux, 1/cm
  - plus `atom_density` (atoms/cm3), `Ed_eV` (0 = no dpa), `ce_flux`, `group_edges`
  - TAGs match mgxs_gen/export_neutpack: `_fw_material-Be` etc.
- Region rate = sum_g track[r,g] x R_g. The validation folds the CPU reference's flux[r*G+g]. On the GPU the same sum accumulates per tentative collision, like kerma: `f * xs[oDmg + cg]`, `f * xs[oHe + cg]` (owner session wires it). `damageFromRates(dmgEV, heAtoms, sidecar, geom, S, fill)` converts it. Inner-VV peak = live layer average x the sidecar's CE peak/average ratio.
- **Browser (CPU reference, 400k histories, 4 seeds, 53 s) vs CE, inner/outer VV:**
  - baseline: dpa +0.31% / +0.16%, He +0.56% / +0.11% (SE ~0.35%)
  - Be/CFC/Inconel walls: within 0.25%
  - Li-6 30/60/7.5%: dpa within 0.2%, He +0.4-0.5%
  - Geometry variants with the baseline pack and baseline responses (as the browser runs them): FW 2 cm −0.1% / +0.5%, inner VV 2 cm +0.4% / +0.5%. Peak: FW 2 cm 16.70 vs CE 16.86 (−1.0%), inner VV 2 cm 17.86 vs 17.81 (+0.3%).
  - Baseline Inconel responses on the Be/CFC/Inconel-wall packs: VV layers still within 0.4%. **The VV responses are design-insensitive.** Only the fw cell needs its own material's responses.
- Tank wall reads 1-8% low in every design (1-2 sigma each, consistent sign): the known MG deep-penetration deficit. Irrelevant to VV life; matters only if the tank's 1 appm reweld criterion is shown (0.62 appm/FPY, so 1.6 FPY to 1 appm vs Sorbom's ~2 years).

**Limitations:**
- NRT dpa, not arc-dpa: for Fe/Ni at these PKA energies arc-dpa is ~0.3-0.4x NRT.
- E_d is a convention.
- No transmutation burn-up, no Ni-59 two-step.
- No divertor or support columns (the 8 cm W divertor shields 17% of the lower VV, so the outboard-midplane peak is unaffected).
- 175-group responses are weighted on each design's own CE spectrum in each cell.
- Peak/average is a CE constant (stable to ±1.5% across 9 designs), not a live tally.
- "Lifetime" needs a criterion, which is not a code allowable for Inconel 718 under fusion neutrons. Sorbom cites ferritic steel at 150-200 dpa and martensitic steel at 500 appm He. At the 313 appm/FPY peak, 500 appm is reached in **1.6 FPY**; 150 dpa takes ~8 FPY. So He, not dpa, is the binding number for a Ni alloy.

### Blanket, 2026-10-31 late: open items closed, damage + 3-D view wired in

- **LIBRA +1.5% explained.** A 0.025 cm raster changed nothing (BABY +1.43 → +1.35%, FLiBe +1.23 → +1.31%). With 20M-history OpenMC references (10x) the gap is **+0.49% (BABY) / +0.45% (FLiBe)**, about 1.7 sigma. The 2M-history references had ±1% noise, correlated between the two experiments (same seed, near-identical geometry). The libra_* packs and runs are now the 20M-history ones (simplified CE 1.7310e-3 / 2.9493e-3; browser 1.7415 / 2.9726 e-3).
- **Per-variant photon factors** (AICR arc_model photon runs per variant). The fw factor ranges 0.81 (Inconel wall) to 1.14 (Be wall) against the baseline's 1.07 used before. Inconel-wall fw heating had been ~30% high. All 6 variant packs re-exported with their own factors.
- **Mixed packs checked** (scripts/neutron-combos.ts vs AICR CE runs combo_*): Be wall + 30% Li-6 browser 1.1410 vs CE 1.1424 ± 0.0017 (−0.13%); CFC + 60% 1.0377 vs 1.0397 ± 0.0015 (−0.19%). Inconel + 7.5% and Be + 7.5% were still running at writing. (Be + 30% equalling Be + 90% (1.142) is physics: Be multiplication offsets the lower enrichment.)
- **Vessel dpa / He** (session sl8rv-41's StoneLab `blanket-damage`, merged; sidecars in blanket/damage, committed here at their request). Two more per-region kernel accumulators (damage energy, He atoms), folded like kerma. The engine loads each pack's damage.json and composes the fw cell like the cross sections.
  - GPU, 8M histories: inner VV **15.47 dpa / 233.7 appm He per FPY vs CE 15.47 / 233.1**; outer VV 9.28 / 125.5 vs 9.27 / 125.5. Peak (× CE ratio) 18.8 dpa / 298 appm.
  - New page KPI: **"Vessel helium limit" 1.7 FPY** to 500 appm at the peak.
  - Our dpa is 2-3x below Sorbom (44) and Kuang (27.7); He agrees within ~15%. Open.
- **3-D cutaway** (sl8rv-41's apps/blanket-view, "bare" chrome) is the "3D" toggle in the simulator's view pane, lazily loaded, sharing engine.device, fed every result. Checked on the real GPU in the harness Chrome.
- The harness Chrome was restarted (user OK) to recover WebGPU. Check scripts now close their tabs on failure.
- **All 4 mixed-pack combinations vs CE**: Be + 30% −0.13%, Be + 7.5% −0.12%, CFC + 60% −0.19%, Inconel + 7.5% −0.37% (runs/combo_check.json; on the validation page).
- **Deploy prep**: site worktree ~/Projects/site-blanket, branch `blanket` (local commits c702e07, 9a4a620; NOT pushed). public/blanket = blanket_web/dist (26 MB); functions/blanket/_middleware.js (newwater's Access check, fails closed); functions/blanket/api (KV store on BLANKET_KV). The page uses ./api/store when it answers, else localStorage.
  - Needs the user: add iph.so/blanket* to the Access app, bind BLANKET_KV.
  - The engine now accepts .gz served with or without Content-Encoding.
- **Phone layout**: one column (view, metrics, parameters, designs); validation header wraps; no horizontal scroll at 390 px.
- evaluate2D (blanket-thermal) is singular with a 0 cm layer ("No Be multiplier"). design.ts skips the 2-D solve below 1 mm and uses 1-D; sl8rv-41 is fixing it.
- Not done: tank recirculation (RANS) for tritium; the potential-flow model is the stated gap (133 vs FESTIM 243 mg).

### Blanket, 2026-10-31 night: deployed; QA sweep; parameter sweep, design links
- **Deployed** to iph.so/blanket/ behind Cloudflare Access (site `production` at 7056db5). blanket ended up as its own Access application, so the middleware now takes `BLANKET_ACCESS_AUD` (falls back to newwater's `ACCESS_AUD`). pages.dev serves nothing under /blanket.
- **QA fuzz** (`~/runs/blanket/fuzz.mjs`): every library design, every numeric input at min and max, every select option, every view. No NaN/undefined, no console errors, all settles < 0.8 s. Resolved 8.8 s; validation page and phone layout pass.
- **Bug: 3-D view said "Live MC map from a different design"** for any non-baseline design. The bare view kept its own design store at the ARC defaults; `setLive` now syncs it (StoneLab-blanket-app 683a992). Also only "3D" shows pressed in 3-D mode.
- **Parameter sweep (⇆ on each input)**: Fast tier at 9 points across the input's range plus the current value, common random numbers (seed 1), ~5 s for a full numeric sweep; wall material as a categorical sweep. Small multiples: TBR (±1σ bars, 1.1 target), inner-vessel 2-D peak (973 K guide), tank tritium, He limit; y-span floored at 5% of the value so Fast-tier noise isn't stretched. Hover is shared across charts; click applies. First-wall sweep reproduces the Fig. 30 shape (TBR peaks ~1.5 cm W) while VV temperature and He life rise monotonically. Tritium inventory carries ~±5 mg Fast-tier noise (no error bar on it).
- **Design links**: `#d=<id>&<param>=<value>`, validated on read; Copy link button. The Access login redirect drops the fragment for a not-yet-signed-in visitor.
- TF KPI offers one-click Resolved; build gzip deterministic (mtime=0).

### Blanket, 2026-11-01: tank recirculation

StoneLab worktree ~/Projects/StoneLab-blanket-tank, branch `blanket-tank` (from `blanket` 5cfd756): ee7e27a (flow core), 9f7b7cb (tritium on RANS), f665169 (engine wasm kernels), 9223779 (validation-collect OUT=). Not pushed.

**Flow model.** New generic core `packages/physics/src/flow/rans.ts`: steady incompressible axisymmetric RANS on the transport's masked (R, Z) grid.
- MAC velocities. Continuity holds exactly by construction: velocity = potential flow through the openings + the discrete curl of a corner stream function, with one free constant per hole (the VV), which sets the inboard/outboard split.
  - Pressure drops out, so each Picard step is one sparse solve (C^T A C) on the EHD GridSolver.
  - The coupled u-w-p saddle point failed: the frontal LU can't pivot a leaf box's pressure level, so it fell back to slow Gilbert-Peierls.
- Full stress divergence with the hoop term. Hybrid momentum convection.
- Standard k-epsilon with log-law wall functions, P_k ≤ 10 eps, upwind convection of k and eps.
- Justification for k-epsilon over mixing length: FESTIM's flow is k-omega SST (same two-equation, transported-turbulence class), and the recirculation zones get their turbulence by transport from the jet. A mixing length gives nu_t → 0 at eddy centres and needs a length cap (a knob).
- Fixes made on the way:
  - Solution under-relaxation instead of diagonal relaxation. Diagonal relaxation stalls smooth modes under a direct solve: laminar pipe 0.96/step → 0.2/step.
  - Exact LU for k/eps. A GMRES tolerance relative to the jet left the quiet cells' eps at noise level, sometimes negative, and that fed a period-2 cycle through the limiter.
  - Upwind k/eps. The hybrid switch made two-cycles in the jet; be_cm=0 never converged with it.
- Tests (test/flow, test/neutron/tritium.test.ts), all passing:
  - Hagen-Poiseuille profile 0.49% → 0.12% (second order); wall shear 1.0% → 0.25%.
  - Turbulent pipe, Re 1e5: f = 0.0170 vs Colebrook 0.0180 (−5%).
  - Obstacle box: per-cell divergence < 1e-12, flow on both sides.
  - 2x flow → 2x velocity (high-Re similarity).
  - Tritium balance 1e-13.
  - Well-mixed limit (Sc_t → 0): stay = (1 − permeated) V/Q to 2e-3.
  - Full physics suite 198/198; GPU neutron tests pass.

**Tank layout.** I first read FESTIM's Fig. 2b/4 off the PDF (refs/festim_arc_2608.05398.pdf). Their flow is in series: inlet → VV channel (12 m/s) → interconnect at the VV's lower inboard corner → jet (2 m/s) into the bulk → outlet at the top inboard. Sorbom 5.4.2 also has the channels "exhaust to the bulk blanket".
- Our old model was not this. It spread the inflow over the whole floor and counted the channel's tritium (29% of production) straight into the outlet. The old comment "exhausts near the tank outlet" misread the figure.
- New `layout: "series"` (default): Q = bulkFlow enters as a 4 cm downward slot jet on the VV underside at 235° (1.9 m/s at R ≈ 2.4 m), carrying the channel's tritium. It leaves through a 20 cm roof slot at the inboard wall. `"distributed"` is the old layout. `flowModel: "potential"` is the old path, bit for bit (132.9 mg on the same map).

**ARC baseline, inventory in the salt (FESTIM 243 mg; outlet 0.979 mg/m³ in every case).**
- The outlet concentration is production/Q at steady state, so matching it validates nothing about the transport.
- 8M-history map; scratchpad validation_browser.json.

| model, 4 cm grid (page) / 2 cm | inventory, mg | mean stay, s (V/Q = 274) |
|---|---|---|
| potential, distributed, channel T → outlet (the original) | 133 / 136 | 125 |
| potential, distributed, channel T into the tank | 216 / 214 | 203 |
| RANS, distributed, channel T → outlet | 187 / 196 | 176 |
| RANS, distributed, channel T into the tank | 270 / 274 | 254 |
| RANS, series, channel T → outlet | 180 / 137 | 170 |
| **RANS, series (new default)** | **263 / 216** | 248 / 203 |

- **Recirculation alone does not close the gap.** Same layout: 133 → 187 mg (+40%, 4 cm), 136 → 196 (2 cm).
- **The bigger missing piece was where the channel's tritium goes:** +80 mg on either flow. Both FESTIM and Sorbom send it through the tank. The two together give 263 (4 cm) and 216 (2 cm) in the FESTIM-like layout, i.e. +8% and −11% of 243.
- RANS fields resemble FESTIM's: D_eff 1e-3 to 1e-2 m²/s (their nu_t ~1e-3, 5e-3 in the jet zone). Peak c ~2.5 mg/m³ (theirs ~2.5) at the VV's upper inboard shoulder and in the slow inboard gap; the jet is low-concentration.

**Convergence and sensitivity (series, 4 cm unless noted):**
- **Grid:**
  - upwind k-eps: 230 / 263 / 216 mg (8 / 4 / 2 cm)
  - hybrid k-eps: 264 / 221 / 227
  - Not monotone. At 2 cm the two schemes agree to 5%, at 4 cm they differ by 16%. **The page's 4 cm number carries ~±20% numerical uncertainty, reading +22% vs 2 cm.**
  - At 8 cm the 2.5-cell inboard gap stagnates (hotspot 8 mg/m³): 8 cm is too coarse.
  - An early version issued the jet normal to the staircase face. On the 4 cm grid that face points into the inboard wall, which short-circuits the flow up the inboard gap (489 mg). Hence the fixed downward jet.
- **Closure:**
  - Sc_t 0.3 / 0.5 / 1.3: 251 / 263 / 294 at 4 cm, 209 / 216 / 230 at 2 cm. FESTIM's Fig. 9 had −1.2% / +3%.
  - C_mu 0.075 / 0.11: 270 / 253.
  - Inlet intensity 0.05–0.2, inlet length ×0.5–2, P_k limiter off: < 0.5%.
  - Tritium upwind vs hybrid: −1%.
- **Layout (geometry we don't share with FESTIM: no divertor legs, box tank):**
  - jet at 220 / 235 / 250 / 270°: 258 / 263 / 414 / 357 (2 cm: 231 / 216 / 335)
  - outlet inboard / mid-roof / outboard: 263 / 272 / 313 (2 cm outboard 288)
  - jet 8 cm wide: 262; outlet 40 cm: 263
  - **Placement moves the inventory more than anything in the closure.** Every case keeps the same order of magnitude as FESTIM.
- **Mass balance:**
  - |div u| per cell ≤ 3e-12 of the inflow.
  - Tritium balance ≤ 1e-12. At low flow it was 1e-6 until the Sieverts relinearisation was run to convergence.
- **Similarity:** inventory × Q is constant to 0.1% from 0.5 to 3 m³/s.

**Speed** (Node + Dawn, wasm-compute-kit kernels as the engine now installs them; the box was loaded with other jobs, load ~12):
- First evaluation (cold RANS, 60 Picard steps): 3.6–7.7 s.
- Same tank again (cache): tritium tier 0.06–0.08 s.
- Power / temperature / enrichment change (warm start on the same tank): 0.5–0.9 s.
- Tank-flow change: 0.7–1.0 s.
- Tank geometry change (warm start resampled from the last tank): 1.3–6 s, ~2–2.5 s typical; it scales with tank size (outboard 250 cm, top 200 cm: ~6 s).
- Potential path: 0.15 s.
- The TS kernels (no wasm) are ~2x slower per step.

**Edge cases** (fuzz over every page range, all converged):
- blanket_in_cm 0–5 makes dead-end slots where k collapses; the inventory would sit on molecular diffusion (36 g at 5 cm).
  - Gaps ≤ 2 cells are now peeled (their tritium goes to the nearest resolved salt).
  - `stagnantFraction` and `warnings` flag what remains: 50–88% of 447 mg / 2.4 g at 0 / 5 cm. Buoyancy, not modelled here or by FESTIM, would stir a heated gap.
- kappa = 1 and blanket_vert = 10 hold more than the "well-mixed" P·V/Q (303 vs 215, 209 vs 191). That bound is not an upper limit for a recirculating tank.

**Open / for the page (Vega, not done):**
- app.js text (l.294) and validation.js (l.252) still say potential flow / mixing length.
- The KPI "limits plug–mixed" is no longer a bracket.
- New result fields to show: warnings, flowModel/layout, meanStayS, ur/uz for streamlines.
- Rebuild the engine bundle. It now imports wasm-compute-kit, +30 kB.
- A geometry parameter sweep costs ~2 s per point.
- validation_browser.json: run `validation-collect.ts` (no OUT) to refresh. Section 6 now has `grid`, `gridHybridKe`, `turbulence`, `layoutSensitivity`, `decomposition`, `potentialGrid`.
- **Flow-rate inconsistency.** Series means the channel flow IS the tank flow (FESTIM: 1.1 m³/s through both). Our thermal tier runs the channel at 2·v·2πR0·gap = 1.67 m³/s beside a separate 1.08 m³/s bulk, and Sorbom's channels exhaust into the tank on top of the bulk inlets. By similarity, 2.75 m³/s through the tank would give ~100 mg. Which total flow the tank sees is a design question to settle on the page.
- Mishap: two validation-collect runs overwrote Vega/blanket/runs/validation_browser.json (gitignored) before OUT= existed. I restored it from blanket_web/dist/validation.json's `browser` block. That is the content of the last page build, re-serialised by Python.
- **Tank RANS integrated (StoneLab blanket 2a23437, merge of blanket-tank)**: Fast tier = potential flow with the channel's tritium into the tank (216 mg, page stays ~0.8 s); Resolved = k-epsilon RANS, series layout (263 mg at 4 cm; 216 at 2 cm; FESTIM 243), Resolved now 12.5 s (was 8.8). `design.tankChannelTritium` default "inflow". validation-collect rerun: neutronics/LIBRA/TF/damage bit-identical to the previous run; validation page shows the one-change-at-a-time decomposition. Wall-loss band now 0.19-8% (Fast) / 0.25-11% (Resolved). Open: which flow the tank sees (channel 1.67 + bulk 1.08 m3/s in the thermal tier vs FESTIM's 1.1 through both in series).

### Blanket, 2026-11-01: demo reel
- `blanket_web/reel.html` + `cinema/blanket_reel.js`: an 82 s film on newwater's cinema engine (three.js, vendored). Chapters: the blanket, neutrons, heat, breeding, vessel heat (close-up of the layer stack), tritium in the salt (k-epsilon flow tracers), design sweeps, end card. Save video in the player renders a 1080p WebM.
- Data: `StoneLab-blanket packages/physics/scripts/reel-bake.ts` -> `cinema/blanket_reel.json` (3.4 MB): the Resolved ARC baseline (8M histories, RANS tank; TBR 1.1343, 263 mg, inner vessel 1240 K), a 10-point Fast first-wall sweep (seed 1; TBR 1.053 at 0 cm -> 1.166 at 2.5 cm -> 1.089 at 5 cm), 600 analog neutron paths sampled from the same pack and geometry (multiplying reactions continue as one neutron; illustration, not a tally).
- Rendering notes: cut faces are canvas textures of the (R, Z) section at 5 mm; the vessel close-up uses a 1 mm patch whose edges are anti-aliased from the first-wall distance and whose temperature is averaged along the wall tangent (the 2-D field's 5 mm grid otherwise shows a saw-tooth across the 1-2 cm layers). The camera spline overshoots between wide and close shots: close-ups use cut: true.

## Exhaust: kickoff, the ARC exhaust basis, and the equilibrium core (2026-11-10)

**Why.** ARC's lead engineer told the user that "basically nothing works" for exhaust simulation and that there's plenty of good experimental data out there. The reference he pointed to is Eich & Body et al., "Power and particle exhaust for the ARC fusion power plant", JPP 92 E66 (2026), open access, part of the ARC Physics Basis (June 4, 2026).

**What CFS's case rests on.** Everything is 0-D:
- Eich 2013 lambda_q.
- The two-point model.
- The extended Lengyel model (Body, Kallenbach & Eich, NF 2025; github cfs-energy/extended-lengyel, about 100 ms per evaluation).
- Kallenbach 2024 enrichment.
- The free-streaming ELM model.

SOLPS-ITER and SOLEDGE3X are "later publications".

ARC V3A numbers:

| Quantity | Value |
|---|---|
| Psep | 120 MW |
| q_par,u | 8.5 GW/m2 |
| lambda_q | 0.56 mm (Eich #9), 0.72 mm (Eich 2020 alpha_t) |
| Dissipation needed | about 97% (f_rad 93%) |
| c_Ar,div | 0.9% |
| p_div | 20 Pa |
| alpha_t | 0.21 |
| Pfus at 12 MA | 890 MW (POPCON 1133) |

Open problems they name:
1. b_div: no multi-machine scaling. They assume 4; the cited scalings give 1.8 to 5.4.
2. Enrichment: they need 6. The AUG regression gives about 1, and SOLPS can't match impurity transport.
3. Leg-stable detachment front at high power on a metal wall: only seen on MAST-U and TCV, and "if SPARC finds it isn't possible we will need to change our power exhaust solution".
4. ELMs are not buffered. QCE filaments might be (not yet observed). QCE access needs alpha_t of 0.43 to 0.55; ARC has 0.21.
5. Helium pumping.

**Inputs.** Fetched by exhaust/fetch_refs.sh (gitignored):
- Zenodo 18869845: CFS analysis code. The LICENSE file says MIT; the record says CC-BY-NC-ND. Pinned cfspopcon and extended_lengyel, with radas Ar/Ne/D/H data.
- Zenodo 19498373: ARC V3A assets, CC-BY.
  - The FreeGS gEQDSK is byte-identical to the analysis' start-flattop file.
  - A TokaMaker 800x800 kinetic eqdsk.
  - device_V3A.json (PF coils and the same 33-point wall).
  - input.gacode.

Docker service `exhaust` (Dockerfile.exhaust) installs CFS's pinned requirements. The build is blocked by the auto-mode classifier, so it is waiting for the user to run `docker compose build exhaust`. The CFS reproduction has NOT been run yet.

**StoneLab core.** Branch `exhaust`, worktree ~/Projects/StoneLab-exhaust, commit 53e3dd0. Generic modules, not exhaust one-offs:
- `numeric/`: not-a-knot cubic and bicubic splines (C2, analytic second derivatives; exact on cubics and bicubics), Dormand-Prince RK45 with a segment stop callback, polygon containment and crossings.
- `magnetics/`: gEQDSK reader; Equilibrium (psi spline, B, Newton critical points, X-point search, midplane separatrix, field-line tracing to the wall in parallel length); fluxTube (B, total and poloidal flux expansion, X-point passes).
- Tests:
  - An analytic circular field (exact parallel length per turn, 1e-6).
  - The ARC fixture.
- Speed: about 10 ms per field line in node.

**ARC V3A geometry findings** (scripts/exhaust/arc-trace.ts, arc-sweep.ts):
- Primary X-points at (3.901, +/-2.236), which matches the paper's R_xpt = 3.9.
- Secondary X-points at (4.926, +/-3.639).
- Bp at the OMP separatrix is 1.84 T (the paper uses 2).
- The **secondary X-point sits at psiN = 0.99936**, on the private-flux side of the primary separatrix (about 0.5 mm inside when mapped to the OMP). It is NOT 0.5 to 1 lambda_q into the SOL as an ideal X-point target wants. This matches the paper's caveat ("possible challenges in achieving an ideal XPT") and its conservative choice of 120 m.
- The 1 mm line passes the secondary X-point at L = 170.0 m (the paper's 170 m) and then strikes the outer baffle roof at (4.99, -3.50), total 182.6 m.
- Grazing incidence is 0.1 to 0.5 deg against the coarse wall; the paper assumes 2.5 deg for tolerances.
- L versus distance into the SOL: 248 m at 0.1 mm, 183 m at 1 mm, 153 m at 2 mm, 122 m at 5 mm. This steep sensitivity near the secondary separatrix is exactly what a 0-D model with a single L_par can't represent.
- Distance from the primary X-point to the target: 108 to 118 m (the paper says 123 m; its index definition differs: it starts at max Bpol and uses the min-R point).
- The TokaMaker kinetic eqdsk has no secondary X-point inside the wall; its lines strike the inner pocket at R of about 4.3 for under 2 mm. It is not the divertor-design equilibrium.

**Next.**
1. Run CFS's analysis in Docker and reconcile.
2. Port the two-point model and extended Lengyel model into StoneLab as a reference.
3. Build a 1-D time-dependent leg model (SD1D/DIV1D class) on the field-line geometry, using the existing sparse/implicit machinery (ehd/sparse, wasm-compute-kit). Validate it on published TCV / MAST-U front-position data and the AUG detachment-onset scaling.

### Exhaust: CFS analysis reproduced exactly (2026-11-10)

Ran with `exhaust/cfs_run_all.sh`: `docker run --network none` on image vega-exhaust-exhaust. Compose can't create networks on this host ("all predefined address pools have been fully subnetted").
- Run it as root and chown the outputs, or rebuild. Dockerfile.exhaust now pre-creates extended_lengyel's site-packages/output, which it writes on import.

**Result:** all five .tex outputs are **byte-identical** to the shipped output/ (kept as output_shipped/): results, detachment_onset, machine_table, nomenclature, custom_commands. Table 2 reproduces:

| Ip (MA) | c_Ar (%) | f_rad (%) | lambda_q (mm) | p_div (Pa) | alpha_t |
|---|---|---|---|---|---|
| 12 | 0.9 | 93 | 0.72 | 21 | 0.21 |
| 11 | 0.65 | 92 | 0.81 | 23 | 0.25 |
| 10 | 0.32 | 89 | 0.97 | 28 | 0.32 |

**Field-line reconciliation** with the StoneLab tracer from CFS's own start point. CFS's script starts at the max-Bpol point (5.443, -0.919), not the outboard midplane.

| Quantity | StoneLab | CFS |
|---|---|---|
| L total | 177.97 m | 177.91 m |
| L at the lowest point | 163.89 m | 163.90 m |
| L at the min-R point | 56.39 m | 57.76 m |
| Strike point | (4.9928, -3.4958) | (4.9912, -3.4970) |

- The min-R point is a flat extremum on their 1000x1001 contour, so it's the noisiest of these landmarks.
- psiN at OMP+1 mm: 1.0012099 vs 1.0012052.
- The script gives L_div = 120 m and L = 178 m; the paper's prose says 123 m and 170 m (probably an earlier trace).
- The paper's analysis uses 120 m total / 73 m leg / 47 m main-chamber in arc_parameters.yml, not the trace.

Regression test: StoneLab 38f3df1.

### Exhaust: extended Lengyel in StoneLab, on CPU (float64) and WebGPU (2026-11-10)

Fixtures come from CFS's own pipeline: exhaust/ref/export_xlengyel.py, run with `docker run --network none`; outputs go to exhaust/out/.
- Contents:
  - radas tables for Ar, Ne, H and D.
  - Every dataset variable for 253 points: nominal; I_p 11 and 10 MA; n_sep scan (50 points); P_sep scan (50 points); b_div scan for each of 3 I_p (150 points).
- Nominal result: c_Ar 0.904562%, f_rad 92.853%, lambda_q 0.71837 mm, p_div 20.558 Pa, T_sep 275.02 eV, alpha_t 0.21134.

**StoneLab (branch exhaust):** new core modules, not one-offs.
- `atomic/`: radas L_z and <Z> at a reference n_e (linear in n_e, like xarray .interp). L_INT is computed as the exact integral of the not-a-knot spline of L_z sqrt(T). Zero outside the table, matching FITPACK splint.
- `plasma/`:
  - Formulary (CODATA 2018).
  - 0-D shaping (q*, q_cyl, average B_p).
  - extendedLengyel: a line-for-line port of run_extended_lengyel_model_with_S_Zeff_and_alphat_correction plus its pre and post steps.
  - arcV3A preset, with CFS's 12 MA / I_p connection-length scaling.

**float64 port (5aacb8a):**
- Every pipeline variable matches on all 253 points to < 2e-9 relative.
- The residual is consistent with mu_0: pint uses 4 pi e-7, scipy uses CODATA.
- 0.39 ms per point in node, vs about 100 ms per point for CFS's Python.

**WebGPU port (LengyelBatch, WGSL f32):**
- One operating point per invocation.
- Per-point inputs: P_sep, n_sep, I_p, b, L, L_xpt, f_mom, B0.
- Fixed per batch: shape and the impurity mix (up to 4 seed and 4 fixed species, weighted).
- f32 range handling:
  - Constants with e^4/eps0^2, m_i/e and the D2 flux-to-pressure factor are folded on the CPU in f64.
  - The Lengyel balance runs in n20, GW/m2 and L_INT*1e22 units. In SI, k*L_INT is about 1e48 * 1e-28, which f32 can't hold.
- WGSL rejects NaN literals, so the host masks c_z <= 0 to NaN.

**GPU vs float64:**
- About 1e-6 relative on the three ARC table-2 points.
- Over 4096 random points (I_p 9-13 MA, P_sep 60-200 MW, n_sep 0.6-1.6e20, b 1.5-7.5, f_mom 0.3-0.7, B 10-12 T, Ar seed + 0.2% Ne fixed): worst c_z 4.6e-4, p_div 6.7e-6, alpha_t 3.4e-6, T_sep 8.9e-7.
- 210 of those points are unreachable (c_z <= 0) on both CPU and GPU.

**Throughput (RTX, node Dawn):**
- 1,048,576 points in 84 ms including upload and readback: 12.5 M points/s.
- 65k points in 6 ms.
- Tests: test/plasma (CPU, 253 points) and test/plasma/gpu.
- StoneLab commit: see the git log after 5aacb8a.

**What this enables:** full operating-space maps (P_sep x n_sep x I_p x b_div x f_mom) and uncertainty propagation in the browser. In particular, b_div (assumed 4; the cited scalings give 1.8 to 5.4) and the Kallenbach fits can be sampled, instead of the paper's 1-D scans.

### Exhaust: Leg1D, first detachment scans, and a resolution problem (2026-11-10)

**Leg1D (StoneLab edge/, 4748234).** An SD1D-class model with a Bohm ghost cell. Without the ghost cell, the cell-centred velocity reversed near the target and charge-exchange friction pushed the plasma the wrong way. Checks:
- Conservation to 1e-17 for particles and 4e-11 for energy (the v dp/ds flow work is reported separately).
- Upstream T within 0.8% of the two-point model.
- Rates from radas (OpenADAS): SCD, ACD, CCD, PLT and PRB for D, plus argon L_z(T, n_e).
- The allocation-free bicubic gave a 10x speedup (66 s to 6 s per ARC-like solve).

**Argon scan, 120 m uniform tube** (q_u = 6.6 GW/m2, n_u = 1e20, ion mass 2.5): attached down to T_t of about 23 eV at 2.48%, with an abrupt detachment between 2.48% and 2.85%. Extended Lengyel with b = 1, power entering at the OMP and its own q (5.6 GW/m2) gives onset at 2.14%. The two models are consistent.

**Front continuation** (scripts/exhaust/leg-front.ts; L = 182.6 m; argon ramp with adaptive steps):

| Run | Last attached | First detached state | End of scan |
|---|---|---|---|
| Uniform tube, 200 cells | 8.1 eV at 1.755% | front at 48 m at 1.757% | front about 96 m at 2.95% |
| Uniform tube, 400 cells | 1.849% (front 0.13 m) | front at 47 m at 1.861% | 81 m at 2.56% |
| ARC traced tube, 400 cells | about 2.1% | front at 34 m at 2.13% | 63 m at 3.08% |

- ARC tube: A ~ 1/B with B_x/B_t = 1.25, so the DLS window is about 1.57x in c_z. The ARC leg delays onset by about 14% in c_z and keeps the front lower.
- Both geometries show a cliff, with no states between a front at about 0.1 m and about 30 m.
- After the cliff, the front advances as a STAIRCASE: about 0.01 m per step, then jumps of about 7 m at 400 cells and about 9 m at 200 cells.
- The 200-cell ARC run was killed by its timeout; its output was lost because it was piped through tail.

**Diagnosis: the radiation front is under-resolved.** Detached profile at 2.2%, uniform tube, 200 cells:
- T goes 2.6, 7.0, 65 eV over about 3 m.
- The argon radiation peak (2.65e9 W/m3) sits in ONE 1.1 m cell.
- Behind the front is a 75 m stagnant cold region (2.14 eV, n up to 4.8e21, v/c_s about 0.001).
- The grid packing puts resolution at the target, while the front sits 75 m upstream.
- From that state: 2.2% to 2.3% moves the front by 0.08 m; 2.4% jumps it 8 m.

The staircase is grid pinning. The size of the cliff is also not trustworthy until the front is resolved. Test running: interpolate onto a uniform 1600-cell grid (0.11 m) and step c_z in small increments.

Needed regardless: adaptive resolution that follows the front (moving mesh or equidistribution), as a generic numeric/ capability. Also known model limits:
- Cold diffusive neutrals overstate CX losses.
- First-order convection.
- The cold region has no cross-field loss, so it fills to n of about 5e21.

### Exhaust: adaptive grid. The cliff and staircase were a resolution artifact (2026-11-10)

**Built** in StoneLab numeric/adapt1d.ts:
- `equidistribute`: monitor equidistribution with smoothing and a soft neighbour-ratio target.
- `remapConservative`: minmod piecewise-linear, volume (A) weighted; exact integrals, positivity kept.

**Leg1D:**
- `monitor()`: gradients of ln T, ln n and ln n0, plus radiation.
- `regrid()`.
- `solveAdaptive()`: regrids DURING the pseudo-time march, every 25 steps, if the ideal grid has drifted by more than 1.5 cells. Converged when T_t is within 1% and the front within max(5 cm, 2%) between cycles.

**Failure modes found on the way:**
1. Smoothing the monitor until a hard ratio of 1.25 holds flattens it back to uniform. The ratio is now soft (30 extra passes).
2. Runaway refinement into the first-order sheath layer: each regrid halved the last cell (9 mm, then 1 mm, then 0.2 mm), and then Newton failed. Fixed by flooring the gradient length at 2 cm.
3. Regridding only at steady state chases a front that moves when it is resolved. The fix is to regrid during the march.

**Result, uniform tube** (L = 182.6 m, q_u = 6.6 GW/m2, n_u = 1e20; scripts/exhaust/leg-adapt-check.ts):

| c_Ar | front, 160 cells | front, 320 cells |
|---|---|---|
| 2.20% | 10.0 m | 11.8 m |
| 2.22% | 11.6 m | 14.8 m |
| 2.25% | 14.1 m | 16.8 m |
| 2.30% | 18.5 m | — |
| 2.40% | 26.6 m | — |

- The 5 to 50 eV front width is 0.31 to 0.34 m at both resolutions, over 22 to 71 cells.
- Converged points close energy to 1e-9 and particles to 1e-16. Some first attempts did not converge (energy residual 1e-2 / 5e-4); they are flagged.
- The front now moves CONTINUOUSLY and monotonically with c_Ar.
- The front is steep in c_Ar (about 100 m per 1% absolute), so a 3 m gap between resolutions is about 0.03% absolute (1.5% relative) in the c_Ar needed for a given front height.
- For comparison, a fixed grid at the same point put the front at 75 m (target-packed, 200 cells) and the static adaptive grid at 56 m.

**Conclusion:** EVERY earlier front result (the "cliff", the 7-9 m staircase, the large hysteresis, the ARC vs uniform onset shift) came from a radiation front about 0.3 m wide sitting in one cell. Those numbers are retracted. The ARC vs uniform comparison is being redone in the explorer bake.

**Explorer bake started** (StoneLab apps/exhaust/public/data/bake; scripts/exhaust/bake-explorer.ts, 26 workers):
- 8 tubes (0.3 to 5.5 mm), ARC and uniform, P_sep in {80, 120, 160} MW, n_sep in {0.7, 1.0, 1.3}e20.
- 16-point c_Ar ladder from 0 to 6%; ramp-up continuation, 160 adaptive cells.

### Exhaust: explorer bake budget and cross-field coupling, first pass (2026-11-10, evening)

**The bake's failed points were a step budget, not missing solutions.** The first full bake used 3000 steps per point and 6 halving attempts. About 21% of points failed, all in the detachment transition: 80 of 386 after 1 h on 26 workers, each failure burning 10–15 min. Diagnosis (`scripts/exhaust/leg-fail-diag.ts`): tube 0.3 mm, ARC geometry, 160 MW, n_sep 1.0, c_Ar stepping 2.5 → 3.0%. The front moves physically for about 0.3 s of pseudo-time and settles at about 9.5 m. That takes 8592 steps when regridding every 25 steps, and 3820 when regridding every 100. A graded dt controller made no difference, so it was reverted.

Without in-march regridding, the front runs to 63 m on the attached-state grid. That is the retracted fixed-grid artifact again, so in-march regridding stays. Changes:
- Leg1D's `solveAdaptive` now regrids every 100 steps (was 25).
- The bake uses 15k steps and 3 attempts, saves after every chain, and can resume.
- Fixed a merge/resume bug: small `readFileSync` Buffers share Node's pool, so `.buffer.slice(0)` read pool garbage. Now slices by `byteOffset`.

Rebake (28 workers): 615 points, 11 failures after about 45 min. The remaining failures are fronts reaching about 140 m: the upstream end (uniform tubes) or past the X-point at 5–6% Ar. There the model, with pinned upstream n and fixed q∥, has no steady state. The explorer labels these "no steady state", never as solutions.

**Coupling, first implementation (Jacobi on steady solves): wrong geometry, unstable.** Result at χ⊥ = 1, D⊥ = 0.3, 120 MW, 0.6% Ar: T_t up to 1e5 eV, balance residuals up to 1e8, q⊥ up to 6e7 MW/m². It was reported as "converged" because the change metric was normalised by the exploding totals.

Root causes:
1. Segment volumes and neighbour distances were measured between points at equal poloidal-arc fraction, which is not perpendicular to the flux surfaces. V/∫A ds spread by 35–73% per tube.
2. Failed Leg1D solves were left in place.
3. Jacobi on steady solves cannot converge when exchange rates (about 1e4–2e5 /s for χ⊥ = 1 at mm tube spacing) dwarf parallel loss rates (about 1e3 /s): ρ ≈ 0.99 per hour-long iteration.

**Coupling, second implementation:**
- Flux-consistent geometry: V = 2π Δψ ∫ds/B, dr = Δψ_c/(R B_p), interface 2πR dl_pol on the shared edge. V/∫A ds is constant to 2e-7, and Σ upstream area matches the midplane band to 0.02%. Tests are in `test/edge/coupled.test.ts`.
- Lockstep pseudo-transient march: every tube takes one backward-Euler step with its neighbours lagged by one step. For linear exchange this is unconditionally stable, at about 0.4 s per sweep for 8 tubes.
- First march (dt cap 1e3), χ⊥ = 1: by sweep 1000 every tube had detached (fronts 64–99 m, q⊥ 2.5–4.4 MW/m² across the band, against a 254 MW/m² peak uncoupled). Then tube 0 could not step even at dt = 4e-12. That points to a bad state from a huge pseudo-time step.
- Rerun with a dt cap of 1e-2 and rollback to the previous sweep: results below when done.

Note for the reading: detached T_t floors at 2.1–2.3 eV in every case. The model lacks molecular processes and has simple neutrals, so detached states are qualitative.

**Coupling, continued (same evening):**
- **The particle sink carried no momentum.** An external particle sink removed particles but kept their momentum. Fixed: particles crossing between tubes now carry their parallel momentum (upwinded).
- **That was not the χ⊥ = 1 failure.** The failure was the setup. With D⊥ > 0, a tube that gains particles in the leg can only lose them through its pinned upstream density, because R = 0.99 makes the target almost no net sink. The result is a 200 m backflow that empties the upstream cells (n 1e15, T 3 keV, v −3e8 m/s at s ≈ 0). D⊥ is therefore OFF and documented as ill-posed until there is a shared upstream particle reservoir.
- **Heat-only coupling did not settle either.** χ⊥ = 0.1: tube 3 ran away to 15–18 keV after about 3800 sweeps, so the lagged exchange can pump energy at large pseudo-time steps. χ⊥ = 1: steadiness oscillated between 4e2 and 2e4 through 10k sweeps.
- **Conclusion:** the per-step lagged Jacobi coupling is not robust. Next is a fully implicit coupled Newton across tubes (a block system over tubes × cells), or explicit conservative face fluxes at small dt. No coupled result is shown in the explorer.
- **Indicative only:** the χ⊥ = 0.1 run with D⊥ = 0.03, before the momentum fix, flattened target q⊥ from a 254 MW/m² peak to about 8 MW/m² at 0.6% Ar. Unconverged, not a result.

### Exhaust: open-data validation, first pass (2026-11-10, night)

The user approved running external code ("go for it").

**gEQDSK convention bug found on TCV.** LIUQE writes ψ in Wb (COCOS 11+); EFIT and ARC write Wb/rad. Our B_p came out 2π too high on TCV, so L∥ was 6× too short (2.75 m vs 16 m). `Equilibrium.fromGeqdsk` now checks Ampère's law (∮B_p dl on the closed ψN = 0.95 surface vs μ0 I_p from the header) and rescales. After loading, the ratio is 0.995 for TCV and 0.9996 for ARC. A test scales ARC's ψ by 2π and checks it is recovered.

We don't use the file's own boundary because ARC's includes the divertor legs.

**TCV-X21** (Zenodo 5776286, CC-BY-4.0; GitHub SPCData/TCV-X21; shot 65402, t = 1 s, LSN Ohmic L-mode, both field directions).
- Clone at ~/Projects/ext/TCV-X21. The extracted profiles JSON, eqdsk and wall polygon are in ~/Projects/ext/tcvx21_work.
- Script: StoneLab `scripts/exhaust/tcv-x21.ts <forward|reversed> out.json` (env UPS = fit|raw, MODE = temp|power).
- Setup: 10 tubes at 0.2–3 cm from the separatrix at the outboard midplane, traced on the reference eqdsk with the TCV-X21 baffle-free wall. L∥ runs from 16 m to 9.9 m.
- Leg1D settings: D, R = 0.99, γ = 7, T_i = T_e, κ corrected for Z_eff = 1.5 (Goldston), no carbon radiation.
- The target data are the outer-target Langmuir probes (T_e, n_e, j_sat) and the IR camera (q∥).

Results, as geometric-mean model/measured across 10 tubes (forward / reversed field):

| upstream closure | T_t | n_t | j_sat | q∥,t | other |
|---|---|---|---|---|---|
| T_u matched to probe, exponential fit | 0.69 / 0.82 | 1.80 / 1.42 | 1.04 / 0.86 | 0.49 / 0.45 | |
| T_u matched to probe, raw interpolation | 0.58 / 0.81 | 1.66 / 1.43 | 0.88 / 0.86 | 0.35 / 0.44 | |
| q∥ matched to IR (power) | 1.31 / 1.57 | 1.40 / 1.19 | 1.12 / 1.00 | 1 (input) | T_u 1.35 / 1.31; target nT 0.61 |

Reading:
- The ion flux to the target is reproduced to 0–15% in every closure.
- Matching upstream T_e leaves about 2× too little target heat flux. Near the separatrix, the measured target q∥ (2.5–5 MW/m²) exceeds the q_u that reproduces T_e,u (about 2 MW/m²). This points to a missing energy channel; ion heat with T_i > T_e is the prime suspect.
- Matching the IR power gives T_u within 5–25% for r ≤ 1 cm and 1.6–1.8× too high in the far SOL, where cross-field transport (absent here) dominates.
- The target T/n split is off by about 1.3–1.6× in opposite directions, which is consistent with a pressure loss or T_i ≠ T_e. Probe T_e is also known to read high at low T.
- Drifts (forward vs reversed) change the data. The 1-D model sees only the different upstream profiles.

**Hermes-3 benchmark** (github bendudson/hermes-3 @ 8def7f9, GPL-3; prebuilt image ghcr.io/boutproject/hermes-3).
- Matched case: uniform 30 m tube, q∥ = 50 MW/m² deposited over the first 10 m, n_up via feedback, R = 0.99, T_i = T_e (equilibriate transform), fixed-fraction argon (radas fit).
- Our argon L_z (radas, our n_e τ) and Hermes-3's fit agree to within ±13% from 2 to 200 eV. The impurity physics matches, so differences will come from AMJUEL vs ADAS hydrogen rates, the neutral model and sheath details.
- Leg1D side (StoneLab `scripts/exhaust/leg-hermes-bench.ts`, all converged, residuals ≤ 1e-5):
  - n_up = 1.5e19, argon 0–6%: T_t 33.4 → 29.9 → 24.7 → 10.3 → 3.8 → 2.2 eV; f_mom ≥ 0.6 from 1.5%; front 4.4 / 12.0 / 16.1 / 20.0 m at 2 / 3 / 4 / 6%.
  - No argon, n_up 1 / 2 / 3 / 5e19: T_t 64.5 / 13.3 / 5.9 / 3.5 eV.
- Hermes-3 side: 13 cases in ~/Projects/ext/h3work/bench. They are slow under bake load, about 4–5 min per output step at first.

### Exhaust — 2026-11-11 morning: overnight results + neutral-heating bug

- **Bake finished** (28 workers, ~3.7 h): 2304 points, 2115 converged, 189 not. All 189 are deep detachment (T_t 2.1–2.35 eV, front median 143 m, mostly the 1.5–3 mm tubes at high c_Ar). The original merge crashed (old code without the record guard); re-merged OK.
- **BUG found in Leg1D energy accounting (invalidates the detached half of the bake):** the explorer showed "radiated 221%". The balance closes (residual ~0), but in detachment `otherSources` jumps from −2% to **+190% of q_in** (tube 0.6 mm, 120 MW, 1e20, c_Ar 1.5%). The cause is neutrals held at a fixed T_n (3 eV, no neutral energy equation): where T_e < T_n, CX (−1.5(T_e−T_n)R_cx) and ionisation (+1.5 T_n S_iz) heat the plasma from an unlimited reservoir. The flat **T_t ≈ 2.2 eV plateau across all detached bake points was this bath**, not physics. In 75% of converged points radiation exceeded q_in.
  - Fix (uncommitted, leg1d.ts `sources`): T_n,eff = min(T_n, T_e), so neutrals only cool. After the fix, the same case at 1.31% is unchanged (T_t 6.9 eV), but at 1.5% it now collapses (T_t 0.21 eV, radiation 97%, other ≈ 0, not converged within 15k steps). Argon Lz is negligible below 1 eV (2e-37), so the collapse is hydrogenic/recombination + solver; still open.
  - Consequence: every attached point stands; every detached point (and the "front position vs c_Ar" curves) must be re-baked after the cold-end physics is fixed. Not yet re-baked.
- **Hermes-3 benchmark round 1 was mis-specified (my error):** I used `equilibriate` (T_i := T_e) on the 1D-hydrogen-equalT example. Ions then have no energy equation, so the ion sheath and convective losses never leave the budget. Hermes' Γ_t·T_t·γ came to ≈52 MW/m² against 50 in. Results (cz 0/0.25/0.5%): Hermes T_u 79 vs 63, T_t 18.7 vs 33.4, n_t 6.1 vs 1.8e19, flux 2.3 vs 1.0e24. **Discarded.** The stiff argon cases ran at ~3 outputs/h (29 h projected).
  - Round 2 (`~/Projects/ext/h3work/bench2`, make_cases.py): from the two-temperature `1D-hydrogen` example (d+ evolves pressure, 2.5e7 W/m² each to e and d+ = 5e7 total, Braginskii heat exchange, neutral pressure evolved). Same 13 cases, all launched in parallel 2026-11-11 08:15. Comparison script: scratchpad hcmp.py (switch B to bench2; report T_e and T_i).
- Coupled χ⊥=1 heat-only march: never converged (tube balance residuals 3–23%, external up to 92% of input). Stays hidden.

### Exhaust — 2026-11-11: guards + fixes for the obvious breakages (StoneLab a6c6505)

User: "when you make an obvious and diagnosable mistake - you want to catch it before doing 1000 runs, and you want to automatically fix it."

| breakage | cheap guard now in place | fix |
|---|---|---|
| fixed-T_n neutral heat bath (up to +190% q_in) | unit test: exchange terms never deposit > 1.5 T per ionisation, at any T. Fails on the old code. | T_n,eff = min(T_n, T) |
| radiated > input went unnoticed for 2304 points | `balanceProblems(d)` (radiation > input, net-heating exchange, open residual). The bake marks such points failed, and a **preflight chain** must pass before workers spawn. | — |
| Hermes `equilibriate` (no ion energy eq) | hcmp.py closure lower bound (sheath γ_e 4.5 + γ_i 2.5, 13.6 eV per recycled ionisation, plus ∫P_Ar) must be ≤ 1.05 input. Flags round 1 (1.06). | two-T bench2 |
| Hermes aborts ("Too many SNES failures") with **exit code 0** | hcmp.py treats "Aborting" in BOUT.log.0 as not-a-result | restart_aborted.sh (restart append, max_snes_failures=200) |
| bench continuation kept a failed state, poisoning later points | — | restore last good state + halve step (bake already did) |
| dt frozen when Newton takes 5 iterations | — | ×1.25 growth at 5–7 Newton iterations |
| bake merge crashed on a partial record | (fixed earlier) | merge guard |

**Benchmark after the fix (uniform 30 m, 50 MW/m², n_u 1.5e19).** Leg1D now converges on the whole ladder with closed balance. Front (m), Leg1D / Hermes two-T: 2% 3.69 / 3.8. Hermes T_t at 2% is 0.79 eV vs Leg1D 0.26 (T_i and neutral energy are not in Leg1D). Hermes 3% aborted at output 13 (restarting). Fronts at 3–6%: 12.0 / 16.0 / 20.0 m (Leg1D). The uniform-tube fronts barely moved from the bath version; the target temperature did (2.2 → 0.25 eV).

**Density scan, attached (Hermes / Leg1D):** n_u 2e19: T_t 7.7 / 13.0, n_t 14.8 / 6.9e19, flux 3.2 / 2.4e24. 3e19 and 5e19 Hermes aborted (restarting). Ion flux within ~30%; Hermes is denser and colder at the target (T_i, neutral momentum).

**Still open: ARC-regime detachment does not converge.** Tube 0.6 mm, 120 MW, 1e20. Fine c_Ar steps converge to 1.31% (T_t 7 eV, attached). At 1.4% the front forms and keeps drifting (20 m after 4 s of pseudo-time, steadiness about 1e5); the same tube with uniform area also fails at 1.31%. So it is not the geometry. At 4.5 GW/m² over 200 m, the front-vs-c_Ar curve is extremely steep (cf. the paper's 97% dissipation requirement), so a fixed-c_Ar march must wait out a slow, marginally stable drift. Proposed fix: **front-position continuation**. Prescribe the front location and solve for c_Ar with a feedback controller (as real detachment control does, and as Hermes' PI controllers do). That walks the steep or bistable branch directly. The bake must not be re-run before this (the balance guard would now mark those points failed rather than let them lie).

### Exhaust — 2026-11-11 midday: front-position continuation (WIP, StoneLab after a6c6505)

- **Front stability.** After a sharp c_Ar 1.5 → 3% jump, the uniform benchmark tube does not converge: it falls into a **limit cycle** (front 13 → 20 m, whole-tube collapse with T_u ≈ 4 eV, recovery). Gentle continuation had found a steady front at 12 m for the same 3%, so that state is likely time-unstable. This is consistent with DLS theory (uniform B gives a zero stability window; ARC's tube has only B_up/B_t = 1.13). The slow ARC drift may be physics, not only a slow solver.
- **Implementation.** `Constraint1D` in Implicit1D (bordered Newton, two block-tridiagonal solves per iteration, λ = ln c_z relaxed implicitly with τ, per-step cap) plus `Leg1D.solveAtFront`.
  - Hard constraint at small dt: infeasible (one step can't move the state, so λ runs off).
  - Explicit integral controller: oscillates on the steep plant and blows up through a reattachment backflow into the upstream pin.
  - Implicit τ = 0.02 s, 2% cap, no in-march regrid: **fronts 0.1 and 0.25 m converge in 1–2 s each** (c_Ar 1.710%, 1.765%; T_t 1.07, 0.49 eV; balance clean). It still oscillates at 0.5 m.
  - Fixed-c_Ar continuation gave 1.75% → front 0.6 m, so the 0.25 → 0.5 m step is the steep part of the cliff.
- Tried and reverted: a one-sided (fuelling-only) upstream pin. It did not stop the blow-ups, and its kink sits on the steady state (steadiness stalls at 5e-6).
- Next: make the parameter update use the steady sensitivity (secant on converged constrained solves, or a pseudo-arclength (front, c_z) parametrisation) instead of a pseudo-time controller; then sweep the ARC tube and plot c_Ar(front) to show the detachment window.

### Exhaust — 2026-11-11 afternoon: validation scoreboard, row 1 (TCV-X21)

User asked for "experimental results from literature, what a 0-D or other existing approach provides, and what ours does".
- `exhaust/validation/tcvx21_score.py`: the TCV-X21 Ricci distance d (dataset's own metric: cubic interpolation, experiment cropped to the model's range).
  - `check` reproduces the published d for **GRILLIX exactly** (all 12 observables). GBS and TOKAM3X come out within ~15%; their files carry no simulation errors, so the publication treated those somewhat differently.
  - Zero-error experimental points are excluded (they make d infinite).
- Same-inputs head-to-head on target observables, r = 0.2–3 cm. 2PM = basic Stangeby (T_i = T_e, γ 7, same κ and Z_eff as Leg1D). Both get FHRP-fit n_u, T_u per tube and traced L. Leg1D rerun on the neutral-fix code (v2/tcv_*.json).
  - d (Leg1D / 2PM / GBS / GRILLIX / TOKAM3X):
    - fwd: n 5.06/3.23/0.98/1.09/4.18; Te 1.76/1.23/4.72/0.53/1.99; jsat 1.93/1.76/1.81/2.42/3.62; q∥ 4.54/2.46/2.64/4.47/6.93
    - rev: n 2.81/2.68/4.78/2.03; Te 1.21/0.91/3.67/2.14; jsat 2.16/2.43/17.8/4.10; q∥ 5.70/3.31/11.7/6.42
  - **On attached TCV L-mode, 2PM matches or beats Leg1D.** Leg1D's target is too dense and cold (n_t ~1.8× too high): a closed tube with R = 0.99 over-traps neutrals in TCV's open, unbaffled divertor. Next: neutral leakage physics (reported either way, no tuning to win).
- Rows planned: AUG/JET c_N at detachment (Henderson NME 2021) vs Lengyel / extended Lengyel / Leg1D; MAST-U front position and sensitivity vs DLS; Hermes-3 code-to-code.

### Exhaust — 2026-11-11: TCV-X21 re-scored with open-divertor neutral escape (StoneLab, LEG1D_FEATURES)

- Physics: `neutralEscape.width` makes neutrals leave sideways at v_n / w. Width scan 2/5/10 cm, all reported; 5 cm was fixed in advance from λ_n (1.6 cm) × f_x (~2–3).
- Results barely depend on w, so this is physics, not a knob. d at w = 5 cm (Leg1D-open / Leg1D-closed / 2PM):
  - fwd: n 1.87/5.06/3.23; Te 3.08/1.76/1.23; jsat 1.41/1.93/1.76; q∥ 2.70/4.54/2.46
  - rev: n 1.72/2.81/2.68; Te 2.10/1.21/0.91; jsat 2.32/2.16/2.43; q∥ 2.42/5.70/3.31
- Mean d over the 8 target observables: **Leg1D-open 2.20**, 2PM 2.25, Leg1D-closed 3.15, GRILLIX 2.90 (same 0.2–3 cm range), GBS 6.0.
- Leg1D-open beats 2PM on 5 of 8 (n, jsat, q∥) and loses on T_e in both fields: its target is now too hot. The remaining candidate is the single-temperature energy channel (T_i ≠ T_e), which was flagged earlier.
- Rows 2 and 3 (onset AUG/JET, MAST-U front) are set up in validation/rows.json and gated on `frontConstraint` (validation-gate.ts exits 3 until it's set). Literature data is being assembled into validation/data/.

### Exhaust — 2026-11-11 late afternoon: front continuation works; gate open (StoneLab 65a755b)

- `traceFront` (edge/front.ts): the first point comes from the gentle constrained march. After that, small front steps are solved Newton-like (hard constraint, dt0 1e-3, τ 1e-6) from the last converged state, restoring and halving the step on failure; every point must pass balanceProblems.
- Benchmark tube: **0.1 → 15 m, 142 points, 13 min**. Independent fixed-c_Ar fronts land on the curve: 2 % gives 3.69 m (curve: 3.67 m at 1.97 %); 3 % gives 11.95 m (curve: 12.0 m at 2.92 %).
- c_Ar(front) rises monotonically, i.e. the uniform-tube branch is stable. **Correction:** the earlier claim that the 3 % steady state is "probably unstable" was wrong; the limit cycle came from the large 1.5 → 3 % jump.
- Grid noise: c_Ar sawtooth of ~3 % (0.1 %-point jumps at regrids).
- Tests: front.test.ts, a sweep through the onset cliff plus a fixed-c_z consistency check, 19 s. `LEG1D_FEATURES.frontConstraint = true`, so validation-gate passes for the onset and MAST-U rows.
- Data in: AUG/JET onset (24 points; the clean case is AUG #39520, where extended Lengyel gives 3.8 % vs a measured 2 ± 0.5 %). MAST-U SXD/ED/CD front vs f_GW (72 points; sensitivity is 4.5× lower in SXD than CD). TCV Carpita 2024 (108 points). Missing: per-shot |B| along the MAST-U legs (EFIT; probably in the open UKAEA dataset doi:10.14468/9m0q-kc26).

### Exhaust — 2026-11-11 evening: onset row, case A = AUG #39520 (StoneLab scripts/exhaust/aug-39520.ts)

- **Inputs are identical to the extended-Lengyel run** (Body et al. arXiv 2504.05486, eq. 48 + §7.4):
  - q∥,u = P_div,outer (1 − 1/e) (B_tor/B_pol) / (2π(R + a) λ_q,u) = 0.368 GW/m². My first try left out the (1 − 1/e) and gave 0.59, which made the leg sheath-limited at T_t ≈ 110 eV, so check the definition before running.
  - λ_q,u = 2.4 mm (their model's output); L∥ = 20 m; λ_INT/λ_q = 3 over L_div = 5 m (smooth area step); uniform B otherwise (no public AUG equilibrium).
  - N + Ar at the measured 20 : 1 ratio; Z_eff 2.15. Onset criterion T_t = 2 eV, imposed with solveAtFront(0, frontTemp 2).
  - Nitrogen Lz is the Hermes-3 ADAS fit (fixture nitrogen_hermes3_fit.json). Its neon sibling matches radas neon within ~20% for 3–200 eV.
- Results (c_N at T_t = 2 eV, Leg1D / extended Lengyel / measured):
  - n_u 3.3e19: **4.13% / 3.8% / 2.0 ± 0.5%**. T_e,u 103.1 vs their 103 (inputs consistent). f_mom predicted 0.82 vs 0.58 (from their fit).
  - n_u 3.9e19 (their alternative): **2.82% / "matches within uncertainty" (value not stated) / 2.0 ± 0.5%**, T_e,u 102.9.
- Verdict: level with extended Lengyel on this case, both about 2× high at 3.3e19. Open caveat: the residence-time (non-coronal) assumption behind the nitrogen Lz is unknown for the Hermes fit and differs from their radas curve; it can move low-T radiation by about 2×.
- MAST-U shape row is blocked on geometry: the extracted UKAEA files contain only the DLS thresholds, no equilibria or |B|(s).

### Exhaust — 2026-11-11 evening: Hermes-3 code-to-code (two-T bench2) vs current Leg1D

- n_u 1.5e19, uniform 30 m, 50 MW/m². T_t (Hermes / Leg1D), n_t, front:
  - 0%: 10.6 / 32.5 eV, 8.2 / 1.9e19
  - 1%: 6.6 / 10.4
  - **1.5%: 3.92 / 3.86 eV, 7.7 / 7.9e19**
  - **2%: front 3.8 / 3.7 m**, T_t 0.79 / 0.26
  - 3% Hermes aborted twice (SNES); 4% and 6% still running.
- Density scan (no Ar), T_t Hermes / Leg1D: 1e19 15.2 / 64.5; 2e19 7.7 / 13.0; 3e19 3.7 / 5.9; 5e19 2.2 / 3.5.
- **The codes agree at detachment onset and on front position, and disagree in the attached, low-recycling regime** (Hermes recycles much harder).
  - Tested the (B/B_pol)² neutral-diffusion projection (Hermes dneut = 10) in Leg1D: the attached target gets hotter (41 eV), moving away from Hermes, so it is rejected as the cause. The option is kept, default off.
  - Remaining suspects: T_i ≠ T_e (Hermes T_i,t 13 > T_e,t 10.6), distributed upstream fuelling vs a one-cell pin, neutral momentum/pressure.
  - Note this sits in tension with TCV, where the closed-tube Leg1D was too dense (fixed there by escape).
- ARC window trace (tube 0.6 mm, 120 MW, 1e20) running: traced front 0.1 → 0.7 m so far. c_Ar is flat (ARC 1.425%, uniform 1.247%): the onset edge is neutrally stable.

### Exhaust — 2026-11-11 night: apples-to-apples with CFS's code + the Hermes attached gap explained

**CFS setup (cfs-energy/extended-lengyel notebooks/config.yml `AUG_39520_t5s`, notebook 8):**
- Lz from radas ADAS netCDF (N ADF11 1996, Ar 1989), reference_ne_tau 0.5 ms·n20 = 5e16.
- Weights N 1.0, Ar 0.05; sheath γ **8**; κ_e0 2390 with **no Z_eff correction**; λ_q 2.4 mm from α_t; f_share (1 − 1/e)·2/3.
- Outputs: c_N 3.7% (paper 3.8%), T_sep 102.7 eV, f_mom 0.58, p_div 1.7 Pa.

**Nitrogen curve check:**
- Hermes-3's N fit equals Mavrin N at ne_τ 5e16 within 10–15% (3–100 eV).
- Mavrin Ar vs our radas Ar (CFS's file) agree within ~25%.
- New fixture nitrogen_mavrin_5e16.json, from CFS's pinned radas 2025.6.2 Mavrin coefficients; 1 eV value held below the fit's floor.

**Leg1D with CFS-matched inputs (γ 8, κ_Z 1, Mavrin N):**
- c_N **3.95%** at 3.3e19 (Hermes N: 3.84%); **2.72%** at 3.9e19. Measured 2.0 ± 0.5%.
- Agrees with extended Lengyel within ~5%, so the Lz choice is a ~3% effect.
- The ~2× excess vs experiment is shared by the 0-D and 1-D models: common inputs or common missing physics (λ_q as a model output, T_i ≠ T_e, molecules), not atomic data.
- Leg1D predicts f_mom 0.81 vs their fitted 0.58; T_u 95 vs 102.7 eV.

**Hermes attached gap, root cause: T_i ≠ T_e.**
- In Hermes' two-T benchmark the ions run ~2× hotter than the electrons (T_i 138 vs T_e 67 eV upstream, 26 vs 14 near the target). Power is split 50/50 and ion conduction is ~40× weaker, so the ions carry their energy convectively.
- Single-T Leg1D is a different plasma: lower total pressure, hotter and thinner target.
- Near detachment, collisional coupling ties T_i ≈ T_e, which is why the codes agree there (1.5%: T_t 3.92 vs 3.86; front at 2% 3.8 vs 3.7 m).
- The TCV T_e overshoot (open-divertor Leg1D) points the same way. **Next physics extension: two-temperature Leg1D.**

### Exhaust — 2026-11-12: two-temperature Leg1D (StoneLab 761b92c + kinetic sheath)

- **Model.** State [n, nv, E_e, n0, E_i]. Spitzer κ_e and Braginskii κ_i (κ0i 60). Equipartition 3(m_e/m_i) n ν_e (T_e − T_i). v·dp_s/ds work per species. Electrons take radiation, ionisation and their share of recombination; ions take CX and the ionised neutral's energy (T_n,eff = min(T_n, T_i)). Upstream q split by ionHeatFraction.
- **Kinetic sheath:** γ_e = 2 + eφ/T_e (zero current), γ_i = 2.5.
  - Bug caught: γ_i = 2.5 + m c_s²/2T_i double-counts the flow energy that v·dp/ds already removed from E_i, and drained target-cell ions to the 0.05 eV floor (Newton stalled at dt 5e-11).
  - Hermes adds that term and subtracts it again in its boundary flux (sheath_boundary.cxx:785).
- **Tests:** collapses onto single-T under very strong equipartition (lnΛ ≥ 1e7: T_u 0.65%, T_t/flux 1.2%; the residual is ion conduction); power balance closes; T_i,u > T_e,u. Single-T results unchanged.
- **Hermes two-T benchmark** (0% Ar; Hermes / Leg1D-2T / Leg1D-1T):
  - T_e,t 10.6 / **9.35** / 32.5; T_i,u 138 / **132** / —; T_e,u 66.6 / 52.8 / 63.1; n_t 8.2 / 13.0 / 1.9e19; flux 2.47 / 3.51 / 1.05e24.
  - **The attached gap mostly closes.**
  - New offsets: T_e,u 20% low; detachment ~0.5% Ar earlier (1.5%: front 3.4 m vs Hermes attached at 3.9 eV; Hermes reaches 3.8 m at 2%).
  - Density scan at 2, 3, 5e19 fails to start in 2T mode (robustness bug, open).
- **TCV-X21 with 2T** (mean d over 8 target observables): fi 0.3 gives 2.29 and fi 0.5 gives 3.23, vs 1T-escape 2.20 and 2PM 2.25.
  - **The hypothesis that T_i ≠ T_e explains the TCV T_e overshoot is NOT supported**: d(T_e,t) ≈ 3.0 is unchanged. fi 0.5 worsens the IR q∥, because with the upstream T_e matched the ion power is added on top.
  - The TCV T_e,t overshoot has another cause (candidates: probe T_e systematics, cross-field transport in the far SOL, the closure itself).

### Exhaust — 2026-11-12: fixing the obvious ones (2T start-up, T_e,u gap, comparison bug)

1. **2T higher-density start-up "failure"** was the balance guard rejecting converged states: "exchange heats +7.7%". The Franck-Condon energy of ionised neutrals (1.5 T_n,eff per ionisation) beat CX cooling once T_i ≪ T_e at the target.
   - Fix: the balance now reports `neutralEnergy` as a declared input, bounded by 3/2 T_n per neutral supplied (recycled + recombined); `other` is CX + recombination only and must not heat.
   - The n 3e19 case: neutral energy 4.98 MW vs bound 5.32 MW, other −1.17 MW. The 2T density scan now converges at all densities.
2. **T_e,u 20% low vs Hermes = conductivity convention.** Hermes' braginskii_conduction uses κ = 3.16/√2 · p τ/m with τ = 1/Σν (default "multispecies": ν_ei + ν_ee + ...). ν_ee/ν_ei ≈ 0.7, so its effective κ0e is ≈ 980–1240 vs Spitzer 2390 (Spitzer–Härm already includes e–e; summing ν_ee likely double counts).
   - Diagnostic run with Leg1D κ_Z = 2.17 (Hermes-effective κ): T_e,u Hermes / ours = 65.9/64.1, 67.4/65.7, 68.8/67.4, 70.7/69.5 (n 1, 2, 3, 5e19); T_i,u 142.9/140.1, 132.3/130.1, 121.5/120.3, 106.4/105.3. **Upstream agreement 1–3%.**
3. **Comparison-script bug (mine):** hermes_compare read Hermes' target n, T and flux at the last cell centre, while Leg1D reports sheath-face values.
   - Fixed: face values are last/guard-cell averages, and flux = n_face · max(v, c_s,face); Hermes' dump lacks the guard-cell momentum.
   - With face values (Spitzer κ, 2T), flux Hermes / ours: 1e19 16.5/11.3; 2e19 35.7/51.8; **3e19 62.0/63.9; 5e19 83.6/77.5**. The apparent 2.4× high-density flux gap was this bug.
   - Script is now in exhaust/validation/hermes_compare.py.
- **Remaining real differences** sit in the recycling region / neutral model:
  - At 1.5e19 attached, n_t is 1.7× and flux 1.4× Hermes, and T_i,t is about half.
  - Detachment comes earlier in Leg1D-2T: at 1.5% Ar, T_t 1.8 eV (κ-matched) vs Hermes 4.0.
  - Candidate: Hermes evolves neutral momentum and pressure (its neutrals are a full fluid); ours diffuse at a fixed birth T.
- Process: added ~/.local/bin/killpat (never matches its own command line) after killing my shell with pgrep -f yet again.

### Exhaust — 2026-11-12: fixing the known-broken list, part 1

- **ARC front stall.** The slow mode was upstream momentum (density-pin cell, v ≈ 1 km/s) on the 200 m leg, not the front.
  - The pseudo-time constrained march collapsed dt to ~3e-5 after failures. At that dt a hard constraint is infeasible: c_Ar swung between 0.08% and 5.4%, and the plasma was kicked into a 1e22 m⁻³ cold pile-up at 1.8 m.
  - Fix: **steady Newton continuation** (`newtonAtFront`: bordered system, dt → ∞, exact constraint) from the previous converged point; regrid every 4 points then re-Newton; the march is the fallback.
  - Also fixed the constraint residual measure (|G_λ|·min(dt, τ); it was |G_λ dt|, which blows up at dt → ∞).
  - Bench 0.1–20 m: < 4 min, 0 failures (was ~13 min with failures).
- **Fixed-c_Ar failure at onset** (bench 2%): use the c_Ar(front) trace instead. Two-temperature trace with Hermes-matched κ: onset ~1.7%; **c_Ar 2% → front 4.6 m vs Hermes 3.8 m**. With Spitzer κ the 2% front is at 8 m, so the κ convention matters for front position too.
- **Neutral model:** Hermes with simplified neutrals (isothermal 3.5 eV, v = 0, density only) at 0% Ar moves n_t 7.45 → 9.48e19 and flux 24.8 → 26.6e23, vs Leg1D-2T 13.0 / 35.1. So it explains ~⅓ of the remaining low-density target gap; deprioritised.
- **Hermes 3%:** fails from a cold start and from a direct 2 → 3% restart. Restart ramp 2.25 → 3% (bench2/ramp.sh) running, slowly.
- ARC traces (pseudo-time version, stalled near 5 m): ARC geometry rose 1.426 → 1.462% over 0.1–5 m; uniform stayed flat within ±1%. Full traces are rerunning with Newton continuation.

### Exhaust — 2026-11-12: known-broken list, part 2 (StoneLab fb824ef)

- **Steady Newton continuation, three bugs/limits found and fixed:**
  1. The bordered step refused a negative denominator (a pseudo-time stability check). With a hard constraint, any sign is valid, and the sign flips exactly where dc_Ar/dfront ≤ 0, i.e. where continuation is needed. On ARC, Newton had been failing at iteration 0 and silently falling back to the march, so the earlier "Newton" ARC run was identical to the march run.
  2. The constraint ln(T(s*)/5) is ill-conditioned for sharp fronts (ARC: 5 → 20 eV within 5 cm). New `frontPosition` measure: the interpolated 5 eV crossing, continuous through onset.
  3. Newton's basin near the target is ~1 mm of front motion (df 0.001 converges in 6 iterations; 0.005 does not). Added a secant predictor and Newton-first step halving (march only at the smallest step).
- **ARC trace still not usable (OPEN).**
  - Closed tube: steps stay ~0.5–1 mm because the plasma below the front collapses into an extremely dense cold cushion (n ≈ 1e22, n_n ≈ 1e23 m⁻³ ≈ 400 Pa at T 0.9 eV, vs ARC's design p_div ≈ 20 Pa). That is unphysical neutral trapping in a closed tube with no pumping.
  - With neutral escape (5 or 20 cm), the trace lands on an unphysical branch (c_Ar ≈ 30%, T_u 380 → 259 eV).
  - Needs a physically grounded neutral sink for ARC (pumping / p_div target) and a better-posed continuation; not solved today.
  - Partial ARC result (march traces, closed tube, first ~5 m): ARC geometry c_Ar 1.426 → 1.462%; uniform flat within ±1%. Only the sign of the trend, not a window.
- Bench (two-temperature) traces 0.1–20 m complete. Hermes 3% ramp: step 2.25%, output 19 of 40 (very slow).

### Exhaust — 2026-11-12: MAST-U shape row scored; neutral projection; pumped reservoir (StoneLab after fb824ef)

- **Neutral projection.** ARC's long leg has B/B_pol ≈ 100–270, so (B/B_pol)² ≈ 1e4–7e4: Leg1D neutrals in ARC were ~1e4× too immobile along s. That is the likely cause of the 1e23 m⁻³ cushion and the mm-step stiffness.
  - Added `SolTube.pitchSq` (capped at 1e5) and `legForTube(..., { neutralProjection })`.
  - First look: at 1.2% Ar the ARC-geometry target is 75 eV with the projection vs ~15 eV without. A first-order effect. ARC traces with the projection are running.
- **Pumped reservoir** (`neutralEscape.background`): ill-posed with a pinned upstream density. At n0 = 3.3e18 the target pressure exceeded upstream, because the excess particles leave through the pin. Needs a particle-balance closure (core fuelling + pumping) before use. Not used.
- **MAST-U row** (validation/mastu_score.py). Geometry: SOLPS grids from the open dataset (ring 21, ~0.5 mm), matching Table 1 / DLS ratios within 2–6%. Density is the control (traceFront control: density), with neutral projection on, one-temperature, same q∥,u for all shapes (P_SOL 1.14 MW, ⅓ to the lower outer leg, λ_q 5 mm).
  - **Deuterium only:** onset needs n_u ~ 2.8e20 for CD, which is unphysical. MAST-U detachment needs carbon.
  - **With intrinsic carbon** (Mavrin, ne_τ 5e16): onset vs CD = −67%/−54% (SXD/ED) at c_C 1%, **−56%/−43% at 3%**. DLS −55%/−40%; measured < −37% for both. **Onset ordering and magnitude: good.**
  - **Front sensitivity: fails.** One stated calibration (model CD onset ↔ f_GW 40%).
    - c_C 3%: SXD RMS 0.116 m (d 3.9), ED 0.146 m (d 4.9), CD 0.043 m (d 0.9).
    - Slope at f_GW 38–42%: CD/SXD measured 3.6 vs model 0.4; the model's SXD front is ~2.5× too mobile with density.
  - The paper credits much of the SXD stability to neutral baffling plus the B gradient. A single 1-D tube without baffling or 2-D neutrals does not capture it. Neutral physics is again the weakest part of the model.

### Exhaust — 2026-11-12: 2-D neutral model, phase 1–2 (StoneLab neutrals/)

- **`neutrals/diffusion2d`:** steady fluid-neutral diffusion on the poloidal plane (masked FV, cylindrical, harmonic-mean D, albedo walls with a half-cell diffusion resistance, sparse LU + nested dissection from ehd/sparse).
  - Tests: analytic line source in an absorbing medium (K0) within 3%; particle conservation 1e-10; pumped walls.
- **`neutrals/coupling`:** tubes + 2-D neutrals. Conservative mapping (tube cell ↔ containing grid cell; 2-D loss = volume-weighted tube ionisation). Sources = recycled target flux at the strike point + recombination. D = (T_n/m)/(ν + v_th/λ_max). Picard with log-space relaxation 0.5. Leg1D `neutralPin` holds the tube's neutrals at the 2-D value.
  - Background/core loss (ionisation inside the LCFS at n_sep, 50 eV) is needed: without it the reflecting vessel is a pure-Neumann problem (singular LU).
- **Process lesson:** `tsc -p .` in packages/physics excludes edge/numeric/etc. Type-check with `npx tsc --noEmit -p tsconfig.numeric.json`. This surfaced one real type error from today.
- **TCV-X21 with 2-D neutrals** (q from the closed-tube T-matched run, so T_u drifts ~22 vs 24 eV; λ_max 0.1 m; albedo 1): converges in 13 iterations; global count closes; ~50% of recycled neutrals are ionised in the confined plasma (geometric escape).
  - Ricci d, fwd / rev: n 1.46/1.27, Te 2.22/1.80, jsat **0.99**/2.39, q∥ 2.25/3.19.
  - **Mean 1.95**: best so far (closed 3.15, escape width 2.20, 2PM 2.25, GRILLIX 2.90), with no escape parameter.
  - To do: T-matched closure inside the coupling; sensitivity to λ_max and to the core-loss model.
- **TCV 2-D neutrals, robustness:**
  - T_u-matched closure inside the coupling (q nudged by (T_goal/T_u)^(3.5·0.7) each Picard iteration; 13 iterations, T_u error 0.00%): mean d **1.99** (both fields) vs 2PM 2.25.
  - λ_max 0.05 / 0.1 / 0.3 m: forward mean 1.76 / 1.73 / 1.77, i.e. insensitive.
  - jsat ≈ 1.0 in every variant. T_e,t remains the weakest observable (1.6–2.7).
  - Scorer gains EXTRA="name=path_{field}" variants.
- **MAST-U with 2-D neutrals** (mastu-neutrals.ts): rings 21–27 (geometry JSON now carries `flux_tubes_all`), EIRENE wall/baffle (lower half, Z = 0 symmetry), elliptical core-fuelling sink, c_C 3%, no pump (cryopump installed only from MU04), λ_q 5 mm. Density ladder ×1.12, Picard per point.
  - Onset vs CD: SXD < −43% (detached at the lowest density), ED −34%; measured < −37% for both.
  - **CD front slope at f_GW 38–42% now matches: 0.032 vs 0.029 m/%** (1-D tube: 0.008). CD/SXD sensitivity ratio 1.4 (measured 3.6; 1-D tube 0.4).
  - SXD and ED slopes are still ~3× too high (0.022 / 0.029 vs 0.008). RMS SXD 0.161, ED 0.135, CD 0.011 m.
  - Detached targets are far too cold (0.06–0.9 eV, recombination-dominated: 2–3e21 recombined vs 0.2–2e21 recycled per radian) vs measured ~1–5 eV.
  - Suspect: missing molecular physics (MAR/MAD, molecular radiation), which MAST-U spectroscopy shows matter in detachment.
  - Bug: after a density step, the first Picard step uses neutrals from the old plasma, so the change test passes at iteration 1. Enforce ≥ 3 iterations.

### Exhaust — 2026-11-12 (night): molecular hydrogen; ARC wall-mapping bug (StoneLab ae1d1e7 and after)

- **Reduced D2 model (`atomic/amjuel.ts`).**
  - AMJUEL H.4 fits extracted verbatim from EIRENE's amjuel.tex (eirene.de/old_eirene) by `scripts/exhaust/data/amjuel_h4_extract.py`. Layout check: the extracted 2.1.5 equals Hermes-3's independent copy exactly.
  - Hermes-3 has no molecule model either ("Hermes-3 does not yet have a hydrogenic molecule model" in its docs).
  - Channels: 2.2.5g dissociation; 2.2.9 ionisation with H2+ fates 2.2.14/12/11; 2.2.10; MAR 3.2.3r + 2.2.17r; MAD 3.2.3d + 2.2.17d; MAI 3.2.3i.
  - Nuclei are conserved per channel (unit test).
  - Electron energy costs are threshold-scale values (±50%; AMJUEL has no H.10 for these). H rates are used for D (isotope effect not modelled). Vibrational excitation losses are not counted separately.
  - **Bug caught by a cheap test:** several fits diverge outside their fitted range (3.2.3i reaches 1e+18 m³/s at 0.1 eV, and several jump above 1 keV). Inputs are clamped to 0.3–1000 eV.
- **Leg1D `molecules`:** per-cell D2 density from the 2-D model.
  - Ion source/sink (MAI, dissociative ionisation, MAR), electron costs, MAR pair thermal energy and momentum.
  - Atoms released go into the neutral equation, or the 2-D atom source when pinned.
  - Balance gains `molecular`; particle residual counts molecular nuclei.
- **2-D coupling:** second field for D2 (0.1 eV, mass 4).
  - Target recycling as D2 (FMOL); non-pumped atom wall hits recombine to D2 (WREC, lagged one Picard iteration).
  - Molecule destruction products go into the atom source. Conservation is tested.
- **Implicit1D step-growth guard:** a converged step whose density or energy changes by more than 4× anywhere is rejected and dt is cut. Newton had been accepting 8 eV → 7 keV jumps when a large source was switched on.
  - Remaining: a fixed (non-depleting) molecule cloud ≥ 1e17 m⁻³ in a 4e20 plasma still drives a slow runaway. That input is unphysical (an infinite nuclei source); the self-consistent 2-D coupling does not do it.
- **ARC coupled-run crash = mapping bug, fixed.**
  - ARC's field lines are so shallow that the last ~5 m of each tube lies within a few mm of the target plate. The 2 cm grid cell there has its centre outside the wall, so those tube cells mapped to "no cell". Recycling was dropped (4.9e18 vs ~1e24) and the near-target plasma saw no neutrals, which made the attached tubes jump to 400–540 eV.
  - Fix: snap to the nearest in-vessel cell (≤ 3 cells); strike = the last tube cell's cell; `unmapped` count reported.
  - New coupling test: a shallow wall-hugging tube, molecules, conservation.
  - TCV baseline unchanged by the fix (mean d 1.99).
  - Also: Picard needs ≥ 3 iterations after a parameter change (MAST-U, TCV); the ARC script restores a tube's state if its solve throws.
- **TCV-X21 with molecules** (MATCH=1, mean Ricci d over the 8 target observables):

  | variant | fwd n / Te / jsat / q | rev n / Te / jsat / q | mean |
  |---|---|---|---|
  | 2-D atoms only | 1.38 / 2.35 / 1.01 / 2.43 | 1.29 / 1.61 / 2.39 / 3.45 | **1.99** |
  | + D2, FMOL = WREC = 1 | 2.47 / 1.74 / 1.41 / 2.32 | 1.96 / 1.19 / 2.23 / 3.10 | 2.05 |
  | + D2, FMOL = WREC = 0.5 | 2.02 / 1.98 / 1.19 / 2.36 | 1.69 / 1.34 / 2.25 / 3.20 | 2.00 |
  | 2PM (same inputs) | | | 2.25 |

  - Molecules make the attached TCV targets cooler and denser (T_t −7 to −18%, n_t +15 to +35%). They fix much of the long-open T_e miss and cost the same in density: **net neutral at TCV**. Expected, since TCV here is attached (7–20 eV), where MAR is small.
- **MAST-U, rerun with ≥ 3 Picard iterations (CORRECTION) and with molecules** (c_C 3%, mastu_score.py; scorer now accepts the `nu` key):

  | variant | SXD d / slope | ED d / slope | CD d / slope | CD/SXD ratio |
  |---|---|---|---|---|
  | measured slope (m per % f_GW) | 0.0080 | 0.0083 | 0.0285 | 3.6 |
  | 2-D atoms, ≥ 3 iterations | 4.25 / 0.022 | 4.97 / 0.030 | 0.55 / 0.016 | 0.7 |
  | + D2 (FMOL = WREC = 1) | 6.05 / 0.029 | 5.09 / 0.038 | 0.66 / 0.013 | 0.4 |

  - **Correction:** the earlier "CD slope matches (0.032 vs 0.029), ratio 1.4" came partly from the premature-convergence bug (1 Picard iteration after a density step). Properly converged: CD 0.016 and ratio 0.7. The 2-D neutrals still improved on the 1-D tube (ratio 0.4 there, CD slope 0.008), but less than claimed.
  - Molecules do not warm the detached targets (they stay ≈ 0.05–0.2 eV) and make the SXD/ED fronts *more* mobile. AMJUEL MAR is negligible below ~1 eV, so it cannot rescue a target that has already collapsed to 0.1 eV.
  - Note: the measured 1–5 eV were Langmuir-probe values, which are known to read high in detachment. The over-cold target may be partly a comparison artefact. Check against the paper's spectroscopic T_e before chasing it.
  - SXD/ED front mobility is now the main open validation miss. Candidates: cross-field transport between tubes (independent tubes now), a carbon source that scales with conditions (fixed 3% now), neutral–plasma momentum exchange (ion–molecule elastic friction missing), and the 1 cm grid vs baffle gaps.

### Exhaust — 2026-11-13 (early): ARC coupled runs were invalid; exchange-mode coupling (StoneLab f928c1d, 2ac5f4c, e9ce171)

- **RETRACTION: every earlier ARC 2-D coupled result is invalid**, including the 4-tube arc_/arcmol_ and 8-tube arc8_/arc8mol_ runs (killed). Three compounding faults:
  1. **Bad closed-tube starts, never checked.** Tubes 3–7 were marched (sealed) to 0.8% Ar and landed on states radiating 2.7e3× (tube 3) to 9.8e4× (tube 5) their input power, with n_max 6.7e23 and balance residuals up to 6.5e5× input. These seeded every coupled run; the 1e28–3e29 /rad "tube ionisation" came from them. The bake preflight's balanceProblems() was never applied to this driver.
  2. **Pinned coupling starves the near-separatrix tubes.** ARC's recycling layer is ~1 mm thick (λ_iz ≈ 0.4 mm at n_e 1e21), and tubes 0–2 are 5–11 mm wide at the target, while the 2-D cells are 2 cm. Pinning the tube neutrals to a cell average spreads the layer over metres of grazing field line. At iteration 1 the 2-D solve (old plasma) predicted 1e23 /rad ionised in the tubes; re-solved, they ionised 1e20, lost the dense layer and went sheath-limited (T_t 400–570 eV, T_u 440–600). Valid, balanced states, but an artefact of the closure.
  3. **Runaway states accepted.** Tube solves reaching 1e3–4e9 eV were kept; "restore on throw" only caught exceptions.
- **Fixes (all committed):**
  - **Driver guards.** Every tube solve must pass balanceProblems() and T_max < 3× its start; otherwise the state is restored and the tube's argon is held back. A tube rejected 3 iterations running aborts the run, because a frozen tube is an inexhaustible source.
  - **Validated starts and argon ramp.** The closed-tube continuation stops at the last converged, balanced c_Ar (tube 3 at 0.4%, tube 4 at 0.2%, tube 5 at 0%; the rest at 0.8%). The remainder ramps at c_Ar/8 per Picard iteration inside the coupled run. Starts are cached (START_CACHE); all 8 are steady with particle residual < 1e-12.
  - **Exchange-mode coupling (`exchange: true`, two-scale).** Each tube keeps its own 1-D neutrals and target recycling, and exchanges with the 2-D field through its sides at ν_x = v_n / width(s), with width = dPsi/(R B_p). For the 2-D model a tube is a source ν_x n_tube V and an absorber of rate ν_x V/V_c (the same term), so particles are conserved exactly. The tube plasma's ionisation is not a 2-D sink, which avoids double counting. Unit test: 2-D source = tube outflow to 1e-9, residual < 1e-8, tube particle balance closes.
  - **Drain step.** Before the first 2-D solve, each tube is solved against an empty field. Without it, the sealed inventories (~1e27 /rad opening transient) flooded the vessel.
- **Result 1: ARC, 8 tubes, exchange mode, c_Ar 0.8% everywhere, no pump (wall albedo 1).** 40 iterations, change 1e-2, still drifting slowly because nothing removes neutrals from the sealed vessel.

  | tube (mm) | 0.3 | 0.6 | 1.0 | 1.5 | 2.0 | 3.0 | 4.0 | 5.5 |
  |---|---|---|---|---|---|---|---|---|
  | T_u (eV) | 505 | 509 | 327 | 205 | 133 | 37 | 17 | 5 |
  | T_t (eV) | 69 | 13 | 1.2 | 1.0 | 0.18 | 0.19 | 0.28 | 0.29 |
  | n_t (m⁻³) | 9.3e20 | 5.2e21 | 3.9e21 | 2.4e21 | 1.6e19 | 8e18 | 1e19 | 7e18 |
  | tube n_0 near target (m⁻³) | 5e20 | 6e20 | 1.3e22 | 7.8e21 | 1.5e19 | 9e18 | 7e18 | 4e18 |

  - About 3% of the recycled flux leaks sideways at the start, rising to ~100% of recycling as the outer tubes detach. Almost all of it is re-absorbed by neighbouring tubes.
  - The separatrix tube (0.3 mm, carrying most of q_∥) stays attached at 69 eV with uniform 0.8% Ar. It is not dissipated the way CFS's 0-D model (f_rad 93%, c_Ar,div 0.9%) has it. Not yet a like-for-like comparison: argon is a fixed uniform fraction here (no enrichment or transport) and nothing is pumped.
  - Neutral pressure: 2-D field at the strike points 0.6–1e19 m⁻³ (0.3–4.6 Pa as 3 eV atoms). Inside the recycling layers 5e20–1.3e22 (240–6100 Pa). CFS's 20 Pa design value is a divertor-volume (gauge-like) pressure, so it compares with the former, not the latter.
- **Running:** a pump-albedo scan (0.98 / 0.9 / 0.7 on the divertor floor, Z < −4.0 m; the V3A wall has no pump ducts) for the divertor-volume pressure vs 20 Pa and its effect on the front.
- **Lesson** (the cheap-guards rule, missed again): every driver that hands one solver's state to another must check power and particle balance at the handoff, not only inside the bake.

### 2026-11-13 (night): ARC pump scan and first argon scan (exchange mode, 8 tubes)

**Pump scan** (c_Ar 0.8%, wall albedo PUMPALB below Z < -4.0 m as a pump stand-in):

| albedo | pumped /rad | divertor-volume n_0 | p (3 eV atoms) | tube-0 T_t |
|---|---|---|---|---|
| 0.98 | 3.5e19 | ~1.0e17 m^-3 | ~0.05 Pa | 69.5 eV |
| 0.9  | 1.2e20 | ~1.2e17 | ~0.05 Pa | 70.7 eV |
| 0.7  | 2.1e20 | ~1.3e17 | ~0.06 Pa | 71.9 eV |

Recycled flux is ~1e23 /rad, so even albedo 0.7 pumps 0.2%: the neutrals stay inside the dense plasma fan
(the tubes absorb what they leak) and the open divertor volume is nearly empty, 400x below CFS's 20 Pa.
The 8 traced tubes cover only 0.3-5.5 mm; there is no far-SOL / PFR plasma, so nothing fills or
compresses gas in the divertor volume. Target conditions are insensitive to the pump, under 3% change.

**Argon scan, c_Ar 1.2% and 1.6%** (60 iterations planned): both runs ABORTED on the 3-rejection guard,
for tube 0 (separatrix, 0.3 mm), after 36 and 17 iterations.
- 1.2%: tube 0 T_t was not monotone: 25 -> 28 -> 52 -> 97 -> 146 eV over iterations 28-34. Then three
  rejections on the steady balance residual (3e-2, -23 with T_max 6.4 keV, 0.19).
- 1.6%: tube 0 cooled steadily, 13.7 -> 8.2 eV, then three rejections (residual -0.12, -0.72, 1.8).
- Other tubes at 1.6% (it 17): T_t 3.1 / 0.44 / 1.9 / 0.25 / 0.24 / 0.40 / 0.42 eV.
- Closed-tube starts: tubes 3-5 still fail continuation above 0-0.4% Ar, so they start low and ramp.

Diagnosis: the residual is the *steady* energy balance (no dW/dt term), so a residual-only rejection
means the solve ran out of its 20k steps with a moving front, the same ARC front drift already logged
on 2026-11-11. Except for the 6.4 keV state, these were not unphysical; the tube was not steady.
The separatrix tube is still the only attached tube. Its transition lies between 1.2% and 1.6% uniform
Ar, but these runs cannot pin it down.

Next: TRANSIENT=1 (StoneLab 56894a7) carries a residual-only, non-steady tube state forward as
"unconverged (transient)", while T-cap, over-radiation and heating-exchange failures still reject.
This makes the coupling a lockstep pseudo-transient. Relaunched at 1.2% and 1.6% with 80 iterations
(arc8tr_cz*.log). A run is only called converged with zero unconverged tubes. The real fix is still
front-position continuation for tube 0.

### 2026-11-12 (early): transient argon runs and first front scans
- cz 1.6%, TRANSIENT=1, 8 tubes: CONVERGED (it 60, change 9e-5, 0 unconverged, 0 rejected; out/in = 1.01). T_t 0.47 3.30 0.21 0.18 0.18 0.17 0.24 0.25 eV. The whole divertor is detached except tube 1 (0.6 mm).
  - Divertor neutral pressure 0.37 Pa (3 eV atoms) vs CFS p_div 20 Pa: off by ~50x. Suspect the 2-D neutral model / pump albedo / closure, not argon. Open.
- cz 1.2%: aborted at it 42. Tube 0 hit the T cap (1.5e3 eV, then 7e4 eV). This is a runaway, not a transient front, so TRANSIENT mode doesn't cover it.
- Front scans (arc-front.ts, frozen 2-D background):
  - c_Ar is NON-MONOTONE in front height. Tube 1 @1.2%: 9.0 / 18.9 / 1.8 / 19.6 % for 0.5 / 1 / 2 / 5 m. @1.6%: 2.0 / 2.8 / 2.0 / 2.4 / 4.3 / 3.2 / 5.5 % for 0.5-40 m.
  - rad/in is pinned at 0.74-0.85 whatever c_Ar is, with target/in ~0. So with this background the front position is barely controlled by argon; the remaining ~20% leaves sideways via the exchange.
  - The curve isn't usable as-is. Three scans died with "singular diagonal block" in solveAtFront (tube 0 at 1.6%, past 2 m; tube 0 at 1.2%; tube 1 at 1.2%, past 5 m).
  - Not yet comparable with CFS's 0.9%.

### 2026-11-12: p_div "50x gap" was a definition mismatch; front-solver diagnosis
**p_div.** CFS's p_div is not a computed gas pressure. extended_lengyel/initialize.py:
p_div = Γ∥,t · sin(2.5°) / F, where F = 2 · ¼ v̄(D2, 300 K) / (k·300 K) is the Kallenbach flux-to-pressure factor (Γ⊥ per Pa; 7.855e22 m⁻²s⁻¹/Pa with CFS's ion mass). It is evaluated at detachment onset; nominal values Γ∥ 3.70e25, n_t 2.58e21, T_t 2.66 eV give 20.6 Pa. Our 0.37 Pa was the 2-D neutral density, a different quantity.

Our runs on CFS's definition (peak tube):

| run | peak p_div (CFS def.) | per-tube values |
|---|---|---|
| 0.8% Ar | 91 Pa | 0.6 mm tube, T_t 13 eV; others 38 / 20 / 12 Pa |
| 1.6% Ar | 46 Pa | 0.6 mm tube, T_t 3.3 eV |

Same range as CFS's 20.6 Pa, somewhat higher.

**Real defect left over.** The pump scan (albedo 0.7 / 0.9 / 0.98) leaves every tube unchanged to 3 digits, and the 2-D density moves only 1.04 → 1.26e17. Two causes:
- Exchange-mode tubes keep their recycling layer: tube n_n is 1e19-5e21, the 2-D background ≤ 2e19.
- The 2-D grid has no far-SOL/PFR plasma and no 300 K molecules.

Consequences:
- The model cannot yet say anything about pumping or closure, and does not reproduce the empirical Kallenbach gauge-pressure relation (2-D gauge-equivalent ~0.03 Pa vs 46 Pa from flux).
- Fix path: molecules in exchange mode, plus a far-SOL/PFR background.

**Front scans (item 2).**
- arc-front's frozen-background tube reproduces the coupled state exactly (steadiness 4.4e-7 on load).
- An intermediate "loaded state is unsteady" result was MY check-script bug: its header was cut one line before neutralEscape. Disregard it.
- The round trip failed: solveAtFront(0.649 m) "converged" at c_Ar 4.73% with the real front at 0.469 m.
  - The temperature measure T(h) = 5 eV was met on a second, shallow crossing: a 6.4 eV bump at 0.50 m, then a ~5 eV plateau from 0.55 to 0.75 m.
  - Same cause for the non-monotone c_Ar(front) and the singular-block crashes (dT(h)/dc ≈ 0 on a plateau).
- Fix:
  - solveAtFront takes `measure`, and always checks the first crossing (positionError, |err| < 1 cm + 2%).
  - arc-front now does a round trip, then small-step continuation both ways (Newton, then march, position measure, bisect once).

**1.2% runaway (item 3).**
- Marching tube 0 from the aborted state (arc-tube-march.ts) gives a relaxation oscillation: sane (T_u 500-640 eV, T_t 3-4 eV) → 1e5 eV / Mach 10 → sane → ...
- Every pseudo-step Newton-converged under the ×4 growth guard.
- Fix (StoneLab 980755d): Implicit1D `admissible` hook. Leg1D rejects steps with T > 2·T_u,conduction-limited (+50 eV; ions with κ_i) or |M| > 10. Mach 3 was too strict, since starts relax through M ≈ 3.5.
- All 33 edge/neutrals/numeric tests pass.
- With the guard the march stops (not converged) at T_u 904 eV instead of producing garbage.
- Underlying cause: once tube 0 reattaches, the frozen 2-D background (≤ 2e19) refills it with neutrals along the leg. The plasma they make flows BACK up the entire tube, near-sonic everywhere and M = −10 in the upstream cell, where the n_sep density pin acts as an unlimited sink.
- That sink is unphysical. Options:
  - a one-sided pin (fuel only), smoothed so Newton doesn't chatter on the kink;
  - a bounded upstream outflow (core-edge particle sink).
- Either changes what "n_sep fixed" means, so it is an open modelling decision, not changed overnight.

**Front continuation rerun** on the guarded code: tubes 0 and 1 of cz 1.6% (arc8tr_cz0.016_frontC_t{0,1}.log), results pending.

**Front continuation, working (StoneLab 9076082).** Adaptive-step steady Newton; the ×4 growth limit now applies only to pseudo-time steps.

Tube 0 (0.3 mm), cz 1.6% coupled background frozen:
- 60+ converged points from 0.146 to 0.767 m. The round trip is exact (0.649 m ↔ 1.600%).
- c_Ar(front) is smooth with a MINIMUM: 1.259% at 0.18 m. It rises to 1.285% at 0.146 m and to 1.775% at 0.767 m.
- The c_Ar minimum is a fold:
  - At fixed c_Ar, fronts below ~0.18 m are on the unstable branch.
  - Below c_Ar ≈ 1.26% the front cannot sit in the leg; it jumps to the target (detachment onset with hysteresis).
- Stable detached fronts move only ~0.6 m (0.18 → 0.77 m) for +0.5% Ar, out of a 123 m leg. rad/in 0.83-0.85, T_t 0.45-0.76 eV.
- Continuation stops at both ends; the upper end has a steepening slope, possibly a second fold.

Tube 1 (0.6 mm, T_t 3.3 eV, front at 0.002 m):
- Not one step succeeds. The onset kink in frontPosition (T_t crossing 5 eV) is the likely blocker.
- Needs a smooth front measure across onset, or continuation in c_Ar up to the first in-leg front.

This is a frozen-background, single-tube result, not yet comparable to CFS's 0.9% (theirs is onset at T_t 2.7 eV, in a 0-D model).

**Tube 1 & the neighbour-exchange fix (StoneLab c01c0b0).**
- frontPosition had a one-cell jump at onset (extrapolation used −(L−s_N) instead of +). Fixed; continuous now.
- Steady Newton needed:
  - more iterations (the 50% damping gives linear convergence): maxNewtonSteady = 4 × maxNewton;
  - a larger ln c cap per solve (MAXDLNC, default 3).
- Tube 1 then moves 0.002 → 0.007 m only by going from 1.6% to 5.5% Ar.
- Fixed-c_Ar ramp up to 8%: tube 1 stays at T_t 2.4 eV with the front at 1.2 cm, rad/in saturated at ~0.77.
- The missing power is flow work (0.03 → 0.18 of input). The tube is flow-through: its recycled neutrals leave sideways (escaped/flux 0.02 → 0.17), the n_sep pin refuels from upstream, and the flow is M 1.1-1.5 mid-leg and M 7 near the target.
- Escape-rate test (width ×10, ×100 at 1.6%): T_t 3.3 → 2.4 → 0.67 eV, rad/in 0.79 → 0.90 → 0.98. The sideways exchange controls tube 1.
- Diagnosis: each tube exchanged with its 2 cm 2-D cell, which averages the mm recycling layer with empty space, so neighbours' gas is diluted ~100× and every tube drains. This is the same defect as the pump insensitivity.
- Fix: `neighbours: true` (exchange mode).
  - Adjacent tubes exchange directly, matched at equal poloidal distance from the target, half the rate per side.
  - Only tube 0's inner side and the last tube's outer side see the 2-D field.
  - Test: the 2-D source equals the outer-side outflow, and the two tubes' total escape matches the 2-D net gain to < 5%.
- Runs launched (nbr.sh, arc8nb_*): 0.8% / pa 0.9, 1.6% / pa 0.9, 1.6% / pa 0.7 (pump sensitivity), each followed by front continuation of tubes 0 and 1.

**Neighbour-exchange runs (arc8nb_*, before the pin fix).**
- 1.6% Ar: tube 1 now detaches (T_t 0.65 eV, was 3.3); every tube is detached; peak p_div (CFS def.) 32 Pa.
- The pump now matters. At pa 0.7 vs 0.9: tube 0 T_t 1.95 vs 1.32 eV, pumped 3.0e21 vs 2.0e21, 2-D density 0.26 vs 0.38 Pa.
- Not converged at 80 iterations (change 2-3e-2).
- 0.8%: tube 1 T_t 287 eV with target/in 4.64. The balance "closed" only via flowWork = −5.2 × input. balanceProblems did not flag it; that's a guard gap.
- ROOT CAUSE: the upstream n_sep pin removed particles WITHOUT their momentum and thermal energy, so v = nv/n and T = E/n of the remaining plasma rose. That is a momentum/energy source; kinetic energy is not tracked, so it showed up as flow work.
- The same bug explains the 1.2% Mach −10 backflow and keV runaway in cell 0. Diagnosis "unlimited sink" corrected: it was a non-conservative sink.
- Fix (StoneLab 7df98ad): the pin sink removes S·v and S·E/n.
  - Balance gets upstreamSink.
  - New guards: target > (1+tol)·in, and flowWork < −tol·in.
  - The neighbour conservation test is now exact (final no-op step), < 1%.
  - The upstream-BC "decision" is moot for now: the pin stays two-sided but conservative.
- Rerun with a fresh start cache (startcache2): arc8np_ 0.8 / 1.2 / 1.6 % at pa 0.9, and 1.6% at pa 0.7.

**Pin-fix reruns (arc8np_*, StoneLab 7df98ad, fresh start cache).** 4 cases × 80 iterations, 0 rejections; 1.2% no longer runs away.

Coupled state (tubes 0 / 1):

| case | T_t (eV) | peak p_div (CFS def.) | iteration change |
|---|---|---|---|
| 0.8% | 5.2 / 3.4 | 98 Pa | 1.6e-2 |
| 1.2% | 2.3 / 1.4 | 56 Pa | 2.3e-2 |
| 1.6% / pa 0.9 | 0.62 / 0.57 | 8.6 Pa | 1.1e-1 |
| 1.6% / pa 0.7 | 1.32 / 0.62 | 31.5 Pa | 3.5e-2 |

- No case is converged.
- Tubes ≥ 1.0 mm are detached in every case.

Front continuation (frozen background of the 1.6% runs):
- Monotone, no fold (the old 1.26% / 0.18 m fold was a pin artifact).
- Tube 0, pa 0.9: front 0.02 m at 0.94% Ar, 0.10 m at 1.19%, 0.17 m at 1.6%, 0.30 m at 2.19%, 0.62 m at 3.04%, 0.92 m at 3.50%.
- Tube 0, pa 0.7 (stronger pump): 0.10 m needs 2.15%; 0.83 m needs 4.6%. More pumping → more argon for the same front, the right direction.
- Tube 1, pa 0.9: 0.09 m at 1.23%, 0.30 m at 4.7%. Steeper than tube 0.
- 0.8% / 1.2% backgrounds: attached tubes, continuation from the target gets no further point.

Read:
- Tube 0's front leaves the target at ~0.9% Ar, consistent with CFS's c_Ar,div 0.9%. This could be coincidental (frozen background, single tube, 3 eV atoms, no molecules).
- Fronts are very stiff: < 1 m of the 123 m leg for ×3.7 argon. No sign of a front parked high in the leg with argon alone.

Open:
- upstreamSink = 0.21 of input for tubes 0/1 at 0.8% (energy carried off by plasma the n_sep pin removes).
- Coupled convergence.
- Continuation from attached states.

**Upstream sink & fuel-only pin (StoneLab 455351c, a16695d).**
- Tube 0 at 0.8% (two-sided): subsonic return flow M −0.3…−0.38 over the whole upstream half, removed at the midplane. ~4% of particles, but 21% of power at ~490 eV.
- ARC is an up-down symmetric double null, so the outer midplane is a stagnation point and cannot drain plasma.
- Option `upstreamPin: "fuel-only"`: a source only, softplus over 1% of n_sep. n_sep becomes a floor.
- Tube 0 at 0.8% on a frozen background:
  - converges in 139 steps, M = 0.00 upstream, upstreamSink 0;
  - rad 0.51 → 0.78, T_t 5.2 → 3.9 eV;
  - **n_u rises to 1.48e20** (n_sep becomes an output, set by the particle balance).
- Coupled fuel-only from sealed starts: 0.8% / 1.2% look sane (T_t tube 0 2.4 / 1.9 eV at it ~95).
- 1.6% collapsed: exchange 7e20 → 2e26 at it 2, every tube at 0.16 eV. The sealed starts' neutral inventory can't drain upstream anymore and only the pump removes it. Initial-condition artifact; killed.
- Rerun with RESUME from the converged two-sided states (arc8fo_cz0.016_pa{0.9,0.7}_res).

**Regression found & fixed (b48abff).** The admissible T cap used q_u only. Hermes-style benchmarks heat through `external` with q_u ~ 0, so every step was rejected and the leg never left its initial state (v6 bench "NOT CONVERGED" at all c_z). The cap now includes positive external heating; regression test added. ARC runs (no external) were unaffected. v6 benchmark rerunning.

**Hermes argon (bench2) done.**
- 5 eV front: 3.8 m (2%), 5.9 m (ramp 2.25%), 15.8 m (4%), 18.7 m (6%).
- Target n ~1e14 (burnt out).
- Leg1D (v5) at 2%: front 0.07 m (not converged); at 3%: 12.2 m.

**Hermes-3 argon benchmark: detached fronts agree (Leg1D v6, StoneLab b48abff+; TWOT KZ=2.17 n_u 1.5e19).**

| c_Ar | front (Hermes / Leg1D) | T_u (Hermes / Leg1D) |
|---|---|---|
| 2% | 3.8 / 5.3 m | 57.6 / 55.1 eV |
| 2.25% | 5.9 / 7.1 m (Hermes ramp, output 40) | 54.9 / 52.8 eV |
| 4% | 15.8 / 16.0 m | 38.0 / 34.9 eV |
| 6% | 18.7 / 18.3 m | 19.6 / 20.7 eV |

- Every Leg1D point converged. v5 had 2% NOT CONVERGED at front 0.07 m.
- Remaining gaps:
  - Detached T_t 0.2 eV (Leg1D) vs 0.7 eV (Hermes).
  - Attached cases: Leg1D T_t low and n_t high (1%: 4.2 vs 6.6 eV; known recycling-region / neutral-model difference).
- The 3% Hermes run aborted (SNES) and is not a result.
- This is the first quantitative code-to-code check of detached front position.

**Fuel-only 1.6% (resumed from two-sided, StoneLab fe39d17).**
- The first resume aborted on the script's "3× start" T cap: tube 6 at 47.4 eV vs a 47 eV cap; its start was argon-cooled to T_u 16 eV. The cap is now ≥ 2 × conduction-limited.
- After 100 more iterations:
  - every tube at T_t 0.14-0.22 eV; recycled 1e20 vs pumped 3e21 (pin-fuelled, pumped);
  - fronts 40-47 m up the 123 m leg (pa 0.9: 46.7 / 43.2 / 45.0 / 44.3 m for tubes 0-3; pa 0.7: ~40 m);
  - n_u 1.17 / 0.94 e20 for tubes 0 / 1.
- Still drifting (change 3-4e-2).
- Fuel-only 1.2%: fronts 0.1-0.5 m. A cliff between 1.2% and 1.6%? Testing with coupled 1.3 / 1.4 / 1.5 % runs resumed from the 1.2% state (foscan.sh).

**Fuel-only front scans on frozen backgrounds are INVALID.**
- At 0.01% Ar the front stays ~33 m up, because the tube's n_u climbs to 4.2e20 (4 × n_sep).
- The frozen neutral reservoir keeps fuelling it, and the fuel-only pin can't remove plasma.
- Breakdown: radiation 0.42 (∝ n²), CX 0.29, flow work 0.18.
- Single-tube front control with fuel-only needs the 2-D field to respond. Use coupled runs only.

**Coupled fuel-only scan 1.3 / 1.4 / 1.5 % (150 iterations, resumed from 1.2%).**
- Every case drifts to deep detachment: T_t 0.14-0.17 eV, fronts tube 0 = 43.3 / 46.6 / 49.6 m (tubes 1-3: 41-46 m).
- Still drifting (change ~3.5e-2), along nearly the same trajectory whatever c_Ar. The slow particle-inventory / pump mode dominates, not argon.
- The 1.2% starting state was itself still falling (T_t 1.9 → 0.57 eV over its last iterations), so "1.2% attached" is not established.
- Weak argon sensitivity once detached: ~3 m per 0.1% Ar.
- Next: 1.2% continued (c2), 1.0% from 1.2%, 1.6% continued (c3). Fronts and n_u are now logged every iteration (StoneLab arc-neutrals).

**Continuations c2 / from012 / c3 (150 iterations each, fuel-only, pa 0.9). The drift is in the OUTER coupling iteration, not in physics time.**

Front height (m) for tubes 0 / 1 / 2 / 3, at iteration 1 → 150:

| run | iteration 1 | iteration 150 |
|---|---|---|
| 1.2% continued | 0.46 / 0.15 / 0.55 / 17.7 | 40.0 / 38.1 / 41.6 / 40.9 |
| 1.0% from the 1.2% state | 0.37 / 0.14 / 0.36 / 17.5 | 26.4 / 28.8 / 38.0 / 39.1 |
| 1.6% continued | 47.0 / 43.5 / 45.1 / 44.3 | 64.2 / 58.1 / 53.8 / 47.9 |

- Change stays at 1.5e-2 to 1e-1 throughout. The outer tubes climb at about 0.15 m per iteration at every c_Ar, and the 1.0% and 1.2% traces are nearly identical.
- Detachment spreads inward: tube 2 lets go first (2 → 15 → 23 m), then tubes 0 and 1.
- n_u of the inner tubes is 1.2-1.5e20, at the fuel-only floor or above it.
- Every tube solve is fully steady at every iteration (unconverged 0 in 149 of 150 iterations).
- Freezing the background stops the drift: tube 3 marched from the final 1.2% state is already steady (steadiness 4e-8, 0 steps, front 40.85 m).
- So the drift is the tube ↔ neutral-background fixed-point (Picard) iteration, damped by log relaxation 0.3, creeping along. It is NOT a physical front transient, and NOT an argon threshold.
- No argon threshold can be read off these runs until the outer iteration converges, or is shown to have no fixed point (a positive-feedback radial detachment cascade).
- Test in progress: RELAX 0.6 and 1.0 from the c2 state.
  - Drift ∝ relax and decelerating → slow but convergent; use Anderson acceleration.
  - Drift diverges or oscillates → unstable coupled mode; needs a Newton or continuation formulation.

**Relaxation test (30 iterations from the c2 state, 1.2%).**

| relax | drift, tube 3 / tube 7 (m/iteration) |
|---|---|
| 0.3 | 0.15 / 0.14 |
| 0.6 | 0.16 / 0.18 |
| 1.0 | 0.29 / 0.31 |

- No oscillation and no deceleration: the fixed-point map has gain about 1.
- Particle balance: exchange out 7.3e22, back in 6.9e22, pumped 3.2e21, i.e. 95% recirculation.
- Added opt-in Anderson mixing (StoneLab bf1fea2, `ANDERSON=m`) and a fixed-point residual in the log line.

**Anderson alone (ANDERSON=4) stalled.** Residual 0.13-0.19 at 1.2% and 0.05-0.09 at 1.6%. Tube 0's front jumped ~1 m every 3-4 iterations, with an n_u sawtooth of 1.24-1.34e20.

**Root cause: the coupled runs NEVER regridded the tubes.**
- All 8 tubes keep the start grid: 1-2 cm cells at the target, 0.7 m at 10 m, 1.4-1.9 m at 40-60 m.
- Every detached coupled front above about 10 m was therefore under-resolved and moved in cell-sized jumps. This is the same artifact as the retracted single-tube "cliff".
- The 40-60 m climb in the c2 / c3 / 1.3-1.5% runs is NOT a resolved result.
- Fix: `TubeNeutralCoupling.regridTubes()` (StoneLab ca25597), with `REGRID=1` in arc-neutrals. It regrids each tube, interpolates the background and molecules in ln n, remaps, and resets the Anderson history. Test added.

**REGRID every iteration + Anderson 4 (first 11-14 iterations).**
- The inner tubes REVERSE and settle:
  - 1.2%: tube 0 41.1 → 36.1 m, tubes 0-4 now 34-38 m;
  - 1.6%: tube 0 64.3 → 60.3 m, moving 0.05 m per iteration and slowing.
- The outer tubes 5 and 6 flip-flop with period 2 (1.6%, tube 6: 64.7 / 99.4 / 65.8 / 97.5 ...), so the residual rises to about 0.5.
- Regridding 5-8 tubes every iteration also resets Anderson every iteration.
- Now: REGRID_EVERY=5 REGRID_MOVE=3 ANDERSON=4, 80 iterations, from c2 and c3 (StoneLab 4c0cccc).

**REGRID_EVERY=5 REGRID_MOVE=3 ANDERSON=4 (from the c2 and c3 states).**

Inner tubes CONVERGED (fronts steady within about 0.3 m over the last ~40 iterations):

| tube | 1.2% | 1.6% |
|---|---|---|
| 0 | 38.2 m | 61.2 m |
| 1 | 35.5 m | 55.6 m |
| 2 | 35.0 m | 50.1-50.5 m |

- T_t 0.17-0.22 eV.
- n_u for tubes 0/1 is 1.37 / 1.16e20 at 1.2% and 1.35 / 1.11e20 at 1.6%.
- Divertor neutral density 1.3e18 (1.2%) / 1.9e18 (1.6%).
- So the separatrix-tube front sits ~22 m higher per +0.4% Ar, inside the ~120 m leg: a stable detached front in the leg at fixed c_Ar.
- Tubes 3, 4 and 7 still creep (about 0.1 m per iteration). Tubes 5 and 6 stay bistable (1.2%, tube 6: 64-69 ↔ 86-93 m). The residual of 0.06-0.6 is dominated by them.
- BUG: the 1.6% run stopped at iteration 49 on change < 1e-3 while resid was 5.8e-2. Under Anderson a small step is not convergence. The stop test is now on the residual (StoneLab 2d1e917, RESTOL).
- CAVEAT: both starts had drifted on the bad grid. Hysteresis test running: 0.8% resolved, and 1.2% ramped up from the 0.8% fuel-only state (T_t of tubes 0/1 about 2 eV). If 1.2% from below lands at 35-38 m, the detached branch is unique.

**Hysteresis test, first 100 iterations (from the 0.8% fuel-only state; REGRID 5 / 3, ANDERSON 4).**

Fronts (m) after 100 iterations:

| case | tubes 0 / 1 / 2 | tube 3 | tube 4 | T_t (tubes 0 / 1) | resid |
|---|---|---|---|---|---|
| 0.8% | 0.03 / 0.02 / 0.18 | 16.5 | 23.6 | 1.37 / 1.05 eV | 4.4e-2 |
| 1.2% from below | 0.62 / 0.09 / 0.67 | 20.2 | 23.6 | 0.57 / 0.56 eV | 0.2 |
| 1.2% from above (aarg5) | 38.2 / 35.5 / 35.0 | 37.9 | 43.7 | — | — |

- NOT YET HYSTERESIS: the lower branch is still creeping. Tube 3 went 11.5 → 20 m (about 0.1 m per iteration), and tubes 0-2 began lifting in the last 10 iterations (0.5-1.7 m).
- The 0.8% run creeps the same way (tube 3: 11 → 16.5 m; tube 4: 17 → 24 m).
- It could be a slow inward detachment cascade that ends on the upper branch.
- Anderson history was being reset at every regrid (every 5 iterations). It is now carried to the new cells (StoneLab 9abd318).
- Running 200 more iterations each: 1.2% up2 (from below), 1.2% dn2 (from above), 0.8% up2.

**Long steady continuations (200 more iterations, Anderson history now kept across regrids): still not converged.**
- From above (dn2): tubes 0 / 1 hold at 38.9 / 36.1 m, but tubes 3 / 4 creep (38 → 40, 45 → 47 m); resid ~0.3.
- From below (up2): tubes 0 / 1 at 0.47 / 0.45 m with T_t falling to 0.39 eV; tube 2 lifted 0.7 → 15 m; resid ~0.1.
- 0.8% up2: tubes 0 / 1 at 0.3 / 0.2 m, T_t 1.37 → 0.41 eV.
- The steady outer iteration cannot get below resid ~0.07. The iteration count is not time, so the creep can't be interpreted.

**TIME-ACCURATE coupling (StoneLab a72d9d2).**
- `Leg1D.solve({ tEnd, dtMax })` lands exactly on tEnd; tested, including that split marches add up.
- `PHYS_DT` in arc-neutrals: every tube marches exactly dt per coupling iteration, against a quasi-steady neutral field (relax 1, no Anderson).

1.2%, dt = 2 ms, 400 iterations = 0.8 s, from both branches. Fronts (m) at t = 0.8 s:

| start | tubes 0 / 1 / 2 / 3 / 4 | T_t |
|---|---|---|
| from below (tlo) | 73.3 / 66.5 / 62.0 / 68.2 / 85.4 | 0.17 eV |
| from above (thi) | 74.8 / 68.5 / 62.2 / 70.6 / 85.9 | 0.17 eV |

- The two starts converge onto one trajectory: NO HYSTERESIS. The earlier "lower branch" was an artifact of the steady iteration. From below, tubes 0 / 1 detach to 35 / 32 m within 0.1 s.
- The fronts keep rising at about 20 m/s at t = 0.8 s, decelerating only slowly. Tube 7's front is at 114.6 m of 118.9 m.
- No stable front position at 1.2% Ar in this model. CAVEAT: the dt convergence check fails.

Tube 0 front against time:

| time | dt 2 ms | dt 0.5 ms |
|---|---|---|
| 0.05 s | 17 m | 50 m |
| 0.1 s | 35 m | 58 m |

- The smaller step moves FASTER, consistent with the one-step neutral lag damping the 2 ms run. Speeds are not trustworthy; the direction (upward from both starts) is consistent.
- Running dt 0.25 ms.

**dt convergence: lagged vs implicit coupling** (1.2%, tube 0 front, started from up2).

| scheme | 0.025 s | 0.05 s | 0.1 s |
|---|---|---|---|
| lagged, dt 2 ms | 8 m | 17 m | 35 m |
| lagged, dt 0.5 ms | 32 m | 50 m | 58 m |
| lagged, dt 0.25 ms | 46 m | 62 m | 63 m |
| implicit (SUBITER=4), dt 2 ms | — | 47 m | 66 m |
| implicit (SUBITER=4), dt 1 ms | — | 60 m | 68 m |

- With the neutrals lagged one step, the front speed scaled with dt. Implicit sub-iteration (StoneLab 8ad2e3f) removes most of that: by 0.1 s every variant sits at 58-68 m. Only the first ~50 ms jump stays dt-sensitive.
- Sub-iteration residuals do NOT contract within a step: 0.11 / 0.55 / 1.16 / 0.63, so the result is only partially implicit.
- Per-tube residuals are now logged (aec5a7b) to see whether bistable tubes 5 / 6 dominate.
- Physical picture so far at 1.2%: the separatrix-tube front leaves the target and reaches ~60 m within ~50 ms, then climbs slowly (tens of m/s).
- Running: implicit dt 2 ms to ~1 s at 0.8% (from up2), 1.2% (continuing s4dt2) and 1.6% (from aarg5). Question: does ANY c_Ar give a front that stops in the leg?

**1 s implicit runs (SUBITER=4, dt 2 ms, regrid every 5 / move 3).** Tube 0 (separatrix) front height, measured from the target, against time; times are measured from each run's start state. The 1.2% run continues s4dt2, so its times include that run's first 0.1 s.

| t | 0.8% | 1.2% | 1.6% |
|---|---|---|---|
| 0.1 s | 50 m | 35→67 m (s4dt2) | 81 m |
| 0.3 s | 62 m | 74 m | 86 m |
| 0.5 s | 65 m | 80 m | 92 m |
| 0.7 s | 67 m | 88 m | 90 m |
| 0.9 s | 72 m | 89→86 m | 96 m |
| 1.0 s | 73 m | 86 m | 98 m |

- No run has clearly stopped. 0.8% and 1.6% still climb at ~10-20 m/s over the last 0.5 s. 1.2% peaked at 88.6 m and has sat at 85-86 m for 0.3 s. That is the only plateau candidate, and its size is about the step-to-step noise.
- Front heights jitter ±3-5 m from step to step (e.g. 0.8% at 0.7 → 0.8 s: 66.7 → 64.7 → 72.1 m), because the sub-iteration doesn't converge within a step.
- Final per-tube residuals:
  - 0.8%: inner tubes 0-3 at 0.16-0.48, outer tubes ≤0.03;
  - 1.2%: ≤0.1 everywhere;
  - 1.6%: 0.19-0.81 in tubes 0-4.
  - So by now the coupling error is in the inner (detached, front-in-the-leg) tubes, not in the bistable outer tubes 5/6.
- Outer tubes 5-7 sit at 100-116 m in every run: essentially at the X-point end of the leg (tube 7 leg 119 m).
- T_t is 0.12-0.19 eV everywhere: fully detached targets at all three argon levels.
- n_u (separatrix) grows over the run, from 1.37 to 1.71 (×1e20, 1.2%), while the fuel-only pin is a floor. Upstream density is rising with neutral buildup, which would tend to pull the front back down. This is a slow feedback that a 1 s run cannot settle.
- Ordering is monotonic in c_Ar, as it should be (0.8 < 1.2 < 1.6).
- Running: all three extended by 2 s (ITER=1000, arc8fo_cz*_impl2).

**3 s implicit runs (the 1 s runs extended by 2 s, arc8fo_cz*_impl2).** Tube 0 front height, total physical time:

| t | 0.8% | 1.2% | 1.6% |
|---|---|---|---|
| 1.0 s | 73 m | 86 m | 98 m |
| 1.5 s | 76 m | 86 m | 93 m |
| 2.0 s | 80 m | 88 m | 100 m |
| 2.5 s | 83 m | 89 m | 100 m |
| 3.0 s | 84 m | 95 m | 102 m |

- **0.8%: the front is decelerating:** about 15 m/s at 1 s, about 4 m/s over 2-2.5 s, and about 2 m/s over the last 0.5 s (83 → 84 m, inside the ±3 m jitter). This is the closest to a held front, at about 85 m, but the inner-tube residuals are 0.6-0.8 at the end.
- **1.2%: the "plateau" at 86 m was not real.** It held about 0.7 s, then climbed again to 95 m by 3 s (about 10 m/s at the end).
- **1.6%: the front is at 100-106 m**, near the top of the leg. Coupling residuals are 1-3.5 in tubes 1-4, so this run is not trustworthy beyond "front near the X-point end".
- Separatrix n_u rises with neutral buildup at low argon (0.8%: 1.47 → 1.9-2.0 ×1e20) and stays at about 1.6-1.7 at 1.2/1.6%.
- All targets stay at 0.12-0.18 eV.
- **Verdict:** with this coupling, no c_Ar in 0.8-1.6% gives a clearly steady front within 3 s. 0.8% looks like it is converging toward roughly 85 m (about 70% up the leg), and higher argon pushes the front toward the X-point. The limiting factor is now numerical: sub-iteration residuals don't contract (up to 0.8 at 0.8%, 3.5 at 1.6%), producing ±3-5 m jitter. A Newton/monolithic coupled step, or at least an accelerated sub-iteration, is needed before quoting a held-front argon level.

**Sub-iteration mixing test** (0.8%, from the 3 s end state, 10 steps × SUBITER=8, dt 2 ms; subtest_A/B/C).

| mixing | in-step residual | tube 0 front over 20 ms |
|---|---|---|
| A: relax 1, no Anderson (production) | 0.3-0.95, no contraction | 84.0 → 81.5 m |
| B: relax 0.5 | 0.11-0.28 | 83.9 → 82.4 m |
| C: relax 0.5 + Anderson 5 | floor ~0.06 by sub 2-3 | 84.06 → 84.02 m |

- The production setting (A) moved the front 2.5 m in 20 ms from coupling error alone. The ±3-5 m jitter in the 1-3 s trajectories is numerical, and their slow trends are suspect too.
- With C the 0.8% front is stationary to 0.04 m over 20 ms.
- C's residual floor (~0.06) does not fall with more sub-iterations. That points to a non-iteration source (adaptive inner dt or regrid noise), still to be found.
- Running: 0.8/1.2/1.6% extended by 1 s with C settings (SUBITER=4, arc8fo_cz*_aa).

**Fixed-argon fronts with converged coupling (RELAX 0.5 + ANDERSON 5, SUBITER 4, dt 2 ms; 1 s from the 3 s states; arc8fo_cz*_aa).**

**Geometry correction:** the tubes run midplane → target, with L = 222 m (tube 0) down to 119 m (tube 7). Primary X-point height above the target, by tube 0-7: 157, 143, 128, 111, 104, 94, 87, 79 m. The earlier "leg ~120 m / near the X-point end" statements were wrong; they used tube 7's total length.

Tube 0 front over the 1 s run:

| c_Ar | start | 0.25 s | 0.5 s | 0.75 s | 1.0 s | drift |
|---|---|---|---|---|---|---|
| 0.8% | 84.0 | 84.0 | 84.1 | 84.1 | 84.3 | ±0.3 m: HELD |
| 1.2% | 94.3 | 93.1 | 93.0 | 93.1 | 92.3 | −2 m, mostly in the first 0.25 s; then ~0.7 m/0.75 s |
| 1.6% | 101.2 | 99.1 | 98.4 | 97.4 | 96.2 | −5 m/s: retreating (the relax-1 runs had overshot) |

Front as a fraction of the target → X-point distance at 1.0 s:

| c_Ar | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 |
|---|---|---|---|---|---|---|---|---|
| 0.8% | 0.54 | 0.55 | 0.55 | 0.59 | 0.74 | >1 | >1 | >1 |
| 1.2% | 0.59 | 0.60 | 0.62 | 0.80 | 0.99 | >1 | >1 | >1 |
| 1.6% | 0.61 | 0.63 | 0.65 | 0.88 | >1 | >1 | >1 | >1 |

- **With converged coupling, fixed argon DOES hold the separatrix front in the leg.** At 0.8% it sits at 84 m, 54% of the way to the X-point, steady to ±0.3 m over 1 s.
- **1.2% is nearly steady** at 92-93 m (59%).
- **1.6% is still retreating** from an overshoot; its front is at or below 96 m (61%).
- The earlier "fronts climb at 10-20 m/s and never stop" result was entirely the relax-1 sub-iteration error.
- Front sensitivity: d(h_front)/d(c_Ar) is about 20 m per 1% Ar on the separatrix tube, roughly 13% of the leg per 1% Ar.
- Outer tubes (≥3 mm, tubes 5-7) have their 5 eV point above the X-point at every argon level. Tube 4 reaches the X-point at 1.2%. The far SOL is cold well above the X-point.
- Residuals at the end are 0.01-0.16, all tubes. T_t is 0.12-0.19 eV.
- Caveats:
  - all starts come from the relax-1 trajectories;
  - uniqueness / hysteresis under the converged coupling is untested;
  - residual floor ~0.06;
  - diffusive neutrals, no molecules, no drifts, 8 tubes, fuel-only n_sep floor.
- Running:
  - 1.6% for 1 s more (aa2), to see where it settles;
  - 1.2% started from the 0.8% held state (aaup), to approach from below. It should reach ~92 m if the front is unique.

**Uniqueness test at 1.2%, and what actually sets the front** (arc8fo_cz0.012_aaup = 1.2% started from the held 0.8% state; arc8fo_cz0.016_aa2 = 1.6% for 1 s more).

| run | c_Ar | tube 0 n_u (1e20) | tube 0 front | c_Ar · n_u² |
|---|---|---|---|---|
| 0.8% aa | 0.8% | 1.96 | 84.1 m | 3.1 |
| 1.2% from below (aaup) | 1.2% | 1.97 → 1.68 in <0.2 s, then flat | 84.0 m, ±0.3 over 1 s | 3.4 |
| 1.2% from above (aa) | 1.2% | 1.75 | 92.5 m | 3.7 |
| 1.6% aa2 | 1.6% | 1.57 → 1.51 | 95.4 → 94.7 m | 3.6-3.9 |

- **Not unique: at 1.2% there are two quasi-steady states, 84 m and 92.5 m**, each stationary to under 1 m over 1 s.
- Raising argon from 0.8 to 1.2% did not move the inner fronts at all (tubes 0-2: 84.0 / 77.6 / 70.7 m, unchanged). Instead the separatrix density dropped 15% within 0.2 s.
- Front height tracks roughly c_Ar · n_u², as a Lengyel scaling would predict. It is not set by c_Ar alone.
- **Mechanism:** under the fuel-only pin, n_sep is only a FLOOR (1.0e20) and n_u floats at 1.5-2.0e20 according to the particle inventory. The inventory is removed only by the pump (~4e21/s). So n_u, and with it the front, is history-dependent on the pumping timescale (≫1 s here). The "held fronts" are quasi-steady states of a slowly draining inventory, not unique equilibria.
- Physically, n_u is set by fueling vs pumping, a control input. The well-posed question is therefore front(c_Ar, n_u) at FIXED upstream density, which is also what CFS's 0-D model fixes.
- Our n_u is 1.5-2× CFS's n_sep = 1e20. With n_u held at 1e20, detachment would need about (1.7)² ≈ 3× the argon.
- Next: fixed-n_u runs (two-sided pin, fixed since 7df98ad) at CFS's n_sep. These give front vs c_Ar directly comparable to the 0-D model. Separately, measure the inventory drain time to see whether a fuel-only state ever reaches the floor.

**Fixed-n_u (two-sided pin) runs are INVALID: the pin is an energy sink holding the front** (arc8fn_cz0.012/0.024/0.036, 0.5 s each).

- Results as run (tube 0 front):
  - 1.2% → 92 m;
  - 2.4% → 92 m;
  - 3.6% → 106 m.
  - The front did not move when n_u dropped 43% (1.75 → 1.0) or when argon doubled.
- Single-tube check (arc-tube-march.ts, now with a CZ override; tube 0 of arc8fn_cz0.012, frozen background, two-sided pin, marched to steady):

| c_Ar | front | rad / P_in | upstream-pin sink / P_in | flow work / P_in | target / P_in |
|---|---|---|---|---|---|
| 1.2% | 91.9 m | 0.59 | 0.22 | 0.05 | 0.00 |
| 0.4% | 91.9 m | 0.43 | 0.33 | 0.09 | 0.00 |
| 0 | 91.6 m | 0.016 | 0.53 | 0.28 | 0.00 |

- With NO argon the front stays at 92 m. Half of P_in leaves through the two-sided pin: plasma ionised from the background neutrals in the leg flows back upstream, and the pin removes it with ~5 T_u ≈ 2 keV per ion.
- A real midplane is a stagnation point with no such outflow, so these fronts are pinned by an unphysical energy drain, not by argon. That is the same "unlimited sink" flagged on 2026-11-12. balanceProblems does not flag it, because upstreamSink is a declared, signed term.
- Consequence: the well-posed "fixed n_u" question needs a stagnation boundary (fuel-only) PLUS density feedback (fuelling/pumping adjusted to hold n_u), the way a real machine holds density. It cannot use the two-sided pin.
- TODO guard: flag upstreamSink > ~5% of P_in as a problem.

### 2026-11-13 — fuel-only single tube, frozen neutrals, argon off (tm_fo008_cz{0.008,0})
Start: arc8fo_cz0.008_aa tube 0 (front 84.3 m, n_u 1.97e20), stagnation (fuel-only) boundary, neutral background frozen.
- c_Ar 0.8%: converged in 28 steps, front 84.1 m, rad 0.83 of input, target 0, upSink 0, n_u 1.97e20. Consistent with the coupled run.
- c_Ar 0:    converged (836 steps), front 80.0 m, rad 0.12, flow 0.16, target 0, upSink 0, n_u 1.03e21 (5x up), problems: none.
Reading: with the gas frozen, removing argon does NOT re-attach the tube; it fills with plasma (n_u 5x) from the
fixed neutral source and the front barely moves. The listed channels sum to only ~0.28 of input at c=0, so most of
the power leaves via a channel the balance line doesn't print (presumably ionisation/CX into the frozen gas; unverified).
Verdict: this test cannot separate argon from the neutral background — a frozen ionisation source with no pump
response is itself unphysical. Need: (1) all energy channels in the balance print, (2) the zero-argon case in the
fully coupled 8-tube system (neutrals respond, pump removes), before claiming argon holds the fuel-only fronts.
Note: the waiter's pgrep matched its own launch line (literal arc-tube-march.ts) and never exited; stopped manually.

### 2026-11-13 — papers from the CFS boundary physicist + DLS on ARC V3A
Papers (user's Downloads): Cowley et al 2022 NF 62 086046 (DLS model extended + SOLPS-ITER box grids; CC-BY);
Verhaegh et al 2025 Commun. Phys. 8:215 (MAST-U CD/ED/SXD shaping + baffling; its open dataset is the one already
in our scoreboard). Context from the user's CFS call: ARC's goal is a detachment front held BETWEEN the two X-points;
SPARC and ARC builds have different targets.
DLS on our traced tube 0 (scratchpad dls.ts/dls2.ts; q fed by a linear ramp to the primary X-point, Lipschultz 2016):
- X-points on tube 0: primary at h = 156.6 m (parallel, above target), secondary at h = 23.1 m (8.2 cm from the line).
- C(h_f)/C(0) rises monotonically on every tube: ~1.3 at mid-leg, ~2.0 at the primary X-point. No negative-sensitivity
  (unstable) region anywhere on V3A, so DLS gives no fold. Near the target C is almost flat (+0.1% over 0.3 m,
  +0.3% over 1 m), so the front is extremely sensitive there and then stiffens up the leg.
- Calibrated on the 0.8% coupled run (C = sqrt(c_Ar) n_u), DLS predicts: 1.2%-below 91.8 m (model 84.0),
  1.2%-above 98.8 (92.5), 1.6% 98.3 (94.7). The right direction, and DLS moves the front ~1.3-2x further than our model.
  Cowley found the same with SOLPS (fronts less sensitive than DLS; constant-pressure assumption is the main gap).
  The "non-unique" 1.2% states are mostly just different sqrt(c) n_u, i.e. the same DLS control parameter.
  The 1.2%-from-below state lagging by 7.8 m is the one hint of stickiness.
- The old public-page claim "fold at 1.26%, 18 cm off target" (iph.so/exhaust/validation, printed 2026-11-13) is not
  supported by DLS on this geometry and comes from the retracted ARC coupled runs.
Things the papers add to our to-do: Cowley's front definition (peak of d(q/B)/ds with a 50%-loss window) alongside 5 eV;
scan n_u and P_SOL, not only impurity (Cowley fig 15: they behave differently); corrected D2 + D+ -> D2+ + D molecular CX
rate (Verhaegh: EIRENE default underestimates MAR at T<2 eV for D); neutral elastic collisions (up to 15% of P_SOL);
baffling/neutral trapping is what makes total flux expansion pay off.

### 2026-11-13 — Hermes-3 argon ramp completed (2.5%, 2.75%) vs Leg1D (TWOT KZ=2.17 n_u 1.5e19, StoneLab e83bd3f)
Hermes ramp_cz2.50 (17 h) and ramp_cz2.75 finished, no "Aborting"; energy closure lower bound 0.91 (ok); ramp_cz3.00 running.
| c_Ar | front Hermes / Leg1D (m) | T_u Hermes / Leg1D (eV) |
|---|---|---|
| 2.0% | 3.8 / 5.3 | 57.6 / 54.6 |
| 2.25% | 5.9 / 8.2 (7.1 in the 11-12 run) | 54.9 / 51.5 |
| 2.5% | 8.3 / 9.4 | 52.0 / 49.6 |
| 2.75% | 10.3 / 11.2 | 49.3 / 46.6 |
| 4.0% | 15.8 / 15.7 | 38.0 / 35.4 |
- Leg1D's front sits 1-2 m further from the target in mid-range and converges with Hermes at 4%; T_u 2-3 eV low throughout.
- Leg1D's 2.25% point is path-dependent by 1.1 m (8.2 here from a 0.5%-step continuation vs 7.1 before), the same
  continuation stickiness seen in ARC (1.2% from-below lag). Worth a dedicated check: does the steady front depend on
  the continuation path at fixed inputs (true bistability) or only on solver tolerance?

### 2026-11-13 — is argon what holds the ARC fronts? (coupled 8 tubes, fuel-only, from arc8fo_cz0.008_aa)
Argon dropped in one step (CZSTEP=0.008), RELAX 0.5 + Anderson 5, PHYS_DT 2 ms, pump albedo 0.9 below Z=-4.
- c_Ar 0 (arc8fo_drop0_aa, killed after 11 steps / 22 ms; each step took minutes): fronts barely moved (tube 0 84 -> 75.6 m)
  but n_u ran away 1.97 -> 13.9e20 and was still climbing; T_t 0.2 eV everywhere. Without argon, the fronts are held by the
  plasma filling up (hydrogen radiation/CX at ~1e21), not by anything ARC would run at.
- c_Ar 0.4% (arc8fo_drop0.004_aa, 187 steps): tube 0 front 83.4 m, n_u 2.60e20 (up from 1.97) and rising.
Reading: under the fuel-only boundary the particle inventory is free, so it rises to replace the missing argon (DLS: the
front follows sqrt(c) n_u). Argon does hold the front at a fixed density, but "fixed density" has to be imposed the
way a machine does it. -> density feedback (below).
Frozen-neutral single tube at c=0 (full channels, formatBalance): iz 0.28, hyd 0.12, flow 0.16, exchange (CX+rec) 0.52,
target 0: the frozen gas soaks up half the power -- confirms that test was confounded.

### 2026-11-13 — density feedback (StoneLab arc-neutrals NU_TARGET; PI on ln pumping probability)
The fuel-only floor fuels when n_u < n_sep; a PI controller on the pump albedo removes excess (NU_KP, NU_KI, anti-windup,
pump probability clamped 1e-3..0.9). Smoke test from arc8fo_cz0.012_aaup (Kp 1, Ki 10/s, 30 steps): pumping prob
0.10 -> 0.23, pumped 4.5 -> 5.8e21/s, n_u 1.676 -> 1.672: correct direction, but the inventory responds on ~1 s time
scales because the divertor-volume neutral density (and so the pump throughput) is low (the open 0.05 Pa issue).
Launched arc8fb_cz{0.008,0.012,0.016}: NU_TARGET 1.0, Kp 2, Ki 50/s, 1000 steps (2 s).

### 2026-11-13 — Leg1D path dependence on the Hermes tube (up 0->4% then down to 1.5%)
up: 2.0% 5.30 m, 4.0% 15.75; down: 3.0% 13.22 (up-only run: 12.36), 2.5% 9.50 (9.40), 2.25% 7.17 (8.24 / 7.1), 2.0% 5.52,
1.75% 1.57, 1.5% re-attached (T_t 1.81). Up/down differences are 0.2-1 m with no consistent sign: grid/continuation
noise (~3-4% in c_z on the steep part, as front.test.ts documents), not hysteresis. No bistability on the uniform tube.

### 2026-11-13 night — baffle/pump tooling without CFS geometry (StoneLab 9aaebf9)
Papers have no ARC baffle/pump geometry; Verhaegh 2025 design rules: baffle upstream of the intended front, and tight
enough to stop neutral escape to the main SOL/core. Built:
- NeutralGrid2D `obstacles` (solid structures); src/neutrals/divertor-geometry.ts (baffle plates, pump boxes, JSON);
  arc-neutrals GEOM=file.json; checks each plate removes cells.
- Metrics printed + in the run JSON: neutral trapping (tube ionisation below the X-point / all), core leakage
  (2-D neutrals ionised inside psiN<1 above the X-point), pumped flux, pump-region pressure; DUMP_N=1 writes the field,
  wall, tubes; scripts/exhaust/plot-divertor.py renders it; make-baffle.py makes plates (side pfr|sol, fraction f
  along the slot wall from the X-point end, gap to the separatrix tube); geom/geomrun.sh = frozen-plasma neutral
  solve (ITER=0, ~1 s each).
V3A slot: separatrix ~0.2-0.27 m from both walls; slot opens to the main chamber at the X-point.
Frozen-plasma screen (plasma from arc8fo_cz0.008_aa, floor pump 0.9):
- No baffle: core leakage 2.6e22/s = 0.93 x pumped; pump-region gas 1.4 Pa (3 eV atoms).
- PFR-side plate is what matters; SOL-side plate barely changes anything (0.89-0.93).
  Both plates at f=0.05: gap 2 cm 0.33, 5 cm 0.62, 10 cm 0.76. Further down the leg is worse (f=0.7, 2 cm: 0.58).
- With that baffle, pump place/strength (floor, side wall, target corner, PFR wall; albedo 0.99/0.9/0.5) changes
  pumped flux 3e21..9e22/s and pump pressure 0.8..1.8 Pa, but core leakage is pinned at 9.3e21/s: the residual
  leak comes from sources above the baffle. Trapping reads 95.7% in every case because the plasma is frozen;
  it needs coupled runs (arc8fb_cz0.012_baf running: 1.2%, both plates f=0.05 gap 2 cm, feedback).
Caveat: the 2 cm gap equals one grid cell (RES 0.02).

### 2026-11-13 night — density feedback has no authority: tube particle content is sealed
arc8fb_cz{0.008,0.012,0.016} (Kp 2, Ki 50): the pump saturated at 90% pumping probability within ~20 steps; over
~0.5 s n_u stayed 1.96 / 1.74 / 1.56 (no trend) while pumped flux fell 9.9e21 -> 5.9e21/rad. Killed.
Why: the pumped particles are resupplied by the outer tubes' fuel-only floors (their n_u 0.33-0.9 < n_sep), while
tube 0's content is sealed: the tube keeps its own (opaque) recycling layer, and there is no cross-field plasma
transport between tubes. So each tube's n_u is a history variable; this is also the source of the
"non-unique" 1.2% fronts. Physics check: a net inward flux at the separatrix is impossible in steady state (the core
has no particle sink), so the stagnation/fuel-only boundary is right and the two-sided pin wrong; what's missing is
outward radial transport through the SOL to the wall, which is what lets a pump set n_sep (cf. Kallenbach's
n_sep-p0 scaling).
Built RadialExchange (src/edge/radial-exchange.ts): D_perp diffusion between neighbouring tubes,
S_i = D (n_j - n_i)/(|d_j-d_i| w_i f(s)^2) with poloidal flux expansion f, outer tube to a far-SOL reservoir, 3T energy
and m v momentum carried upwind, neighbour states lagged per sub-iteration; pairwise conservation test to 1e-9.
arc-neutrals XPERP=D. Rates at D=1e-3: tube 0-1 ~1e4/s, outer tube to far SOL ~4e2/s (vs parallel ~5e2/s).
Smoke tests at D=1e-3, 1e-2 (1.2%, 25 steps) running.

### 2026-11-14: cross-field transport + density feedback (XPERP=1e-2, NU_TARGET=1.0, floor pump, no baffle)
Runs xpfb_cz{0.008,0.012,0.016} (stonelab-runs/exhaust-mol), 1250 steps x 2e-3 s from arc8fo_cz*_aa, no rejections.
(Note: overnight 11-13 the waiters self-matched in pgrep and nothing advanced from 20:42 until morning; killed.)
- Smoke tests (25 steps, 1.2% Ar): D=1e-3 n_u0 1.74->1.64, D=1e-2 1.74->1.43; stable. Without XPERP the baffled
  feedback run (arc8fb_cz0.012_baf, geom s_both_0.05_0.02) saturated the pump (prob 0.9) at n_u0 1.78:
  trapping 98.4%, core leakage 0.07x pumped -- pump cannot reach the separatrix without cross-field transport.
- With XPERP=1e-2 the pump still saturates (gain 9, prob 0.9) at all three c_Ar; n_u0 plateaus ABOVE target:

  | c_Ar | n_u0 (1e20) | front t0 (5 eV, m from mp) | trapping | core leak / pumped | pumped /s | far-SOL loss / outer input |
  |------|-------------|---------------------------|----------|--------------------|-----------|----------------------------|
  | 0.8% | 1.55 | 82.0 | 94.2% | 0.39 | 5.4e22 | 1.26 |
  | 1.2% | 1.38 | 86.3 | 89.7% | 0.57 | 4.1e22 | 1.04 |
  | 1.6% | 1.29 | 90.1 | 84.7% | 0.66 | 3.9e22 | 0.85 |

  Tube-0 balance (1.2%): impurity 0.68, ext (radial exchange) -0.15, CX/recomb -0.12, resid 0.000.
  Fronts (tube 0) move 82->90 m from the midplane as c_Ar rises; X-points on tube 0 are 156.6 m and 23.1 m (parallel) above the target. n_sep target 1.0 not reached.
- Reading: open-floor geometry leaks 0.4-0.7x pumped flux back to the core region; that refuelling sets the floor n_u.
- Caveat: outer tube loses >1x its upstream input to the far SOL (fed by neighbours); D_perp=1e-2 is a model choice, not fitted.
- Next (launched): same + GEOM s_both_0.05_0.02 baffles (xpbf_cz*), resumed from xpfb_cz*.json.

### 2026-11-14 — Hermes-3 ramp_cz3.00 finished (00:53, no abort; energy-closure lower bound 0.91)
| c_Ar | front Hermes / Leg1D (m) | T_u Hermes / Leg1D (eV) |
|---|---|---|
| 3.0% | 12.0 / 12.4 | 46.8 / 44.4 |
Gap continues to close with argon (2.0%: 1.5 m, 2.75%: 0.9 m, 3.0%: 0.4 m, 4.0%: 0.1 m); T_u still 2-3 eV low in Leg1D.
Hermes-3 argon ramp complete (2.0-4.0%).

### 2026-11-14 midday — baffle + cross-field transport runs (xpbf_cz*) ~60% through
At it ~2900: n_u0 1.52 / 1.38 / 1.25 (0.8/1.2/1.6% Ar), essentially unchanged from the no-baffle xpfb runs (1.55/1.38/1.29);
pumped flux fell to 0.6-1.0e22/s (from 3.9-5.4e22) -- the plates shield the floor pump as well as the core. No rejections.

### 2026-11-14 afternoon — baffle + cross-field transport (xpbf_cz*, GEOM s_both_0.05_0.02, XPERP=1e-2, NU_TARGET=1.0): finished
| c_Ar | n_u0 | front t0 (m from mp) | trapping | core leak / pumped | pumped (end) |
|---|---|---|---|---|---|
| 0.8% | 1.52 | 78.1 | 97.5% | 0.07 | 6.3e22 |
| 1.2% | 1.36 | 84.3 | 97.0% | 0.07 | 5.5e22 |
| 1.6% | 1.25 | 83.8 | 92.7% | 0.18 | 4.4e22 |
Baffles cut core leakage 3-8x vs the open floor, yet n_u0 moved <3%; pump saturated (gain 9) throughout.
(Correction to the midday note: the per-iteration "pumped" column is not the end-of-run metric; end-of-run pumped flux
did not fall with the baffle.)
=> Core leakage is not what holds n_u. Diagnosis: arc-sol.ts gives EVERY tube nUpstream = n_sep, so under UPSTREAM=fuel-only
the floor fuels tubes 2-7 (n_u 0.3-0.9 < 1.0) continuously, and XPERP carries that plasma inward to the separatrix.
Also explains the outer tube losing >1x its input to the far SOL. All XPERP runs so far (xp_smoke, xpfb, xpbf) carry
this artefact; their fronts/densities are not CFS-n_sep results.
Fix: CORE_FUEL=sep in arc-neutrals.ts (floor on tube 0 only; outer tubes fed by cross-field transport). Smoke test running.

### 2026-11-14 evening — sepf_cz* (CORE_FUEL=sep, baffle, XPERP=1e-2): finished, but superseded (see below)
n_u0 1.50 / 1.33 / 1.18 at 0.8 / 1.2 / 1.6% Ar, pump saturated (gain 9) in all three; outer tubes radiate 2-4x their own
input (fed across field lines). NOT trusted: the lagged coupling used here does not converge in this regime (next entry).

### 2026-11-14 evening — transport audit: cross-field model rebuilt (StoneLab 18d00e2)
User: focus on the cross-field transport and nail it down. Audit of RadialExchange (all XPERP runs so far):
1. lambda_q imposed: every tube still gets its own Eich-profile q_u, and exchange moves energy on top (double counting).
2. No chi_perp: energy crossed only with particles (3T Gamma).
3. Momentum term carried a stray m_i (Leg1D's variable is n v) -> momentum exchange ~1e-27 x intended, i.e. off.
4. Far boundary n=0 one band width out (too strong a sink; outer tube "loses 2-3x its input").
5. **Lagged tube-by-tube iteration does not converge when exchange >> parallel loss.** nu_x = D/(d w) ~ 1e5 /s for
   sub-mm bands vs c_s/L ~ 1e3 /s: a sweep fixes each tube to its frozen neighbours and the overall level moves only
   ~loss/nu_x per sweep. 3-tube slab (D 0.2, chi 0.5): lagged n_u0 ~2e19 with tube balances 20% open after 150 sweeps;
   coupled answer 6.38e19. Anderson acceleration over the sweep map (tried, kept as RadialIteration) oscillates.
   => xpfb / xpbf / sepf fronts and densities are unconverged as well as artefacted. Do not cite them.
Rebuilt:
- Sol2D (src/edge/sol2d.ts): all tubes on shared faces in a matching coordinate phi (poloidal fraction on traced
  tubes), stacked cell-major and solved as ONE implicit system with Implicit1D (block-tridiagonal along B,
  nTubes x nVars blocks; Jacobian coloured by tube mod 3). Fluxes as Hermes-3 anomalous_diffusion: D grad n carries
  3/2 T_s upwind per species, q_s = -chi_s n grad T_s, momentum v_upwind Gamma; shared side area -> conservative to
  round-off. Far boundary closed or decay length. Shared regrid. Per-tube diagnostics include the exchange.
- Core sources (addCoreSources): power/particles into the separatrix tube over s < its primary X-point pass, exact on
  the grid -> lambda_q, lambda_n become outputs.
- Tests: operator analytics (linear n -> 0, quadratic -> D n'' to 1e-10; chi heat chi n dT/(d w)); Sol2D: D=0 equals
  independent Leg1D (1e-4), coupled 3-tube balances close <1e-4, exchange imbalance <1e-12, decay boundary = D n/lambda.
  3-tube slab solves in 34 implicit steps (4 s).
Benchmarks running:
- Hermes-3 2-D slab (~/Projects/ext/h3work/slab, make_case.py): identity metric (x = radial m, y = parallel m),
  20 x 1 mm columns x 200 cells, L 30 m, sources (5e24 /m2/s, 1e8 W/m2 50/50 e/i) in the first column over s<10 m,
  sheath at s=L, Neumann radial walls, anomalous_D 0.2, chi 0.5 both species, no neutrals/impurities.
  Leg1D side: scripts/exhaust/slab-bench.ts (Sol2D, 20 tubes, two-T, kinetic sheath, kappaZ 2.17).
- ARC lambda_q from chi: scripts/exhaust/arc-transport.ts -- 12 V3A tubes (0.1-5.5 mm), all 60 MW into tube 0 above
  its X-point (s < 74.6 m), n_sep floor on tube 0 only, Leg1D 1-D recycling, no argon. First case D 0.05 chi 0.1.

### 2026-11-14 late — slab benchmark vs Hermes-3; ARC run debugging (StoneLab 584bbc4, 1955b64)
Slab (D 0.2, chi 0.5), Hermes output 6 (still drifting ~3%/output; restart running, run2.log) vs Sol2D 20 tubes:
n_u col0 2.339 vs 2.276 e19; T_e,u ~2%, T_i,u ~1%, Gamma_t 1-3%; T_e,t Hermes ~20% higher (face value vs last
cell centre -- convention, to resolve); lambda_n,u 8.47 vs 8.28 mm; lambda_Te,u 26.0 vs 24.9 mm. Sol2D closes
particles 1.00000, power 0.99996.
ARC (12 V3A tubes, D 0.05 chi 0.1) failures, in order:
1. One-cell fuel-only floor on tube 0 cannot hold n_sep against the ~1e6 /s cross-field drain: n_u0 collapsed to
   0.2e20, T_t 1150 eV. Replaced by distributed core fuelling whose amplitude is a solved constraint
   (Sol2D.densityConstraint, = Hermes upstream_density_feedback solved exactly).
2. Constrained Newton branch was not equilibrated -> dt stalled at 1e-10..1e-9 (3000 steps reached t 4e-6 s;
   numbers from that run are meaningless). Fixed (shared scaled solve): dt ~1e-5 within 100 steps.
3. densityConstraint had the wrong sign (Constraint1D: lambda relaxes as c/tau, c must fall as lambda rises):
   fuelling driven to 1e-90. Also solveSteady declared convergence on a steady state off the constraint. Both fixed,
   tested (two density targets each held to 1e-4, monotone fuel). Full suite 212/212.

### 2026-11-14 night — ARC lambda_q as an OUTPUT of chi_perp (Sol2D, StoneLab 1955b64 + report fix)
12 V3A tubes 0.1-5.5 mm, 60 MW into the separatrix tube above its X-point, n_sep held at 1.000e20 by solved
distributed core fuelling, two-T, 1-D recycling, no seeding, CLOSED far boundary, D = chi/2.
| chi m2/s | lambda_q fit/integral mm | lambda_Tu mm | lambda_q/lambda_Tu | T_u0/T_t0 eV | fuelling /s | targets MW | CX net MW |
| 0.03 | 0.581/0.578 | 1.82 | 0.32 | 600/274 | 1.39e22 | 48.7 | 7.7 |
| 0.05 | 0.732/0.726 | 2.26 | 0.32 | 542/200 | 1.71e22 | 49.4 | 6.3 |
| 0.10 | 1.028/1.025 | 3.22 | 0.32 | 467/123 | 2.05e22 | 49.7 | 5.2 |
All converged (steadiness <6e-7, tube residual <1e-9, power residual 0.00 MW). lambda_q ~ chi^0.48 (diffusive
sqrt(chi L/c_s)); CFS 0.718 mm <-> chi ~0.048 m2/s, ~10x below typical SOLPS fits on present machines (consistent
with drift-set widths at high B_p -- interpretation). lambda_q/lambda_Tu ~ 2/7 Spitzer check holds.
Caveat: closed far wall -> lambda_n 9-15 mm (far tubes stay dense); decay-wall case (FAR=5 mm) running.
Earlier "missing 5 MW" was CX+recombination (otherSources) not printed; report now prints every term.
Hermes slab: restart with 10x output step crashed (NaN density, beuler); relaunched from output 6 at timestep 2e4
nout 50 (run3.log, ~13 min/output).

### 2026-11-14 night — far boundary: closed vs 5 mm decay wall (chi 0.05, D 0.025; StoneLab 5a0bee1+)
First decay attempt froze at t=0: Leg1D admissible caps used the outer tube's NET cross-field heating (negative
with a wall sink) -> T cap ~50 eV. Caps now see received heat only. Report's far-wall MW was 5x high (B/B_pol);
fixed (far = P_in - sum of band external terms; the per-term budget closes to 0.00 MW).
| far | lambda_q fit/int mm | lambda_n mm | lambda_Tu mm | fuelling /s | targets MW | far wall MW | n_u at 5.5 mm |
| closed | 0.732/0.726 | 10.8 | 2.26 | 1.71e22 | 49.4 | 0 | 0.76e20 |
| 5 mm decay | 0.749/0.702 | 5.67 | 2.33 | 2.89e22 | 48.4 | 1.84 | 0.40e20 |
=> lambda_q is insensitive to the far boundary (2-3%); lambda_n and the fuelling needed for n_sep are not (2x, 1.7x).
The decay length itself is a free parameter (no wall geometry yet).

### 2026-11-14 night — resolution check, chi 0.05 D 0.025 closed far side
| grid | lambda_q fit/int mm | lambda_n | lambda_Tu | T_u0/T_t0 eV |
| 12 tubes 120 cells (base) | 0.732/0.726 | 10.8 | 2.26 | 542/200 |
| 12 tubes 200 cells | 0.733/0.729 | 10.7 | 2.27 | 542/203 |
| 18 tubes (0.05-5.5 mm) 120 cells | 0.711/0.597 | 10.1 | 2.20 | 558/226 |
Cells converged (0.1%); tubes ~3% on the fitted lambda_q. The INTEGRAL width is not tube-converged: it divides by
the innermost band's average q, and all core power enters that band, so a thinner tube 0 = sharper peak (-18%).
Quote the fit; fix the integral to use the fit's q0 if needed. Separatrix T_u/T_t move ~3%/13% with tube count.
(Closed-wall runs show "far wall 0.03 MW": 0.05% bookkeeping offset, not chased.)

### 2026-11-15 — detachment + boundary physics on the converged transport model (StoneLab 0529048 + driver fixes)
User: detachment and the boundary physics are what we care about; local CPU + AICR available.
Built (StoneLab 0529048):
- Sol2D `neutrals: true`: tube neutral atoms cross between adjacent tubes IMPLICITLY (same Newton system as the plasma):
  G_n = dn I / (d fbar / D_n + 4/vbar), D_n = (eT_n/m)/(n(<sv>cx+<sv>iz)) harmonic between cells, flux-limited to the
  one-way thermal flux. Leg1D external.neutrals hook + diagnostics (externalNeutrals, closes particleResidual).
  Test: recycling only on tube 0, neighbours fed across field; net/gross exchange < 1e-10, every tube balance < 1e-4.
- TubeNeutralCoupling `implicitNeighbours`: the 2-D neutral grid touches only the fan's two edges (tube 0 inner side,
  outer tube outer side, half v_n/width each); `sideRecycle`: Sol2D.farLoss() (far-boundary plasma loss) recycles into
  the 2-D grid at the wall.
- scripts/exhaust/arc-sol2d.ts: Sol2D (n_sep constraint on core fuelling) + 2-D neutrals (V3A wall, GEOM baffles/pumps),
  core leakage (2-D neutrals ionised at psiN<1 above the X-point) added to the core source so the solved fuelling is
  the EXTERNAL puff/pellet rate; PHYS_DT lockstep; pump-gain controller when the fuelling hits its floor (FUELMIN).
- arc-transport CZS argon continuation with per-tube T_t / 5 eV front prints.
Smoke test (steady-per-iteration mode): infeasible first step -> fuelling to 1e-54, n_u0 3.2, 44 min/iteration.
Fixed: fuelling floor, lockstep (PHYS_DT 2 ms), pump controller.

**Result: first converged ARC solution with cross-field transport + 2-D neutrals + baffles** (s2n_cz0_baf; chi 0.05,
D 0.025, 5 mm far decay, no argon, baffles s_both_0.05_0.02, floor pump albedo 0.9): 112 iterations, 343 s.
Picard residual 1.3e-9, plasma steady 9e-7, per-tube particle residuals ~1e-16, power residual 0.00 MW.
- targets 47.5 MW, CX/rec 7.8, ionisation 2.9, H rad 0.6, far wall 2.0 MW of 60. T_t 210 (sep) ... 2.5 eV (5.5 mm), all attached.
- External fuelling 1.43e22/s; core leakage of recycled neutrals 1.14e22/s; pumped only 7.0e20/s.
- Divertor-volume neutrals 5e16 m^-3 = 0.02 Pa vs CFS 20 Pa: attached fan is opaque (ionises its recycling in place);
  expected to change with detachment -> argon.
Argon (Sol2D only, no 2-D neutrals, from far5 attached): 0.1% converged (targets 45.9 MW, Ar 3.2 MW, lambda_q 0.718).
0.2%: not steady after 3000 steps / 4.2 s plasma time. Power tubes (<=2.6 mm) steady to ~3% jitter; tubes 3.4-5.5 mm
(0.1 MW total) detached, fronts climbing slowly (5.5 mm: 9 -> 18.8 m; 4.4 mm: 3 -> 12.7 m over 4 s). A slow far-SOL
thermal collapse, not a solver blow-up. Relaunched as parallel long marches (STEPS 20000) at 0.2/0.4/0.6/0.8/1.0/1.2/1.6%
from the 0.1% state, plus 0.2% with REGRID 200 (is the jitter regrid noise?): arzL_cz*.
- 13:00 status (~1 s plasma time): Sol2D-only argon marches detach outer -> inner: separatrix tube T_t 101 / 77 / 61 / 12.6 eV at
  0.8 / 1.0 / 1.2 / 1.6% Ar; fronts still drifting. Coupled (2-D neutrals): 1.2% -> every tube T_t <= 2.3 eV at 0.1 s; fan-edge
  neutral exchange 3e22 -> 8-9e23 /s once detached (fan opens), pumped 7e20 -> 2.3e21 /s.
- AICR set up (memory aicr-exhaust-runs); smoke reproduces local. Pilot submitted (jobs 1807079-96): CZ {0.4,0.8,1.2}% x
  GEOM {s_both_0.05_0.02, s_both_0.1_0.1, none} x PUMPALB {0.9, 0.5}, from s2n_cz0_baf, PHYS_DT 2 ms, ITER 6000 (12 s).

### 2026-11-15 evening — AICR detachment pilot: 18/18 converged

Coupled Sol2D + 2-D neutrals (exchange mode, implicit cross-tube neutrals, side recycling, core leak,
lockstep PHYS_DT 2e-3, pump-gain controller), from s2n_cz0_baf. Grid: CZ {0.4, 0.8, 1.2}% Ar ×
GEOM {none, s_both_0.05_0.02, s_both_0.1_0.1} × floor-pump albedo {0.5, 0.9}. Results in
~/Projects/stonelab-runs/exhaust-mol/pilot/. **Failure rate 0/18** (one case took ~600 its to reach the
1e-6 steadiness; all Picard residuals < 4e-8, per-tube particle residuals ~1e-16).

| Ar | sep tube T_t (eV) | tubes < 5 eV (of 12) | sep front (m along B) | fuel (/s) | pumped (/s) |
|---|---|---|---|---|---|
| 0.4% | 90–104 | 6 (≥1.6 mm) | 0 | 8.5–9.8e21 | 1.4–2.9e21 |
| 0.8% | 73–81 (one case 13.5) | 10 | 0 | 5.3–8.0e21 | 1.6–3.6e21 |
| 1.2% | 0.5 | 12 | 58–60 | 2.5–4.4e21 | 2.2–4.2e21 |

- Detachment proceeds outer → inner; the separatrix tube detaches between 0.8 and 1.2% Ar (CFS 0-D: ~0.9%).
- **Fronts at 1.2% sit between the two X-points**: the main X-point is 173 m (sep tube) to 78 m (5.5 mm)
  above the target along B, the secondary X-point is 26.5 m (sep) and drops to ~0 beyond 2.6 mm.
  Fronts are 30–60 m, i.e. above the secondary X-point and at 0.26–0.35 (inner tubes) and up to 0.84 (outer) of the main-X-point distance — the V3A design regime.
- Baffle geometry and pump albedo move T_t by ≤15% and the fronts by ≤ a few m. The one exception is
  0.8% / s_both_0.1_0.1 / albedo 0.9, which is far more detached (T_t0 13.5 eV, 11 tubes < 5 eV)
  than its 5 neighbours: a detachment cliff/bistability. Hysteresis test launched (below).
- Pumped rises 1.5 → 4e21/s with detachment; fuelling drops as more of the core source comes from the
  2-D leak.
- **Pressure diagnostic bug**: the old "divertor-volume neutrals = 0.02–0.24 Pa" was a 2-D-grid average
  over everything below the X-point. In exchange mode the in-fan neutrals live in the 1-D legs, so it
  missed them. The new diagnostics (StoneLab fe2bee2) report in-fan pressure near the target, 2-D
  pump-face pressure and front/X-point. From the converged states, in-fan 3 eV-atom pressure in the
  last metre is 5–140 Pa for attached/partially detached tubes, and the target cell holds
  20–9000 Pa (the 9000 Pa is the high-recycling tube just outside the detached band). Fully detached
  (1.2%): ~5 Pa in the last 5 m. That brackets CFS's ~20 Pa; molecules are still off (atoms only).
  - Caveat: the detached legs' adaptive grid puts a single 7 m cell between the target and the
    front's foot. The cold region is barely resolved.
- Follow-ups on AICR (runs/hyst): up-scan 0.9/1.0/1.1% from 0.8%; down-scan 1.0/0.8/0.6/0.4% from the
  detached 1.2% state (hysteresis).

### 2026-11-15 late — detachment hysteresis (AICR runs/hyst, all 7 converged)

Same setup as the pilot (s_both_0.05_0.02, floor-pump albedo 0.9). Up-scan from the converged 0.8% state, down-scan from the detached 1.2% state:

| Ar | branch | sep T_t (eV) | sep front (m) | tubes < 5 eV | fuel / pumped (/s) |
|---|---|---|---|---|---|
| 0.4% | down | 115 | 0 | 8 | 6.8e21 / 2.2e21 |
| 0.6% | down | 3.3 | 1.4 | 12 (marginal) | 6.8e21 / 3.8e21 |
| 0.8% | up (pilot) | 73 | 0 | 10 | 6.3e21 / 1.9e21 |
| 0.8% | down | 1.2 | 16.7 | 12 | 2.0e22 / 2.0e22 |
| 0.9% | up | 0.6 | 41 | 12 | 4.0e21 / 3.8e21 |
| 1.0% | up | 0.6 | 47.5 | 12 | 5.8e21 / 5.5e21 |
| 1.0% | down | 1.0 | 28 | 12 | 2.3e22 / 2.2e22 |
| 1.1% | up | 0.6 | 49 | 12 | 6.0e21 / 5.7e21 |

- **The separatrix detaches between 0.8 and 0.9% Ar on the way up**, matching CFS's 0-D ~0.9% estimate.
- **Hysteresis window ≈ 0.6–0.8% Ar.** Down from detached, 0.8% stays fully detached (1.2 eV versus 73 eV
  on the up branch). 0.6% is marginal (2–3 eV, fronts at the target). It re-attaches by 0.4% (115 eV;
  the outer 8 tubes stay detached, versus 6 on the up branch). Both branches are converged steady states
  of the same equations (Picard resid ~1e-9, Sol2D steady), so the model is genuinely bistable: the
  radiation-front bifurcation known from seeded-detachment experiments.
- The down-branch states run at about 4× higher particle throughput (fuel ≈ pumped ≈ 2e22/s), and their fronts sit lower for the same Ar.
- **Outer tubes (≥4.4 mm) put the front at/above the main X-point** (front/X 0.9–1.18) on the detached
  branch at 0.8–1.1%. This is an X-point-radiator/MARFE-like regime for the far SOL that a design would need to watch.
- Surrogate implication: the state is not a function of the inputs alone. The sweep must record its
  continuation path, or the surrogate must predict both branches (or the bistable band), plus a
  "which branch" label.

### 2026-11-15 night — BUG: neutral inputs did not follow plasma regrids (StoneLab 77383c1); pilot rerun

- `Sol2D.regrid()` (regridEvery 50 inside each solve) moved every tube's cells but never told
  `TubeNeutralCoupling`. The exchange backgrounds stayed on the old cell indices, and the tube→grid cell
  map (`cellOf`) was never recomputed. Every coupled run regridded during its early iterations (long
  solves while fronts moved), so from then on the tube neutrals were deposited into the 2-D grid at stale
  positions. Fix: `Sol2D.onRegrid` hook → `TubeNeutralCoupling.tubesRegridded(sOld)`, which interpolates
  backgrounds, pins, molecules and Anderson history, then remaps.
- Restart bugs found on the way:
  - The json's `coreParticles` (= fuel + core leak) was read back as fuel, so restarts double-counted
    the leak (n_u0 1.07–1.15 in iteration 1).
  - The exchange backgrounds were not saved, so restarts went cold. A cold 2-D neutral restart knocked
    5 of 6 attached 0.8% cases onto the detached branch.
  - Now the backgrounds, fuelArea and leakAmp are saved and restored, the first iteration is warm,
    and pumpGain is restored.
- Check: converged 0.8% state → restart r3 (fixed code, from a stale-map state) moved pumped 1.49 → 1.60e22
  and T_t by < 0.1 eV. A second restart r4 resumes at residual 4.5e-9 with identical numbers (exact).
- **The pilot/hysteresis numbers above were computed with the stale map.** The effect on the one checked
  case is ~10% in particle throughput and negligible in T_t and fronts, but all 25 cases are being rerun
  on AICR (runs/pilot2, runs/hyst2; hysteresis jobs chained afterok on their pilot starts) before the
  numbers are used.
- The rediag/ restarts from old pilot jsons are void (cold restarts).

### 2026-11-15 night — AUDIT (user: "audit everything ... check all the obvious things")

Method: three independent code reviews (Leg1D + atomic rates; Sol2D cross-field; 2-D neutrals + arc-sol2d driver),
each given the code and not our conclusions, plus a literature pass for ARC numbers, plus my own reruns. Probes in
the session scratchpad (audit-sol2d/, audit-neutrals/, audit-lit/refs.md).

**Post-fix pilot2/hyst2 (regrid bug fixed, 77383c1) changed the picture** (21/25 done; 4 down-branch jobs died at
launch because AICR scratch purge deleted node/bin/node — reinstalled + touched, resubmitted):
| Ar | sep T_t no baffle (eV) | sep T_t s_both_0.05_0.02 | sep T_t s_both_0.1_0.1 | tubes <5 eV |
| 0.4% | 99–104 | 90–95 | 97–103 | 6 |
| 0.8% | 74–79 | 63–71 | 69–77 | 8 |
| 1.2% | 24–30 (attached) | 0.5–0.7 (detached, front 30–34 m) | 8.3 / 0.6 | 10–12 |
Up-scan (0.05_0.02): 0.9% 54 eV, 1.0% 1.0 eV. Old (stale-map) 1.2% was "all detached, fronts 58–60 m" in every
geometry; post-fix the no-baffle 1.2% case stays attached. So the stale map mattered for detachment, not just 10%.

**But the 0.05_0.02 geometry is unphysical (CONFIRMED):** make-baffle.py measured the plate gap to tube 0 only, so
the far-SOL plate cuts tubes 6–11 (1.6–5.5 mm) 62–85 m above the target; the plasma streamed through solid metal
and the coupling silently snapped the 8–27 tube cells inside it to open cells. s_both_0.1_0.1 is clear. All
detached-branch results (pilot2 0.05_0.02 1.2%, hyst/hyst2, restart r1–r4) are in that geometry -> VOID.
Fixed: make-baffle measures the sol plate to the OUTERMOST tube (base12.json from new scripts/exhaust/fan-envelope.ts)
and refuses plates that cut any tube; arc-sol2d throws if any tube path enters a baffle. Corrected tight geometry
f_both_0.05_0.02 (far-SOL wall-to-fan 0.13 m, old plate reached ~7 cm into the fan).

**Neutral projection was never on in the coupled ARC runs (CONFIRMED).** Leg1D's (B/B_pol)^2 neutralDiffusionFactor
(added 2026-11-12, logged then as "a first-order effect": 75 vs 15 eV at 1.2% Ar) was not passed by arc-transport or
arc-sol2d, so in-fan neutrals diffused along B 1e2–1e4x too slowly in the leg. Now on by default (PROJ=1).

Other confirmed defects, fixed in StoneLab (uncommitted at time of writing):
- Target/side recycling R = 0.99 was an unreported sink: (1-R) x target flux = 43–81% of the external fuelling in
  attached states (0–15% detached). External fuelling comparisons across branches were confounded. Now RECYC=1
  default (pump is the only exhaust, SOLPS convention) and the driver prints/saves the full particle balance.
  Recomputed balance of every converged pilot2 json closes to +0.3..0.95%; the residual is Sol2D's equal-binormal
  assumption (2πR B_p/B varies 0.3% across the fan) — not yet fixed.
- Sol2D matching coordinate phi (single poloidal normalisation) paired cells 0.5–9.6 m apart along B near the
  X-point and in the leg (tubes' OMP->target poloidal lengths differ ~10%). Now piecewise: shared phi at each tube's
  primary X-point pass (PHIX=1).
- Sol2D shared regrid equidistributed a per-unit-s monitor over phi, giving X-point/leg fronts ~B_pol/B too few
  cells (tube 0's X-point cell was 23.8 m long). Now converted to per-unit-phi.
- Far decay boundary used the cell-centre density; now the band edge (x exp(-w/2λ), ~25% less far loss at w 1.1 mm).
- Restarts silently dropped GEOM/PUMPALB/PUMPZ (pa0.5 restart -> pa0.9, no baffles); now inherited. ckpt env fixed.
- Driver gained CELLS (refine the start state x k, conservative) and REGRID knobs for sensitivity checks.
Open (decisions/not fixed): PFR side of tube 0 closed (no PFR spreading); far-boundary plasma loss recycled as 3 eV
atoms at the separatrix-adjacent 2-D cell -> ~2/3 of the core leak (leak ~ external fuel, so fuelling is
underestimated); no molecules in exchange mode; H rate table clamps n_e at 2e21 (target cells reach 2–7e21:
three-body recombination underestimated up to ~3x); wall BC (1-a) n v/4 vs Marshak; single temperature (twoT false
in every coupled run); residual normalisation diluted by interior tubes (actual per-tube residuals fine).

**Literature (audit-lit/refs.md).** Key: Eich, Body et al., "Power and particle exhaust for the ARC fusion power
plant", J. Plasma Phys. 92 (2026) E66 (extended Lengyel; P_sep 120 MW, 0.5 per outer divertor; λq 0.72 mm with
broadening): Ar onset 0.9% at 12 MA (p_div 21 Pa), 0.65% at 11 MA, 0.32% at 10 MA. **p_div there is a D2
pressure inferred from the peak target-normal ion flux** (Γ⊥/1.52e23 at 300 K, or /8.8e22 at their ~900 K) — not
comparable with our 3 eV atom pressures. Driver now prints that definition. No published SOLPS of ARC exists yet.
Hysteresis: Krasheninnikov/Kukushkin/Pshenov 2017 report impurity radiation alone does NOT bifurcate in 2-D SOLPS;
UEDGE fixed-fraction runs (Wigram 2019 old ARC, Ballinger 2021 SPARC) do show bistability. Treat our seeding
hysteresis as a model feature to be tested, not validated physics.

### 2026-11-15 night — AUDIT part 2 (Leg1D, sheath resolution, fixes; StoneLab 18140b2, then leg1d/coupling commits up to 1647a1a)

**Leg1D target boundary is grid-dependent (CONFIRMED, HIGH).** The recycling/ionisation layer (1–5 mm) sits inside one
cell under the 2 cm monitor floor; the ghost-cell Rusanov momentum flux is then inconsistent with Γ (last cell
M ≈ 0.3, total pressure 30% above upstream although all momentum sources are sinks). 120 m test leg, 1 GW/m²,
n_u 3e19 (solveAdaptive; ml = monitorLength floor):
| scheme | ml / N | T_t eV | n_t | Γ_t | M_last | converged |
| ghost (default) | 0.02 / 80 | 88 | 9.2e19 | 8.5e24 | 0.30 | yes |
| ghost | 0.02 / 320 | 170 | 3.2e19 | 4.1e24 | 0.52 | yes |
| ghost | 0.005 / 240 | 215 | 2.1e19 | 3.0e24 | 0.70 | no (budget) |
| ghost | 0.0005 / 320 | 245 | 1.6e19 | — | 0.89 | no |
| consistent (Hermes-style face extrapolation) | 0.02 / 80 | 223 | 2.6e19 | 3.8e24 | **-0.29** | yes |
| consistent | 0.02 / 320 | 265 | 1.9e19 | 3.0e24 | 0.09 | no |
| consistent | 0.005 / 240 | 265 | 1.8e19 | 2.9e24 | 0.21 | no |
Onset case (Hermes bench tube, 1.2% Ar): T_t 6.1 eV (default) vs 11.5 eV (ml 2 mm). This likely explains much of the
logged attached-regime gap vs Hermes-3 (Leg1D T_t low, n_t high, detaches early) and biases our detachment
threshold toward LOW Ar. The "consistent" BC is kept as LEG_SHEATH=consistent (experimental: flow reverses in the
last cell on coarse grids; 4 Leg1D unit tests fail with it). Default stays ghost; ARC needs a finer target grid
(arc-sol2d MONLEN). ARC grid study submitted (runs/audit2 g_*: CELLS 120/240/360 x MONLEN 0.02/0.005/0.001, plus
REGRID 25 and PHYS_DT 1e-3 controls, all 0.8% Ar no baffle).
Also fixed: recombination energy no longer clamped at 0 (3-body heating below ~1 eV at ≥1e20; Hermes does not clamp);
CX rate at T_i (two-T); diagnostics use the same face values as the solver. Open: T_n,eff = min(3 eV, T_i)
(no neutral energy equation; zero CX energy exchange in the detached region); ADAS CCD 35–50% below AMJUEL 3.1.8
(swap: T_t +8%, fronts <1%); D table clamps T ≥ 0.2 eV, n ≤ 2e21 (detached ARC targets reach both); κ not linked to
Z_eff (−8% T_u at 1.5% Ar); γ convention (2.5 vs Hermes 3.5 incl. kinetic) — T_t ∝ γ^-2 at onset.

**Hermes-3 2-D slab code-to-code (finished, 13 outputs, last drift 1.6e-3/output):** Sol2D 20 tubes vs Hermes
n_u 3–6% low, T_e,u/T_i,u within 2%, n_t within 0.3%, Γ_t within 3%, decay lengths n_u 8.28 vs 8.53 mm, T_e,u 24.9 vs
25.8 mm, Γ_t 37.8 vs 33.5 mm; T_e,t 8.9 vs 10.9 eV (Hermes reports the sheath face; same face/cell issue as above).
=> the cross-field transport operator is confirmed against Hermes-3; the remaining gap is the target boundary.

**Sol2D audit, "checked and correct":** side area/distance metric vs exact R² B_p dl/dψ; flux forms vs Hermes
anomalous_diffusion; conservation (probe); core-source normalisation exact incl. after regrid; density constraint sign;
coloured Jacobian = dense FD Jacobian bit for bit. **2-D neutrals:** FV operator, D = (T/m)/(n(σv_cx+σv_iz)) consistent
across Leg1D/Sol2D/2-D; exchange coupling conservative to 2e-6; fixed point = coupled solution; core-leak region and
units; restarts exact.

**Far-SOL recycling now re-enters at the wall** (coupling sideRecycleAt "wall", default): wall cells 7–8 cm outward of
the outer tube, none inside the separatrix. The core leak did NOT fall (8.6 -> 10.3e21/s in a one-iteration check):
the 2-D field has no ionisation outside the 5.5 mm fan except the core, so main-chamber wall neutrals reach the core
unscreened. Missing far-SOL screening = open model gap; the core leak (~external fuelling) is uncertain by ~x3, which
mainly affects the external-fuelling numbers, not the target state (n_sep is constrained).

**p_div comparison with CFS:** the driver now prints CFS's definition (Γ∥,t sin 2.5° / 8.8e22 at 900 K). Note our
coarse V3A wall gives field-line incidence of only 0.1–0.5°, far more grazing than CFS's assumed 2.5° — to check.

**Neutral projection runtime:** first coupled iteration 99 plasma steps vs 35 without; workable.

Status: all prior ARC detachment numbers (pilot, pilot2, hyst, hyst2) predate these fixes and are superseded. Fresh
baselines (cz 0, three geometries incl. corrected tight baffle f_both_0.05_0.02) running in runs/audit2.

### 2026-11-15 late night — AUDIT part 3: ARC grid convergence, controller confound, throughput (runs/audit2)

All on the fixed code (StoneLab 1647a1a), 0.8% Ar, no baffle, floor pump a=0.9, from pilot2 p_cz0.008_none_pa0.9.
| case | sep T_t | tube 0.3/0.5/0.7 mm T_t | fronts 1.6–5.5 mm (m) | pump gain | CFS-def p_div 900 K | its |
| CELLS 120, MONLEN 2 cm | 70 | 62 / 47 / 11 | 14–42 | 1.0 | 44 Pa | 167 |
| 240, 2 cm | 171 | 150 / 107 / 15 | 17–46 | 2.9 | 34 | 229 |
| 240, 5 mm | 220 | 191 / 137 / 13 | 16–46 | 1.0 | 33 | 185 |
| 240, 1 mm | 242 | 208 / 156 / 49 | 16–46 | 2.3 | 17 | 216 |
| 360, 1 mm (it 14, unconverged) | ~294 | 258 / 213 / 142 | 13–44 | 1.0 | — | — |
| 120, 2 cm, REGRID 25 | 71 | 63 / 41 / 3.6 | 16–44 | 2.3 | 43 | 522 |
| 120, 2 cm, PHYS_DT 1e-3 | 52 | 32 / 3.0 / 1.0 | 21–47 | 1.0 | 53 | 147 |
- **NOT grid-converged at the separatrix target**: 70 -> 171 -> 220 -> 242 -> (~294) eV. Detached outer-tube fronts ARE
  converged (±3 m). The attached/detached status of the 0.5–0.7 mm tubes, i.e. where the separatrix detachment
  threshold sits, is not. Every earlier threshold (incl. "0.8–0.9% like CFS") was at CELLS 120 / 2 cm => biased low.
- **Path dependence**: PHYS_DT 1e-3 vs 2e-3 (same start, both converged to 1e-9) give different states (tube 0.5 mm:
  3.0 vs 47 eV). Multiple steady states / branch selection by the march.
- **Pump-gain controller is a confound**: external fuel sits at FUELMIN (1e21/s) because the core leak (7–15e21/s)
  over-fuels n_sep; the controller then raises the pump gain to 1.0–3.3 depending on the run, i.e. different machines.
- Baselines cz 0 (none / f_both_0.05_0.02 / f_both_0.1_0.1): identical (T_t sep 480 eV, all attached, CFS-def p_div 10.5 Pa
  900 K), baffles irrelevant when attached; pump gain 1.9–3.3. Particle closure fuel vs pumped -2.7..-3.5%: the known
  Sol2D equal-binormal non-conservation, ~5e19/s absolute (≈1e-4 of the target flux), now large relative to a 1e21 fuel.
- Far-SOL screening added (FARSCREEN, default on): ionises 3.8e21/s of wall neutrals beyond 5.5 mm, but the core
  leak only falls 1.0e22 -> 6.9e21: most leak is near-SOL neutrals crossing the separatrix (physical).
- **Throughput is an arbitrary input today, and ~100x below CFS.** With n_sep fixed and fuel pinned at FUELMIN, FUELMIN
  sets throughput (1e21/s) and thereby pump strength and divertor neutral density. CFS JPP 2026 §5: p_div 20 Pa,
  S_pump ~30 m³/s => ~4.8e22 D2/s ≈ 1e23 D/s. Our 2-D pump-face atom pressure 0.04–0.2 Pa (~0.003–0.015 Pa D2-equivalent
  at equal flux) vs 20 Pa. Since p_div is the primary detachment control (Kallenbach), this is first-order.
Running: LEG_SHEATH=consistent at 120/2cm, 240/5mm, 240/1mm (does the Hermes-style BC converge on ARC?); FUELMIN 1e19
(controller off); FUELMIN 1e21/1e22/1e23 with far-SOL screening at 240/5mm (can the floor pump reach CFS throughput?).

### 2026-11-15 late night — AUDIT part 4: sheath BC on ARC, controller off, throughput ceiling (runs/audit2)

Same setup as part 3 (0.8% Ar, no baffle, floor pump a=0.9 below Z -4). Tube depths 0.1 0.3 0.5 0.7 0.9 1.2 1.6 2 2.6 3.4 4.4 5.5 mm.
| case | sheath | sep T_t | 0.3/0.5/0.7/0.9 mm T_t | fronts 1.2–5.5 mm (m) | gain | CFS-def p_div 900 K |
| 120, 2 cm | ghost | 70 | 62 / 47 / 11 / 1.0 | 4.5–42 | 1.0 | 44 |
| 240, 5 mm | ghost | 220 | 191 / 137 / 13 / 0.8 | 7.9–46 | 1.0 | 33 |
| 240, 1 mm | ghost | 242 | 208 / 156 / 49 / 0.9 | 4.6–46 | 2.3 | 17 |
| 360, 1 mm (converged, it 1044) | ghost | 301 | 260 / 208 / 117 / 1.0 | 3.5–46 | 1.6 | — |
| 120, 2 cm | consistent | 346 | 301 / 253 / 185 / 45 | 3.4–43 | 1.0 | 11 |
| 240, 5 mm (it 176, resid 1e-8) | consistent | 324 | 290 / 244 / 172 / 5.2 | 3.1–45 | 1.0 | — |
| 240, 1 mm (it 146, resid 3e-8) | consistent | 343 | 298 / 245 / 159 / 1.9 | 4.1–45 | 2.1 | — |
- **The consistent (Hermes-style limitFree) sheath BC is grid-converged on ARC to ~±4% at the separatrix** (346/324/343)
  while ghost walks 70 -> 220 -> 242 -> 301 upward toward it. Inner 0.3–0.7 mm tubes agree to ±8%. The ghost scheme
  is under-resolving the recycling layer; consistent is the converged limit. Decision: consistent becomes the production BC.
- Remaining grid-sensitive item: the 0.9 mm tube is marginal (45 / 5 / 2 eV) = the detachment boundary itself sits here.
- Target-cell Mach (cell centre, consistent): +0.06..+0.2 attached, no reversal except 0.9 mm tube at 120 cells (-0.16).
  So the test-leg flow reversal reappears only on the coarsest grid. Ghost detached tubes show cell Mach up to 7 at
  0.2 eV (T at the floor; cs tiny) — artifact of the T floor/single-T, flagged, not a flow result.
- **Controller off (FUELMIN 1e19) is bit-identical to FUELMIN 1e21 at 240/5mm** (gain never left 1.0, fuel 1.04e21
  set by n_sep + pump). So "FUELMIN sets throughput" (part 3) is WRONG for that case: at gain 1 throughput = pump
  albedo x pump-face flux. The controller only acted in 240/1mm (2.3), 360/1mm (1.6), consistent 240/1mm (2.1).
  Gain 1 -> 10 moved sep T_t 204 -> 223 eV (≈10%): a modest confound.
- **Throughput ceiling: a fully black floor below Z -4 (gain 10, saturated) pumps only 2.3e21/s.** FUELMIN 1e22 and
  1e23 are bit-identical (both saturated). The floor pump cannot reach CFS's ~1e23/s at any strength.
- **Correction to part 3:** the divertor is NOT 2–3 orders below CFS's pressure. Target-cell atom pressure 10–55 Pa,
  and the CFS-definition flux-inferred p_div is 33 Pa (900 K) at ghost 240/5mm, vs CFS's 21 Pa at detachment onset.
  Only the pump face (0.015–0.05 Pa) is low. The gap is pump placement/conductance: neutrals are ionised or re-recycled
  in the fan before reaching Z < -4. A pump in the private flux region / near the strike point (as in ARC's design) is
  required to make throughput an input; the far floor pump cannot.
- Far-SOL screening at 240/5mm: core leak 7.6e21 -> 5.4e21, sep T_t 220 -> 204 (more recycling in the far SOL).
Next (not launched): switch production to LEG_SHEATH=consistent at 240/5mm; place a PFR/strike-point pump from the CFS
geometry and drive throughput (or S_pump ~30 m³/s) as the input; then rerun the Ar scan + hysteresis.

### 2026-11-16 — Undermind literature sweep (exhaust)
Five Undermind deep searches (workspace "ARC exhaust + CFS blanket"), triaged in exhaust/LIT_UNDERMIND_2026-11-16.md.
The summaries are abstract-level, not full-text reads. Biggest gaps found against our references:
- Umansky 2017/2019 UEDGE X-point-target studies ("passively stable fully detached").
- Lonigro 2026, first MAST-U XPT discharges (possible validation row).
- Kryjak 2026 DLS-Extended.
- Stangeby & Moulton 2020 analytic impurity-leakage model (an enrichment estimate we could implement).
- Park 2024 / Lore 2024 SPARC SOLPS (pumping actuators).
- DIV1D benchmark series (the nearest peer to Leg1D, ~50% vs SOLPS).
- Moscheni 2025, open 32-machine detachment-access database.
- Flanagan 2025 ELM-buffer criterion P_gas >~ 0.67 dW_ELM.
The FLiBe blanket search was blocked by the free-tier limit and is still to run.

### 2026-11-16 — Pump from CFS's published geometry: placement, speed, and the sub-divertor gas (runs/pump, local)

User: "start with what you can infer from what CFS has already published".
Published facts used: V3A wall outline (device_V3A.json, 33 pts; CFS says not final), Eich/Body JPP 2026 §5: p_div ~20 Pa
(flux-inferred D2, T_wall 900 K) and S_pump ~30 m³/s (AUG-like) => 4.8e22 D2/s ≈ 1e23 D/s. No pump location is published
(Hillesheim 2026 overview / ARC V2A SOLEDGE2D abstract searched; nothing on ducts).
- 2-D neutral map (driver now dumps grid2d + tube paths; StoneLab commit "PUMPS"): the fan strikes the tip of the outer
  baffle at (4.94,-3.52). The only open volume in the V3A outline that can host a pump duct is the chamber below the
  strike point, R 4.4-5.3, Z -3.5..-4.09; its floor is where the Z<-4 floor pump already sits => placement was already
  the published-geometry choice. Gas: ~1-3 Pa in the SOL-side channel, 0.05 Pa in the chamber.
- Old pump (albedo 0.9 on 23.9 m² floor) = S_eff ~1e4 m³/s, ~300x CFS's 30 m³/s.
- New option PUMPS (m³/s): 1-a = S/(A vbar/4), controller off. From the converged t_fs_1e21 state:
  | S (m³/s) | pumped (/s) | implied chamber n (m^-3) | sep T_t |
  | 30 | 4.2e18 | 1.4e17 (0.067 Pa @3 eV) | 191 |
  | 300 | 4.1e19 | 1.4e17 | 191 |
  | ~1e4 (old albedo 0.9) | 1.0e21 | 1.0e17 | 204 |
  Pumped scales exactly with S: the chamber density is NOT set by the pump but by how few neutrals escape the fan.
- **Finding: our neutral model fails the empirical Kallenbach link between target flux and sub-divertor pressure.**
  In AUG that relation is calibrated by sub-divertor baratrons (pressure there ≈ flux-inferred value). Ours: flux-inferred
  33 Pa (900 K D2, n_D ~5e21 m^-3) vs chamber 1.4e17 atoms m^-3 => ~4 orders of magnitude in density. With CFS's
  S = 30 m³/s our throughput is 4e18/s vs CFS's ~1e23/s. Pump location and strength cannot fix this.
- Likely cause (open items already listed): recycling is born inside sub-grid tube cells as 3 eV diffusive atoms and is
  re-ionised in the fan; no molecules (exchange mode), no kinetic reflection, no 900 K gas. The chamber only sees what
  diffuses out of the plasma.
Next: give the 2-D neutrals a cold molecular/reflected population launched from the target into the open volume and
check it against the Kallenbach flux-to-pressure relation (AUG/JET data in Kallenbach 2018/2024) before any Ar scan.
2026-11-16 (round 2): four more Undermind searches plus full-text reads. Main points (detail in
exhaust/LIT_UNDERMIND_2026-11-16.md):
- Umansky 2019: the front is held by sidewall power loss between the throat and the front; P_max ∝ L_leg; needs
  full recycling. Check our tubes' sink split.
- Kryjak 2026: broad Ar radiation drives f_R,eff toward 1 (≈1.4 for f_R = 2), so our thin-front DLS on V3A
  overstates the flux-expansion benefit.
- Park 2024: SPARC pump-side pressure is ~1 Pa vs our 0.05 Pa floor pump.
- Senichenkov 2025: SOLPS Ar enrichment 1.4-2.2 on AUG; the definition changes η by 3-10x.
- Lonigro 2026: first MAST-U XPT; fronts only seen upstream of the secondary X-point; no reduced-model validation
  exists yet.
- Moscheni 2025: open 457-entry detachment-onset database (Zenodo 15878965; fetch pending a rate limit).
- Blanket: BABY 1L (ClLiF, not FLiBe) has open OpenMC inputs (TBR 2.45e-3 measured vs 2.08e-3 modelled).

### 2026-11-16 afternoon — Scorecard reruns on current code, both sheath BCs (StoneLab 03f7fa2)
Runs: ~/Projects/stonelab-runs/exhaust-scorecard/sc1116/{consistent,ghost} (run.sh: identical inputs, only LEG_SHEATH
differs). Datasets: tools/build_datasets.py -> sc1116/datasets. Page: https://claude.ai/artifact/HWDdqXZqoJwj9HMx2xQ1sV
(Data type, "Exhaust model scorecard").

**1. Experiments**
- **TCV-X21** (2-D neutrals, MATCH=1), mean d over 8 target observables:
  - ours new sheath 2.00, old 1.99;
  - 2PM 2.25; GRILLIX 2.90; GBS 6.0.
  - Closed tube: new 2.75, old 3.15.
  - Worst observable: reversed q∥, d 3.5.
- **AUG #39520**, c_N at a 2 eV target, n_u 2.5-5.5e19:
  - At 3.3e19: new 4.08%, old 3.95%; extended Lengyel 3.8%; measured 2.0 ± 0.5%.
  - Density exponent -2.2, vs measured -2.77 ± 0.36.
  - f_mom: new 0.62, old 0.81; extended Lengyel fit 0.58.
  - The new sheath stops at T_t 1.78 eV rather than exactly 2 (face vs cell definition).
- **MAST-U** (2-D neutrals, c_C 3%): the sheath change makes no difference.
  - CD: d 0.70.
  - SXD: d 5.1, slope 0.025 vs measured 0.008 m/%.
  - ED: d 5.3, slope 0.030 vs measured 0.008.
  - CD/SXD sensitivity ratio: 0.5 vs measured 3.6. Still the main validation miss.

**2. Code-to-code + runtime**
- **Hermes-3 argon fronts:** within 0.02-0.3 m at 2.75-6% Ar. Near onset ours is 0.45-1 m upstream (2%: 4.25 vs 3.80).
  - Mean |error| 0.42 m, max 0.97 m.
  - Wall time: ours 132 s for 350 points; Hermes about 116 h total for 13 points (single thread, concurrent, upper bound).
- **Hermes-3 slab:**
  - n_u 3-6% low; T_e,u and T_i,u within 2%; n_t within 0.5%; Γ_t within 3%.
  - T_e,t 16% low (9.1 vs 10.9 eV).
  - Wall time: ours 73 s vs Hermes about 2.4 h (two restarts, not fully steady).

**3. Physics** (scorecard-physics.ts, new)
- **Grid**, target T vs cells 50-1600:
  - old sheath: 10 → 42 eV, still rising;
  - new sheath: 48-50 eV flat.
- **Density ramp**, 30 m tube, 50 MW/m², D only: high-recycling growth, then flux rollover. Peak 1.17e25 at n_u 2e20
  (T_t 0.94 eV), falling 28% by 3.4e20. All points converged, residuals ≤1e-7.
- **Conduction integral** (n_u 3e19, L 15/30/60 m): T_u matches (T_t^3.5 + 3.5 q L/κ0)^(2/7) within 0.1-2.2%. The gap
  grows at low T_t (convection).
  - A few sheath-limited q 5e8-1e9 points stop at the step budget (residual 1e-16 but converged=false) and are
    excluded from the plot.
- **Lesson:** the first TPM sweep at n_u 5e18 was sheath-limited (T_t ≈ T_u), so the 2/7 check was meaningless there.
  A stale process from it also overwrote the relaunch's output; use distinct filenames per relaunch.

### 2026-11-16 evening — Working the scorecard failures (runs in ~/Projects/stonelab-runs/exhaust-scorecard/fix-*)
All with LEG_SHEATH=consistent.

**AUG #39520, nitrogen 2x high → two-temperature physics closes most of it.** aug-39520.ts gains TWOT=1 (separate ion energy
equation, kinetic sheath) and FI (ion share of the SOL power).

| run | c_N at 3.3e19 | c_N at 3.9e19 | T_e,u | f_mom |
|---|---|---|---|---|
| single-T | 4.08% | 2.85% | 95 eV | 0.62 |
| FI 0.2 | 2.67% | 1.75% | 90 eV | 0.58 |
| FI 0.3 | 2.47% | 1.57% | 87 eV | 0.58 |
| FI 0.4 | 2.37% | 1.45% | 84 eV | 0.58 |
| FI 0.5 | 2.33% | 1.39% | 80 eV | 0.57 |

- Measured: 2.0 ± 0.5%, f_mom 0.58, T_e,u ~100 eV (assumed in the n_sep inference). Extended Lengyel: 3.8%.
- Consistent with Moulton 2021 (T_e = T_i alone costs ~1.5x in c_z).
- FI is not pinned by this shot. Two-T made TCV-X21 slightly worse in the 11-11 test (2.29 vs 2.20 at FI 0.3), so it is not
  yet a default. Every row must be re-scored two-T. The Hermes rows already ran two-T.
- Neutral escape w = 5 cm: no steady state (c_N runs away). Dropped; AUG has a closed divertor.

**MAST-U Super-X front mobility: no parameter fixes it** (6 variants x 3 shapes; scorer ratio CD/SXD, measured 3.6):

| variant | CD/SXD ratio | SXD d |
|---|---|---|
| base | 0.5 | 5.1 |
| c_C 1% | 0.4 | 2.2 |
| c_C 5% | 0.6 | 8.6 |
| λ_q 3 mm | 0.6 | 4.7 |
| λ_q 8 mm | 0.4 | 6.3 |
| D2 molecules | 0.3 | 8.1 |

- Front definition is not the cause either. Rescoring base on the ionisation-source edge (10% of peak, cf. Verhaegh) or the
  50% radiation marker (cf. IRVB) gives ratio 0.6 both ways (mastu-neutrals.ts now writes frontIzPol and frontRadPol).
- Measured SXD/ED fronts sit 0.25-0.45 m off the target already at f_GW 27% and barely move. Ours start at the target and
  climb 3x faster.
- Structural, not tuning. The leading candidate is Umansky 2019's mechanism: radial power to the baffle sidewall between the
  throat and the front stabilises the front. Our MAST-U rings are independent tubes (neutrals only), so that feedback cannot
  exist. Next: MAST-U rings on Sol2D (cross-field plasma transport + far-side loss), as on ARC.

**Hermes near-onset offset = attached recycling region.**

| Ar | T_t ours / Hermes | n_t ours / Hermes |
|---|---|---|
| 0% | 22.6 / 10.6 eV | 3.4e19 / 8.2e19 |
| 1% | 5.2 / 6.6 eV | |
| 1.5% | 2.1 / 4.0 eV | |

- Our target is hotter and thinner when attached, then cools faster with argon. The neutral model near the target differs.
  This is code-to-code, with no experimental arbiter.

**Slab T_e,t 16% low:** both codes use γ_e = 2 + eφ/T_e and ion γ 2.5 + kinetic (checked hermes-3 sheath_boundary.cxx). Not
a convention mismatch. Open.

## 2026-11-16 — Cold D2 molecules on ARC: first attempt, start-up bug, frozen-plasma result

Runs: ~/Projects/stonelab-runs/exhaust-mol/pump/ (m_S30 FMOL 1, m_S30_f05 FMOL 0.5; START map_tfs.json, PUMPS=30, RESTOL 1e-6).

**First attempt (StoneLab 03f7fa2) killed after 4.25 h at iteration 4/300.** Fuelling read 6-9e22/s (vs ~1e21 without
molecules), the 2-D-returned atom flux fell from 3.9e23 to 1.0e23/s, inner-tube T_t rose 200 -> 370-460 eV, and
iterations took 1-2+ h each. Pumped only ~3e19/s. Logs moved to pump/old/.

**Diagnosis (pump/diag/, plasma frozen with STEPS=1):** the neutral side conserves. After 4 neutral iterations the
D2 sources (target 9.63e22 + wall recombination 7.96e22 = 1.76e23 D2/s) equal the sinks (destroyed in tubes 1.73e23 +
background 2.9e21 + pumped 2.1e19). The edge out/in gap is nuclei returning as D2 instead of atoms. The fault was
start-up: tube D2 densities start at the 1e8 floor and were relaxed in log space (relax 0.5), so they stayed ~10
decades short and halved the gap per iteration. The wall-recombined source also lags one neutral solve. Each plasma
solve therefore ran recycling-starved. Fixed in StoneLab 23bb13c: prime the tube D2 from the first solve, plus MOLWARM
(default 3) neutral-only iterations before the first plasma solve.

**Physics already visible on the frozen plasma (independent of the bug):** ~98% of the launched D2 is destroyed
inside the flux tubes near the strike points. Pump-face D2 is 7.8e17 m^-3, so the Kallenbach pump-face flux is
1.1e-2 Pa (900 K equiv.) and the divertor max is 0.21 Pa. The flux-inferred target is 33.8 Pa. Pumped is 2.1e19 D2/s
(4e19 D/s) against CFS ~1e23. Cold molecules raise the chamber gas ~10x over atoms alone (0.05 Pa x 3 eV atoms ->
D2 7.8e17), still ~3 orders short. The plasma still screens the chamber at this (attached inner-tube) state. Fixed
runs relaunched; see next entry for the converged numbers.

### 2026-11-16 late — Two-T re-score of every row; MAST-U rings on Sol2D

**Two-temperature (TWOT=1, kinetic sheath, ion heat share FI 0.5, consistent sheath) across all rows**
(StoneLab-exhaust: TWOT/FI env added to tcv-neutrals.ts, mastu-neutrals.ts, scorecard-physics.ts; runner
stonelab-runs/exhaust-scorecard/sc1116/run_twot.sh, outputs sc1116/twot_fi0.5/). Stopped by a host memory reap
before the density ramp and the FI 0.3 set ran.

| row | single T | two-T (FI 0.5) | target |
|---|---|---|---|
| AUG c_N at 3.3e19 | 4.08% | 2.33% | 2.0 ± 0.5% |
| AUG c_N exponent vs n_u | -2.2 | -2.95 | -2.77 (Henderson 2021 regression) |
| TCV-X21 mean d | 2.00 | 2.63 | lower is better |
| MAST-U SXD d / CD d | 5.1 / 0.70 | 11.8 / 0.63 | — |
| MAST-U CD/SXD ratio | 0.5 | 0.1 | 3.6 |
| grid T_t (50-1600 cells) | 48-50 eV flat | 22-25 eV flat | converged |

- Two-T fixes AUG (level and density exponent) but worsens TCV (density and jsat d up on both fields) and makes
  MAST-U Super-X fronts ~6x more mobile. Not adopted as the default. The single-T rows are not "right" either;
  the two models fail on different machines. Open question: is the two-T loss on TCV/MAST-U from the ion heat
  share (FI unconstrained) or from upstream T_i (MATCH pins T_e only)?

**MAST-U rings on Sol2D** (scripts/exhaust/mastu-sol2d.ts, outputs stonelab-runs/exhaust-scorecard/fix-mastu-sol2d/):
same rings 21-27, c_C 3%, 2-D neutrals and density scan as mastu-neutrals; rings matched on poloidal distance
normalised at the X-point; far-side loss recycles at the wall.
- A/B: D=0 chi=0 FAR=closed reproduces mastu-neutrals CD point for point.
- Far-side loss is only 11-15 kW/m. ED was not rerun (scorer uses the single-T ED, so the ratio is valid, ED d is not).

| D / chi (m^2/s), far decay | CD/SXD ratio | SXD d | CD d |
|---|---|---|---|
| independent rings | 0.5 | 5.1 | 0.70 |
| 0.3 / 1, 5 mm | 0.6 | 6.0 | 0.57 |
| 1 / 3, 5 mm | 0.5 | 8.0 | 0.60 |
| 1 / 3, 2 mm | 0.4 | 7.7 | 0.76 |

- Diffusive cross-field transport and a far decay do not stabilise the SXD front; SXD gets slightly worse. Umansky's
  mechanism as plain diffusion into a decay-length boundary is ruled out here. What is still missing vs Umansky:
  a wall at a finite distance in the leg (the baffle sidewall as an actual sink with its own sheath), rather than an
  exponential decay at the outer ring. Closed-far-side SXD case was killed (CD done) — rerun when memory allows.

## 2026-11-16 night — Why two-T "lost" on TCV and MAST-U; two-T (FI 0.3) becomes the scorecard default

User call: keep two-T (higher fidelity) and find what in TCV/MAST-U works against it. Both losses were harness artifacts, not two-T physics.

**MAST-U: scorer bug + scan too narrow.** `mastu_score.py front_at` returned 0 (front at target) for every density below the scan's first point, even when the curve was already detached there (SXD front 24 cm single-T, 56 cm two-T at 8e18). Two-T detaches ~30% lower in n_u (hot ion channel raises upstream pressure at fixed n_u), so its calibration put 13/21 SXD points below the scan start, all scored as 0 against measured 0.34-0.42 m → the "SXD d 11.8, ratio 0.1" in the earlier entry was this artifact. Fix: below n[0] return nan unless the curve is attached at n[0]. Also the scan now starts at 4e18 with factor 1.08 (mastu-neutrals/mastu-sol2d defaults).

| MAST-U (fixed scorer) | SXD d | ED d | CD d | CD/SXD ratio (exp 3.6) |
|---|---|---|---|---|
| single-T (old scan, 20/21 SXD pts) | 4.79 | 5.29 | 0.70 | 0.5 |
| two-T FI 0.5, scan from 4e18 (all pts) | 4.81 | 4.37 | 0.69 | 0.6 |

**TCV: T_e-only power calibration.** MATCH (and the closed tcv-x21 fit) choose q so upstream T_e matches FHRP. With FI of the power in the poorly conducting ion channel, hitting T_e needs ~1/(1-FI) the power: q_sep 2.35 → 3.90 MW/m2 at FI 0.5 → target q_par 1.45x IR, jsat 1.28x. TCV-X21 has no T_i, so FI is unconstrained by the data. Second effect: LP "density" is inferred from jsat with T_i = T_e; two-T true target n is higher at equal flux (cold target ions, lower c_s). Scored with a probe-style synthetic density n = jsat/(e sqrt(2 T_e/m_i)) (identical to n_t for single-T):

| TCV mean d (8 obs, synthetic LP density) | |
|---|---|
| single-T | 2.00 |
| two-T FI 0.5 | 2.69 |
| two-T FI 0.3 | 2.32 |
| two-T FI 0.1 | 2.32 (density/jsat best; q_par low, T_t worse) |
| GRILLIX / GBS | 2.90 / 6.01 |

Target T_e is 1.34-1.46x measured in EVERY variant incl. single-T: a shared bias, the main remaining TCV error. FI trades jsat/density against q_par; the remaining gap to single-T is that trade, not a two-T defect.

**AUG robustness:** FI 0.3 gives c_N 2.47% at 3.3e19 (meas 2.0±0.5) and exponent -2.72 (regression -2.77); FI 0.5 gave 2.33% / -2.95. The AUG fix is two-T itself, not the FI choice.

**Decision:** scorecard scripts (aug-39520, mastu-neutrals, mastu-sol2d, scorecard-physics, tcv-x21, tcv-neutrals) now default to two-T, kinetic sheath, FI 0.3; TWOT=0 gives single-T. Leg1D's library default is unchanged (other sessions' ARC runs use it). Runs: sc1116/twot_fix (diagnosis), sc1116/twot_default (MAST-U + physics at the new default). TCV synthetic-density scoring is done ad hoc in the scratchpad; scorer not yet changed.

**Default run (two-T, FI 0.3; sc1116/twot_default):**
- MAST-U (scan 4e18 ×1.08): SXD d 4.83 (21/21), ED 4.39 (19/19), CD 0.72, CD/SXD ratio 0.6 (exp 3.6). Same as single-T on SXD/CD, better on ED (5.29); ratio unchanged → still needs the baffle-sidewall mechanism.
- Physics: TPM slope 0.271/0.274/0.276 at L = 15/30/60 m (expect 2/7 = 0.286). Grid T_t 30.2-32.6 eV over 50-1600 cells (±4%, all converged). Density ramp monotone, flux rollover at ~2e20. Unconverged TPM points: 5 at q ≥ 5e8 (single-T: 4; the extra one is L 30 m, q 5e8).
- TCV scorer: LP density is now a synthetic probe density jsat/(e c_s(T_e, T_i=T_e)) for every model (single-T mean d unchanged at 2.00; two-T FI 0.3 = 2.32).

| Row, two-T FI 0.3 default vs single-T | single-T | two-T default |
|---|---|---|
| AUG c_N @3.3e19 (2.0±0.5%) | 4.08% | 2.47% |
| AUG exponent (−2.77) | −2.2 | −2.72 |
| TCV mean d (GRILLIX 2.90) | 2.00 | 2.32 |
| MAST-U SXD / ED / CD d | 4.79 / 5.29 / 0.70 | 4.83 / 4.39 / 0.72 |
| MAST-U CD/SXD ratio (3.6) | 0.5 | 0.6 |

### 2026-11-17 — molecule runs after the start-up fix: not converging

After 18 h (~1 h per outer iteration, vs ~20 s without molecules):

- **m_S30 (FMOL 1)** reached it 18, then broke. From it 16, n_u0 sat at 0.623 and T_t was frozen at 1019/876/… eV on the inner tubes. Sol2D stopped after 14 steps with its residual growing (6.4e3 → 2.5e4). The plasma no longer updates. Killed (PID 912387).
- **m_S30_f05 (FMOL 0.5)** reached it 6 and is still running, but it swings between states:
  - fuel bang-bangs between the 1e17 floor and 4.6e22/s;
  - inner T_t moves 0.6 ↔ 500 eV;
  - resid hit 19.5 at it 6.
- **Common to every state, attached or detached:** pumped is 1e19–6e19 D/s against CFS's ~1e23 D/s, and edge in/out is ~0.6. That gap is what returns as D2 to be burnt in the tubes. The molecules make pumping *worse* than atoms-only (~1e21 D/s), because WREC=1 turns every wall atom into D2 that the strike-point plasma destroys before it reaches the floor.
- **Suspected instabilities:**
  - the n_sep fuel controller against a now very stiff recycling loop (core puff vs a ~1e23/s molecular source that lags one solve);
  - Sol2D step-size collapse once n_u0 leaves 1.

## 2026-11-17 — BASELINE (tags `exhaust-baseline-2026-11-17` in StoneLab-exhaust 648da6f and Vega-exhaust)

The scorecard (https://claude.ai/artifact/HWDdqXZqoJwj9HMx2xQ1sV) was rebuilt on the two-T default. Builder: exhaust/scorecard/build_baseline.py, which writes to stonelab-runs/exhaust-scorecard/sc1116/datasets_baseline.
- The page now compares two-T (default) with single-T; the old/new-sheath comparison is gone (the consistent sheath is settled).
- It gains a "0 · Where it stands" status table (the `status` dataset).

| Area | State | Result |
|---|---|---|
| AUG | ok | 2.47% (two-T) vs measured 2.0 ± 0.5% |
| TCV-X21 | ok | mean d 2.32; 2PM 2.25, GRILLIX 2.97 |
| MAST-U Super-X/ED mobility | bad | main validation miss |
| Hermes-3 fronts | ok | 0.4 m mean error, ~2 min vs ~116 CPU-h |
| Physics checks | ok | |
| ARC plasma side | partial | flux-inferred 34 Pa; argon scans need rerunning on the audited model |
| ARC gas/pumping/molecules | bad | ~3 orders short; D2 coupling not converged |

## 2026-11-17 — molecule runs, 5 iterations: lockstep does not fix it

All at S30 start, MOL=1 FMOL=1, pumps 30. Logs in ~/Projects/stonelab-runs/exhaust-mol/pump.

| run | it5 resid | inner tubes T_t (eV) | fuel /s | pumped /s |
|---|---|---|---|---|
| ml_S30_dt1e-3 (lockstep PHYS_DT=1e-3, MOLSCALE) | 1.5 | 2.3 107 303 297 203 | 3.9e20 | 1.9e20 |
| ms_S30_s300 (steady, MOLSCALE, 300 steps) | 0.64 | 2.1 84 309 304 205 | 1.2e20 | 2.1e20 |
| m0_S30_s300 (steady, no rescale) | 0.12 | 11 336 412 384 333 178 | 1.7e21 | 2.2e19 |

- Lockstep makes no difference. Iterations 2-4 flip the inner tubes between detached and attached, with residual ~1-8.
- Every arm drifts the same way: the inner tubes reattach, the fronts pull back toward the target, and the fuel controller swings between 1e17 and 1.7e21.
- The no-rescale arm drifts smoothest, so MOLSCALE is not helping. Its clamp (x2-5) is active the whole time.
- The pumping finding holds: 2e19-2e20 pumped against the ~1e23 needed.
- ms_S30 (uncapped steps) is still in molecule warm-up after 2.6 h.
- Unity job 1933332 (5 variants) is still running.
- Reading: the instability is not the time step or the source scaling. It is a real bifurcation in the inner tubes at this upstream density. Next: hold n_sep by gas puff instead of the bang-bang fuel controller, or start from a molecule-converged detached state.

## 2026-11-17 — 3-D view of the converged ARC run (for the CFS update)

- **Data.** arc-sol2d.ts now dumps per-tube profiles (StoneLab-exhaust 21292f9). I re-ran S30 for one iteration (START=S30.json PUMPS=30 ITER=1) to viz_S30.json in stonelab-runs/exhaust-mol/pump. It is converged: resid 1.5e-4, flux-inferred pressure 33.8 Pa (900 K), pumped 4.2e18 /s.
- **App.** StoneLab worktree ~/Projects/StoneLab-exhaust3d, branch exhaust-3d (off blanket-app, for render/engineering), apps/exhaust-3d, commit 0840338.
  - Bake: scripts/bake.py RUN GEQDSK OUT. The separatrix is the psi_N 0.995 contour of the CFS V3A geqdsk.
  - Layers: wall shell, core glow, SOL fan (lower half simulated, upper mirrored), vessel gas (caps only).
  - Te, P_rad and n_e are rasterised in the page at 2.5 mm. The neutral map is the 2-D grid.
  - The validation-status colours match the doc's physics map.
- **Build.** `npm run build` produces the single page dist/exhaust-3d.html (525 KB).
  - Published as https://claude.ai/artifact/LwrgtMCC9HRhi7wmB9UDpy (private).
  - Dev server on :5317. :5310 is taken by Loom-worldfacts.
- **Picture.**
  - Tubes 0-2 (0.1-0.5 mm) reach the target at 130-190 eV.
  - Tube 3 reaches it at 11 eV.
  - Tubes 4-11 detach below 1 eV. Their cold zone is only ~10-20 cm poloidally from the target, though up to 45 m along B.
  - The chamber gas below the strike point is ~1e17 m^-3.
- **Doc fix.** The CFS status doc said inner tubes detach and outer tubes stay hot. That is reversed for S30, and I corrected it.

### Exhaust site, 2026-11-18: overview trimmed, physics map redrawn, offline handout
- ARC section cut to one short paragraph (plasma side near CFS's design point, gas far too thin for the pumps); the measurement-noise paragraph cut to one sentence.
- `exhaust/site/physics_map.py` redrawn: flux surfaces are contours of a real flux function (12-wire distributed plasma current + a divertor coil below the targets), clipped to a closed-divertor wall with baffles, dome and pump duct; gas clouds near the targets; callouts grouped (left: gas and walls, right: along the field) with leaders snapped onto drawn tubes. The "not in scope" box is gone (the What's missing section covers it).
- Offline copies for CFS in case of access problems: `StoneLab-exhaust3d apps/exhaust-3d/scripts/handout.mjs` prints the overview as a single continuous-page PDF and records a 61 s MP4 (3-D view in each mode, fly-in to the divertor, a live simulator Solve at 10x). Headless Chrome on this box now falls back to SwiftShader and the 3-D view fails there, so the video is captured in a headful window parked off-screen.

## 2026-11-18 — SPARC first runs vs Lore 2024 SOLPS (StoneLab-exhaust 6b24077 + comparator fixes)

**Inputs.**
- cfs-energy/SPARCPublic (MIT), now fetched by exhaust/fetch_refs.sh. Used: PrimaryReferenceDischarge LSN freegs geqdsk + the public (approximate) limiter.
- Lore et al. 2024 NF 64 126054 (SOLPS-ITER, no drifts, unseeded, biased LSN dRsep -2 cm, V2y PFCs not public), Tables 1-2.
- Geometry: separatrix 7.5 mm from the outboard limiter (midplaneR fixed). Outer 1 mm L_par 28 m (ARC 183 m). The public wall traces 0.75 deg outer incidence, the same as Lore's SOLPS.

**Model.**
- arc-transport.ts with GEQDSK/DIR=1/AMU=2. Sol2D, 11-12 tubes, two-T, consistent sheath, n_sep 1e20 held by solved core fuelling.
- Lore's D = 10 chi. FAR decay 15 mm. f_div (outer share of P_SOL) 0.67 (unknown; SOLPS at 1e20 is current-driven HOCI).
- Tube neutrals are 1-D, per tube (Leg1D, R 0.99). No 2-D neutrals.
- Comparator: scripts/exhaust/sparc-lore-compare.ts. Ours "sep" = innermost tube. q_perp = q_par,t sin 0.75 deg. Gamma_perp = n_t c_s.

**Solver fixes on the way.**
- The runaway T cap rejected tubes cooling from a hot start (dt -> 1e-15). Now admissible if the cell rises <1%/step and stays <4x the cap.
- Starts use the machine's own R_sep, pitch and Lore's lambda_q (LQ0). Unconverged finite starts are accepted.

**Results (outer target, sep/max; Lore in brackets).**
| P MW | chi | lambda_q mm | T_e,t eV | n_e,t 1e21 | q_perp MW/m2 | to target MW | far wall MW | fuelling /s |
| 10 | 0.01 | 0.22 (0.15) | 207/207 (63/65) | 0.21/0.55 (0.1/4.0) | 91/91 (22/31) | 4.9 | 0.0 | 1.7e22 |
| 10 | 0.02 | 0.53 (0.20) | 137/137 (79/82) | 0.30/0.77 (0.2/3.5) | 74/74 (28/33) | 4.6 | 0.0 | 2.5e22 |
| 10 | 0.04 | 0.61 (0.30) | 77/77 (44/46) | 0.50/1.06 (0.2/2.3) | 58/58 (15/18) | 4.0 | 0.0 | 3.7e22 |
| 10 | 0.08 | 0.76 (0.45) | 42/42 (10/12) | 0.57/1.13 (0.5/1.6) | 22/22 (3.6/6.7) | 3.6 | 2.2 | 6.1e22 |
| 10 | 0.10 | 0.69 (0.55) | 30/30 (4.9/6.3) | 0.75/1.24 (0.8/1.8) | 19/19 (1.8/4.6) | 3.0 | 2.8 | 7.6e22 |
| 29 | 0.01* | - (0.15) | 681/681 (177/267) | 0.10/1.09 (0.1/5.9) | 261/261 (121/185) | 15.0 | 0.2 | 9.5e21 |
| 29 | 0.02* | - (0.20) | 480/480 (90/134) | 0.13/1.15 (0.2/5.0) | 212/212 (72/116) | 15.4 | 0.65 | 1.8e22 |
| 29 | 0.04 | 0.56 (0.30) | 316/316 (114/128) | 0.21/0.64 (0.2/3.4) | 186/186 (84/105) | 15.3 | 1.8 | 3.3e22 |
| 29 | 0.08 | 0.78 (0.45) | 210/210 (78/86) | 0.19/1.11 (0.3/1.7) | 80/80 (46/59) | 14.6 | 3.0 | 5.8e22 |
| 29 | 0.10 | 0.79 (0.55) | 173/173 (67/74) | 0.23/0.94 (0.3/1.3) | 75/75 (35/47) | 13.9 | 4.0 | 7.2e22 |
*near-steady: 20000 steps at dt 1e12, steadiness 3e-5 (tol 1e-6), tube residuals 1e-14, energy closes; .fail.json. All ten done (compare.json in the run dir). X-point lambda_q 29 MW chi .02 = 0.39 mm (Lore 0.20), fuelling 1.8e22/s. The 29 MW chi 0.01/0.02 runs sit at dt 1e12 without meeting the steadiness/constraint tolerance.

**Reading.**
- Every converged case is hotter than SOLPS: T_e,t is 1.7-6x high.
- Peak q_perp is close in the hot 29 MW cases (1.35-1.6x). It is 3-5x high in the colder 10 MW cases. The gap is largest where SOLPS is most dissipative.
- The likely cause is missing volumetric losses: per-tube 1-D neutrals remove only ~1-2.6 MW. SPARC's closed divertor runs at 15-18 Pa (Park 2024), which EIRENE captures.
- f_div 0.67 and the far-wall sink are the other suspects.
- Target densities are of the right magnitude.
- lambda_q at the X-point (Lore's definition: q_par conduction+convection at the outer X-point, near-SOL tubes <=1.5 mm), comparator xpointLambda:
  10 MW chi .01/.02/.04/.08/.10 -> 0.43/0.49/0.48/0.58/0.52 mm (Lore 0.15/0.20/0.30/0.45/0.55); 29 MW chi .01/.04/.08/.10 -> 0.32/0.44/0.58/0.57 (0.15/0.30/0.45/0.55).
  Near-flat in chi. Hypothesis: the far-wall sink + R=0.99 need 3-8e22/s core fuelling (Lore's pump ~4e21/s from 12 m3/s at ~1.4 Pa);
  that particle flux leaves tube 0 with D=10chi and convects heat, so the width tracks fuelling, not chi. The one low-fuelling case
  (29 MW chi .01, 9.5e21/s) is the narrowest (0.32). Test: FAR=closed with RECYC=0.999 / 1.0 (pb_t10_chi0.04_R*);
  R=1.0 + closed fails at step 14 (no particle sink: the n_sep fuelling constraint is degenerate).
- Fuelling is ~1e23/s against SOLPS' all-R=1-but-pump balance (far boundary is a pure sink here).

**Next.**
- Upstream lambda_q at the X-point (comparable metric).
- 2-D neutrals (arc-sol2d machinery) on the public SPARC wall with a sub-divertor pump.
- f_div bracket.
- Peak q_perp ours/Lore. 10 MW, chi .01-.10: 3.0, 2.2, 3.3, 3.2, 4.2. 29 MW: 1.4, 1.8, 1.8, 1.35, 1.6.
  Peak T_e,t ours/Lore. 10 MW: 3.2, 1.7, 1.7, 3.4, 4.8. 29 MW: 2.6, 3.6, 2.5, 2.4, 2.3.
  Trends with chi run the same way as Lore's (T_t and q_perp fall as chi rises). The offset is ~2x at 29 MW and ~3-4x at 10 MW.
- Independent-tube bound (sparc-lore.ts, no cross-field transport, f_div 0.67, q_par set from Lore's lambda_q; indep_*.json).
  Peak q_perp at lambda_q .15/.20/.30/.45/.55 mm:
  - 10 MW: 134/105/74/52/43 MW/m2.
  - 29 MW: 369/290/203/141/118 MW/m2.
  Many hot near-separatrix tubes are unconverged (3-4 of 12 at 10 MW, 7 at 29 MW). It is an upper bound only.
  - The coupled runs sit between this bound and SOLPS at 10 MW.
  - At 29 MW they sit within ~1.5-2x of SOLPS.

### 2026-11-18 (late) — particle-balance test: hypothesis NOT confirmed
Run: `pb_t10_chi0.04_R0.999` (10 MW, χ⊥ 0.04, D⊥ 0.4, FAR closed, recycling 0.999, otherwise as the scan). Converged (steadiness 3.9e-7, 3120 steps, 2.4 h).
| | scan χ 0.04 (FAR 15, R 0.99) | R 0.999, FAR closed | Lore |
|---|---|---|---|
| core fuelling | 3.7e22 /s | 1.3e22 /s | ~4e21 /s (pump) |
| λq X-point / target fit (mm) | 0.48 / – | 0.63 / 0.65 | 0.30 |
| T_e,t sep (eV) | – | 133 | 44 |
| q⊥ peak (MW/m²) | ~3.3× Lore | 51 (2.9×) | 15–18 |
| P to targets / in (MW) | | 4.9 / 6.7 (1.7 rad+ion) | |
- Fuelling fell only 3× (the 0.1 % target absorption on ~1e25 /s of flux is itself a 1e22 /s sink), and λq got **wider**, not narrower. The divertor went sheath-limited (T_t 133 eV, upstream λ_Tu 1.6 mm), so the regime changed together with the fuelling: the test is confounded, but it gives no support to "excess fuelling flattens λq vs χ".
- R = 1.0 with FAR closed fails at step 14 (no sink, n_sep constraint degenerate), as expected.
- Open causes for the flat λq(χ): radial-exchange implementation (how χ⊥ enters between tubes vs SOLPS's 2-D grid), D⊥ = 10χ convecting heat, upstream boundary (core power all into tube 0). Next cheap check: a χ-only scan at fixed D⊥ (and D⊥ → small) to see whether λq follows χ at all in Sol2D.
- **Launched 2026-11-18 21:05:** χ-only scan `dfix_t10_chi{0.01..0.10}` (stonelab-runs/exhaust-sparc/dfix.sh): 10 MW, D⊥ fixed at 0.05 m²/s, all else as the Lore scan (FAR 15, R 0.99, same depth sets, LQ0 = Lore λ). If λq(χ) still stays flat, the χ⊥ coupling in Sol2D is the suspect; if it now tracks χ, D⊥ = 10χ convection was setting the width.

### 2026-11-19 — χ-only scan at fixed D⊥ 0.05: λq follows χ; D⊥ = 10χ was what flattened it
All 5 converged (steadiness < 1e-6). X-point λq via sparc-lore-compare xpointLambda (fit r ≤ 1.5 mm); target fit from the run log.
| χ⊥ | 0.01 | 0.02 | 0.04 | 0.08 | 0.10 |
|---|---|---|---|---|---|
| Lore λq (mm) | 0.15 | 0.20 | 0.30 | 0.45 | 0.55 |
| fixed D 0.05: X-pt / target λq | 0.39 / 0.21 | 0.47 / 0.42 | 0.57 / 0.54 | 0.82 / 0.85 | 0.89 / 0.93 |
| D = 10χ (scan): X-pt / target λq | 0.43 / 0.22 | 0.49 / 0.53 | 0.48 / 0.61 | 0.58 / 0.76 | 0.52 / 0.69 |
| fixed D: T_e,t sep (eV) (Lore) | 240 (63) | 202 (79) | 167 (44) | 126 (10) | 115 (5) |
| D = 10χ: T_e,t sep (eV) | 207 | 137 | 78 | 42 | 30 |
| fixed D: q⊥ peak MW/m² (Lore max) | 92 (31) | 73 (33) | 54 (18) | 26 (6.7) | 24 (4.6) |
- With D fixed, X-point λq rises 2.3× over the χ range (Lore 3.7×), and the target fit rises 4.5×. So the χ⊥ coupling between tubes works; in our model, growing D⊥ with χ cancels the widening.
- The cost: without the large D⊥ the divertor is sheath-limited and far too hot (T_t 115–240 eV vs Lore 5–80), and P_t is about 5 MW at every χ. In our model D⊥ is what builds divertor density and cooling; in SOLPS, D⊥ = 10χ cools the divertor without narrowing λq. Candidate cause of the difference: our 1-D in-tube neutrals (recycled particles re-ionise in their own tube, so the D-driven density stays in the near-SOL tubes and in the heat channel), where SOLPS's 2-D neutrals spread ionisation across the fan. The X-point λq also has an offset at low χ (0.39 vs 0.15 at χ 0.01), not yet explained (fit range, tube resolution, or the fixed D still larger than χ).
- Next: the 2-D neutrals on the public wall (arc-sol2d machinery) is the direct test; the cheaper step is spreading recycled ionisation across neighbouring tubes in Sol2D.
- **Launched 2026-11-19:** `neut_t10_chi{0.01..0.10}` (exhaust-sparc/neut.sh): the Lore-scan settings (D⊥ = 10χ) plus Sol2D's existing cross-field neutral exchange (`neutrals: true`, collisional D_n with a thermal-flux limit), never enabled in the SPARC runs before. New env NEUT=1 in arc-transport.ts, recorded in the output env. Question: does spreading recycled neutrals across tubes keep the D⊥-driven divertor cooling while letting λq follow χ?

### 2026-11-19 → 11-22 — runs not logged at the time (status only)
- `neut_t10_chi{0.01..0.10}` (exhaust-sparc/neut.sh, launched 11-19, arc-transport + NEUT=1): χ 0.04 / 0.08 / 0.10 wrote .json, χ 0.01 / 0.02 .fail.json. `trunc_n{0,1}_t10_chi{0.01,0.04}` and the first SPARC 2-D runs (exhaust-sparc/2d: a_/b_ atoms, m_/n_/o_ molecules, 11-22) followed.
- All of these ran on the code the 11-23 audit found faulty: interface volume leak, the 4.8 mm tube in the χ 0.08 / 0.10 depth set, the diluted residual. Their numbers are **not reported**; they are kept only as start states.

## 2026-11-23/24 — AUDIT of the 2-D coupled edge model; restructure into EdgeSimulation (catch-up entry; StoneLab-exhaust `exhaust` @ b3a4302 + uncommitted)
User direction (11-23): "slow down, audit, get the 2d multiphysics super robust and clean architecturally". On 11-24: watch for further internal-consistency checks; a strong harness and baseline are needed before any neural approximations.

**Bugs found and fixed. Each made results look better than they were.**
1. **Sol2D interface leak.** Tube-to-tube exchange (particles, energy, momentum, cross-field neutrals) was conservative per unit binormal length, not in real volume. Tubes at different R_omp·B_p/B created or destroyed plasma at every interface. On SPARC χ 0.10 that was 4.4e19 /s, the whole 9 % fuel-vs-pumped gap. Fix: `Sol2DTube.volumeFactor`; fluxes scale by the mean factor and are shared out by each tube's own. New test: the old code fails it (1.7 % imbalance).
2. **SPARC's outermost tube was not in the divertor.** The 4.8 mm tube strikes at (1.646, −1.179), 33 cm from the outer target, a step 50× the median strike-to-strike step. It ends on another surface yet was solved as a neighbour of the target tubes. Every SPARC χ 0.08 / 0.10 run included it. New `fanProblems()` check: TubeFan throws unless ALLOW_FAN=1. ARC's largest step is 5×.
3. **"Converged" was about 10× too lenient.** The atom fixed-point residual averaged over all tubes. With implicit neighbours only the two edge tubes touch the 2-D gas; interior tubes add exactly 0 and diluted the residual about 10× on SPARC. It now averages over the tubes with 2-D contact only.
4. **Two tube-volume definitions** on the tube side and the gas side (3e-5 apart). Both now use one helper.
5. **Molecules were outside the convergence test.** The lagged D₂ wall source and the tubes' relaxed D₂ density were never checked. D₂ recirculates ~45× the pumped flux, so a 0.05 % lag is a 2 % particle error. Restarts also dropped the molecule state: without it a restart was 65 % off in fuelling.

**Restructure (uncommitted, StoneLab-exhaust packages/physics).**
- `src/edge/fan.ts` (TubeFan): one geometry for every component (band areas, real volumes, matching coordinate, the strike check). Four unit systems became one: full torus, /s and W.
- `src/neutrals/gas.ts` (GasDomain): grid, plena, baffles, pumps. Atom and D₂ temperatures are now set in one place; before, they were hard-coded in five. Each species' pump speed comes from the pump's capture probability. Note: atoms at 3 eV pump 186 m³/s on SPARC's plenum, D₂ at 0.1 eV 24 m³/s; Park/Lore quote ~12 m³/s of 300 K D₂. Atoms-only runs therefore over-pump nuclei ~8×.
- `src/edge/edge-simulation.ts` (EdgeSimulation) now holds the physics that lived in the 400-line driver: core leak, far-SOL screening, pump controller, full v2 checkpoints. It also adds:
  - **`ledger()`**:
    - handoff rows: identities that must hold to round-off at any state;
    - lag rows: must vanish at the fixed point;
    - balance rows: close at steady state.
  - **`converged()`**: requires all of them, not just the atom residual.
- `scripts/exhaust/edge-sol2d.ts` (renamed from arc-sol2d.ts; arc-sol2d.ts is now a 3-line ARC entry) is configuration and printing only. It stops if any hand-off fails.
- The removed lagged "neighbours" coupling mode was test-only.
- Drivers are now typechecked (tsconfig.scripts.json).
- New tests: hand-offs on a small complete ARC case with molecules, pump, far SOL and core leak; exact restart; one geometry across components; analytic pump speed; 2-D solver reciprocity.

**What the ledger showed on real runs (exhaust-sparc/2d-v2, 11-24).**
- **SPARC atoms χ 0.04** (restart of 2d/b): converged in 6 iterations, nuclei closure −2.5e-3. The old run "b" was marked converged, but its closure on restart was −22 %. Plasma moved ~1 %.
- **SPARC + D₂ χ 0.04** (restart of 2d/n): fuel-vs-pumped gap −46 % → −7.4 % over 60 iterations, about −1 %/iteration. Not converged.
- **ARC S30** (restart of exhaust-mol/pump/S30): gap −98.7 % after 60 iterations (fuel 3.5e20 /s, pumped 4.7e18 /s). The atom lag passed its own tolerance (8e-4 of 4.2e23 /s recirculation), yet that lag was 3.5e20 /s, the whole fuelling. **Lags judged against their own size cannot see non-convergence when the gas recirculates 1e5× the throughput.** The old drivers marked both runs as done.
- Open at the end of 11-24: judge the lags against the throughput, and add a global particle-balance step to the outer iteration (below).

## 2026-11-25 — Global particle balance in the outer iteration; ledger completed; ARC and SPARC ledgers close (StoneLab-exhaust b3a4302 + uncommitted; runs in stonelab-runs/exhaust-sparc/2d-v3)
**Diagnosis (from 11-24).** With n_sep held by the external fuelling against a frozen gas, fuel = pumped is the small difference of large recirculating fluxes. ARC S30 recirculates 4.2e23 /s of atoms, pumps 4.7e18 /s, and leaks 3.6e21 /s into the core. The gas inventory is a mode that Picard (and Anderson) barely damps: after 60 iterations the fuel was still wandering between 1e19 and 2e21 /s.

**Changes (library).**
- **`EdgeCouplingConfig.nsepControl`.** `"gas"` is the new default with gas; `"fuel"` is the old behaviour (env NSEPCTL).
  - In `"gas"`, the external fuel is set each iteration to what the gas just solved removes: pumped + (1−R) × (target + far wall) + floor sink.
  - The plasma solve holds n_sep by one factor on the neutral level, a scalar Newton unknown (Sol2D densityConstraint). The factor multiplies the tubes' 2-D backgrounds, their D₂, the lagged D₂ wall source, the core leak and the far-SOL ions (`TubeNeutralCoupling.scaleNeutralLevel`; the Anderson history is shifted to match).
  - The fixed point is unchanged: the factor is 1 there. It settles to 1 ± 1e-4 within a few iterations.
- **Lag rows are now judged against the confined plasma's particle input** (external fuel + core leak), not their own size. The "external fuel | sinks" row is judged against the external fuel alone.
- **New ledger rows:**
  - **nuclei identity** (tol 1e-6): fuel − sinks = Σ lags + dN/dt, from Sol2D's own du/dt over every tube. A failure would mean a nuclei channel missing from the books. It closes to 1e-13–1e-15 on every run, and 1e-6 in the unit test on an unsteady state with molecules. It found one gap on the way: the D₂ wall-source lag is a nuclei term (2 × used − implied), now its own lag row in /s.
  - **tube power books | d(energy)/dt** (handoff): Σ of the Leg1D power-balance residuals equals the solver's dE/dt to 1e-16. Checked 1-T and 2-T, steady and 3 steps in.
  - **particles: plasma + tube atoms dN/dt**: steadiness in conserved units, independent of the solver's norm.
  - The "worst tube particle residual" row is an identity of Leg1D's neutral books, not a steadiness check. It is relabelled as a handoff.
- **Driver:** "converged" now needs all criteria met on 2 consecutive iterations (CONV_STREAK), not one dip of a noisy residual.
- **Comparator:** `sparc-lore-compare.ts` reads edge-sol2d outputs with TubeFan band areas, and **refuses runs whose ledger is not converged** (ALLOW_UNCONVERGED=1 lists them, marked).

**Tests.** `npm test` in packages/physics: three typechecks (library, numeric, scripts) clean; 49 files / 231 tests pass. New in edge-simulation.test: the nuclei identity in both controls (molecules, pump, far SOL, core leak); fuel = sinks exactly in gas control; the level-scaling round trip.

**Ledgers (all handoffs ≤ 1e-13; restart of each 11-24 state, then a confirmation restart on the final code).**
| case | iterations to converge | external fuel /s | pumped /s | nuclei closure | worst lag (of fuel + leak) | nuclei identity | plasma change vs 11-24 |
|---|---|---|---|---|---|---|---|
| SPARC atoms χ 0.04 | already converged; 3 confirm | 1.848e21 | 1.848e21 | 1.3e-6 | 2.4e-6 | 3.5e-14 | none |
| SPARC + D₂ χ 0.04 | 8 (11-24 gap −7.4 %) | 5.666e21 | 2.82e21 D₂ (5.64e21 nuclei) | 1.6e-5 | 7.2e-5 | 1.2e-13 | T_t ≤ 0.4 % |
| ARC S30 | 4 (11-24 gap −98.7 %) | 4.76e18 | 4.75e18 | 1.1e-5 | 1.2e-5 | 1.3e-15 | T_t ≤ 3 % (0.7 mm tube 82.7 → 80.0 eV) |
- **ARC S30's external fuel is 4.8e18 /s, not the ~2e20–2e21 /s the old runs printed.** The core is fuelled almost entirely by the core leak (3.6e21 /s). The 30 m³/s floor pump at z = −4 m sees 0.076 Pa (atoms 1.6e17 m⁻³), so this divertor is effectively closed. The 2-D floor sink (a numerical 1e-3 /s regulariser) is 0.34 % of the pumped flux here: allowed, but not negligible.
- The plasma solutions barely moved: the earlier non-closure was in the particle bookkeeping (fuel), not in the plasma. Every "fuel / pumped" number from earlier ARC runs with this pump is wrong by orders of magnitude, though. Treat them as unconverged.
- SPARC + D₂: pump face 1.95 Pa (D₂ 1.18e20 m⁻³ at 0.1 eV), effective speed 24 m³/s (nominal D₂ speed at 0.1 eV).

### 2026-11-25 — SPARC 2-D (Sol2D + 2-D gas) vs Lore 2024, χ scan at 10 MW: converged cases only (exhaust-sparc/2d-v3)
Settings as the 1-D Lore scan: D⊥ = 10 χ, f_div 0.67, n_sep 1e20, FAR 15 mm, R = 1 except the plenum pump (capture probability R 0.95 on 0.7758 m²). Public wall plus the digitised V2y plenum; nsepControl gas; ANDERSON 5. The comparator (`sparc-lore-compare.ts`) only lists runs whose ledger says converged.
| run | X-pt λq fit ≤1.5 mm / ≤0.5 mm / integral (mm) | Lore λq | T_e,t sep/max eV (Lore) | n_e,t sep/max 1e21 (Lore) | q⊥ sep/max MW/m² (Lore) | P_t MW |
|---|---|---|---|---|---|---|
| atoms χ 0.01 (9 tubes ≤1.3 mm) | 0.41 / 0.19 / 0.14 | 0.15 | 157/157 (63/65) | 0.43/2.64 (0.1/4.0) | 103/103 (22/31) | 5.07 |
| atoms χ 0.04 (11 tubes ≤2.5 mm) | 0.45 / 0.20 / 0.16 | 0.30 | 33/33 (44/46) | 2.58/3.23 (0.2/2.3) | 53/53 (15/18) | 3.49 |
| + D₂ χ 0.04 | 0.50 / 0.22 / 0.16 | 0.30 | 105/105 (44/46) | 0.44/1.43 (0.2/2.3) | 63/63 (15/18) | 3.87 |
- **The λq comparison depends on the definition more than on χ.** At the X-point, q∥ is a spike in the innermost tube, then a broad tail. The values are 1.4e10, 4.1e9 and 2.5e9 W/m² at 0.03, 0.08 and 0.15 mm (χ 0.01), and the tail runs ~0.5–1 mm. A single exponential fitted out to 1.5 mm measures the tail (0.41–0.50). Fitted to 0.5 mm it gives 0.19–0.22; the integral width gives 0.14–0.16. Lore's exact fit range is not confirmed: a fetch of the paper got the method only as an unverified summary (single exponential over "near-SOL attached flux tubes", conduction + convection at the X-point). **No λq agreement or disagreement is claimed until the definition is pinned from the PDF** (Sec. 2.2–3, Fig. 2, Table 1). Also, only 2–3 tubes lie inside 0.25 mm: the radial resolution near the separatrix is too coarse to resolve a 0.15 mm channel.
- With 2-D gas, λq still barely changes with χ, on every definition: χ 0.01 → 0.04 widens it ~10–15 %; Lore's widens 2×. Spreading the recycled neutrals in 2-D (the 11-19 hypothesis) does not by itself restore λq(χ).
- Peak q⊥ is still 3–5× Lore at χ 0.01–0.04. T_e,t at the separatrix: 2.5× high at χ 0.01; at χ 0.04, 0.75× (atoms) and 2.4× (D₂).
- **D₂ changes the divertor a lot.** At χ 0.04, D₂ against atoms alone: T_e,t sep 105 vs 33 eV, n_e,t sep 0.44 vs 2.6e21. Recycled D₂ leaves the mm-wide tubes into the 2-D field and is destroyed further out (the outer tubes detach, T_t < 1 eV beyond 1 mm). Atoms re-ionise in their own tube. Atoms-only also over-pumps nuclei ~8× (186 vs 24 m³/s). The D₂ runs are the configuration to compare with SOLPS-EIRENE.
- **Still running at the time of writing** (2d-v3): atoms χ 0.10 (iteration 5, atom residual ~0.13, about 1 min/iteration); D₂ χ 0.01 and χ 0.10 (still in their first plasma solve after ~35 min, started from atoms-only states). The χ 0.10 start is the old 2d/b state with the 4.8 mm tube removed; its stale exchange backgrounds were dropped (with them the atom residual started at 3.5e10 and the level factor at ×4.3). χ 0.02 / 0.08 have no 2-D start yet.
- **Next:**
  - pin Lore's λq definition from the PDF;
  - a radial resolution test near the separatrix (tubes at 0.01–0.1 mm);
  - check whether putting all P_div into tube 0 (the core boundary) makes the X-point spike;
  - finish the D₂ χ scan.

## 2026-11-26 — VALIDATION of the converged 2-D answers: several checks FAIL (runs in stonelab-runs/exhaust-sparc/{val,valc,bench}; StoneLab-exhaust 4a6ac68 + uncommitted)
Question: are the converged answers *the* answer, or artefacts of the path and the numerics? All runs below have closed ledgers (hand-offs ≤ 1e-13), so these are discretisation and model-setup questions, not bookkeeping ones. Unless stated otherwise: SPARC atoms only, χ 0.04, D 0.4, 10 MW, 120 cells, 11 tubes, gas grid 1 cm, nsepControl gas.

**Passed.**
- **Momentum identity** (new): parallel momentum books (upstream pressure, sheath-entrance momentum flux, mirror force Σ p ΔA, friction, cross-field, two-sided pin) = m_i ∫ d(nv)/dt to 1e-16 on ARC and SPARC, and to 1e-10 in a unit test (1-T / 2-T × ghost / consistent, flared area, external momentum, unsteady). It found one missing term on the way: the two-sided upstream pin removes momentum.
- **Uniqueness on a fixed grid.** Two different converged states (the 11-25 run, and one reached from the D₂ state) were put on the same tube faces with regridding off. Both went to the same answer: fuel 1.848e21, leak 1.09e22, farIon 1.71e22, T_t 33.1 eV, every tube identical. On one grid there is one solution.
- **Restart exactness.** A restart rebuilt Sol2D's shared phi faces from tube 0. The φ↔s maps are interpolated, so that moved tubes by up to 1.2 % of a cell. Re-auditing a converged χ 0.10 state then gave lags of 3 % and dN/dt of 1 %. Fixed: checkpoints now carry the faces (test regrids every 5 steps; restart exact to 1e-13).
- **Analytic gas check:** the 2-D diffusion solver matches the K₀ line-source solution (existing test). Two-point model: the existing Leg1D test passes, within 2 % in the conduction-limited case.

**FAILED / changes the picture.**
1. **Sheath BC regression: every 2-D run so far used the "ghost" sheath.** The 11-15 audit chose "consistent" as the production BC: ghost walked 70 → 301 eV with refinement on ARC, consistent held ±4 %. But Leg1D still defaults to ghost, and edge-sol2d never set it. All 2d / 2d-v2 / 2d-v3 runs, including ARC S30 and every SPARC 2-D number in the 11-24/25 entries, are ghost. The 1-D Lore scan they were compared with is consistent. The sheath form is now explicit (EdgePlasmaConfig.sheathFlux is required; the driver defaults to consistent and records it).

   | χ 0.04 | T_e,t sep | n_e,t sep/max 1e21 | q⊥ max | fuel /s |
   |---|---|---|---|---|
   | ghost (120 cells) | 33.1 | 2.58/3.23 | 53 | 1.85e21 |
   | ghost (240 cells) | 32.2 | 2.74/3.46 | 52 | 2.11e21 |
   | ghost restarted from the consistent state | 32.8 | 2.64/3.30 | 52 | 2.08e21 |
   | consistent | 98.1 | 0.41/1.59 | 44 | 1.70e21 |
   | + D₂, ghost / consistent | 105 / 119 | 0.44 / 0.34 | 63 / 59 | 5.67e21 / 4.71e21 |
   | χ 0.10, ghost / consistent | 5.8–6.5 / 9.2–13.0 | 4.2 / 2.0–2.65 | 14 / 13–14 | 4.6–4.9e21 / 4.1–4.6e21 |
   - On SPARC the two BCs do not approach each other at 240 cells; restarting ghost from the consistent state returns to ghost's answer. This is not bistability: **the BC form sets the target state (3× in T_e,t at χ 0.04).**
   - The new resolution row (target heat flux from the extrapolated face vs from the last cell) fails on every run, by 10–42 %: the near-target recycling layer is not resolved. The monitor floor MONLEN 2 cm keeps cells near the target at ~6 mm on SPARC. The ionisation length at the target is ~0.1–0.2 mm.
   - Running: 240 cells with MONLEN 2 mm for both BCs (valc/{c04,g04}_c240_mon2mm), the decisive test of which, if either, is converged.
2. **Path dependence through the adaptive grid.** Regridding only happens once the ideal grid has drifted 1.5 cells, so converged states sit on path-dependent grids, and the answer depends on the grid.
   - χ 0.04, from the 11-24 state vs from the D₂ state (each also re-converged with RESTOL 1e-5, CLOSETOL 1e-4): T_t 33.1 vs 32.9, fuel 1.85 vs 2.07e21 (12 %), core leak 1.09 vs 0.78e22 (28 %), farIon 1.71 vs 1.94e22.
   - χ 0.10 ghost, same start, different outer scheme: T_t 5.7–6.5, fuel 4.6–4.95e21, leak 1.73 vs 2.25e22, λq (fit ≤1.5 mm) 0.37–0.53.
   - χ 0.10 consistent: Anderson 5 vs RELAX 1, same start: **T_t 13.0 vs 9.2 eV**, n_t 2.0 vs 2.65e21, fuel 4.14 vs 4.61e21.
   - A "grid polish" option (GRID_POLISH: re-equidistribute at convergence, iterate again) brought the χ 0.04 pair closer (fuel 1.91 / 2.07e21, leak 0.98 / 0.84e22), but the grid never settled: moves of 2–8 cells recurred over 80 iterations. The equidistribution map is not a contraction.
3. **Gas grid not converged; the pumped flux is not converging at all.**
   | gas cell | 1 cm | 5 mm | 2.5 mm | 1.25 mm |
   |---|---|---|---|---|
   | T_e,t sep (eV, ghost) | 33.1 | 27.6 | 23.4 | 22.0 |
   | q⊥ max | 53 | 48 | 43 | 44 |
   | fuel = pumped (/s) | 1.85e21 | 1.76e21 | 1.38e21 | 1.00e21 |
   | pump face (Pa) | 4.79 | 4.57 | 3.57 | – |
   - Consistent BC, 1 cm → 5 mm: T_t 98 → 88 eV, fuel 1.70 → 1.56e21.
   - The plasma converges at about 2.5 mm, to ~6 %. The pumped flux halves from 1 cm to 1.25 mm, so the plenum/pump geometry (cm-scale neck and box) is under-resolved at the default 1 cm.
4. **The X-point "spike" is the core-power-into-tube-0 artefact (item C).** All of P_div enters tube 0, and its q∥ at the X-point scales with that tube's band width:

   | tube 0 band (mm) | q∥ at X-point, tube 0 (W/m²) | peak q⊥ (MW/m², consistent) |
   |---|---|---|
   | 0–0.1 | 6.0e9 | 42 |
   | 0–0.055 | 9.6e9 | 44 |
   | 0–0.015 | 2.3e10 | 68 |
   - Beyond ~0.1 mm the X-point profiles agree across the three tube sets to ~5–10 %.
   - **Peak / separatrix q⊥ and the integral λq** (0.149 → 0.063 mm with the fine set) **are not tube-converged.** The tail fit (≤1.5 mm) is (0.42–0.51).
5. **Lengyel limit: not applicable as a test.** In an argon-radiating Leg1D case (60 m, 1e20, c_Ar 3 %), the radiating zone is not conduction-dominated. Convection is 19–60 % of the conducted flux, and the Rusanov numerical energy flux is 18 % (320 cells) to 32 % (160 cells) of it at 12 eV. Lengyel's q² relation therefore holds only to ~30 %; no test was added. The numerical heat flux halves with each cell doubling: in cold dense regions at standard resolution it is a real part of the heat transport.
6. **Cold start (independentStart) failed at R = 1.** Closed tubes with R = 1 and a fuel-only pin have no particle sink and started 10× over n_sep. Fixed: the isolated solves now cap R at 0.99. The relaunched cold run had not finished its first plasma solve after 50 min. The first iteration after any large perturbation (BC switch, CELLS or DEPTHS change, legacy start) costs 10–50 min, versus 10–20 s for later ones.

**Lore et al. 2024: read from the published PDF (pages 2–7), not a summary.**
- "Figure 2 shows profiles of q∥ (comprising conduction and convection, including potential energy from ionization) evaluated at the poloidal position of the outer x-point and plotted against the distance from the separatrix at the OMP."
- Table 1's λq values are fits "of the form q∥ = q∥0 exp(−(s−s_sep)_OMP/λq) using data from the near-SOL attached flux tubes".
- They are taken at **low density**: "the ion particle flux through the core boundary is varied to achieve a relatively low upstream density (n_e,sep^OMP ≈ 1–3×10^19 m^-3) where the plasma is in an attached state".
- **Fig. 3: λq broadens strongly with n_e,sep.** At n_sep ≈ 8–9e19, χ 0.01 gives λq ≈ 0.4 mm (read from the figure), not 0.15.
- D⊥ = 10 χ⊥ is confirmed: "D⊥ = 0.1 m²s⁻¹" with χ⊥ = 0.01, then "the SOL χ⊥ and D⊥ are scaled by a constant factor ranging from 1 to 16".
- Table 2 (at n_sep 1e20): "the first number … the separatrix and the second … the maximum value along the divertor plate".
- At 1e20 the 10 MW cases are in the HOCI regime, with parallel-current-driven heat flux (no drifts, but currents included). Our outer-leg-only model has no currents and a fixed f_div.
- **So comparing our n_sep = 1e20 λq with Table 1 (1–3e19) was never like for like.** The ~0.4 mm we get at χ 0.01 sits where Lore's own Fig. 3 puts high-density cases.

**What this means.**
- No 2-D SPARC (or ARC) target number logged since 11-22 is a converged-model result. They depend on:
  - the sheath BC form (3×);
  - the near-target resolution (resolution row 10–42 %);
  - the adaptive-grid path (up to 40 % in T_t near detachment, ~30 % in core leak);
  - the gas grid (pumped flux 2×).
- The ledger closes on all of them: closure is necessary, not sufficient.
- The Lore comparison is on hold until near-target resolution, BC form and grid path dependence are settled. Its λq leg has to be redone at Lore's density (1–3e19), not 1e20.

**Outer loop (part B; measured, nothing changed yet).** SPARC atoms χ 0.10 from the same start:

| scheme | outer iterations | Sol2D steps after it 1 | wall after it 1 |
|---|---|---|---|
| ANDERSON 5, RELAX 0.5 | 31 | 1484 | 2293 s |
| ANDERSON 0, RELAX 0.5 | 27 | 495 | 487 s |
| ANDERSON 0, RELAX 0.8 | 16 | 373 | 482 s |
| ANDERSON 0, RELAX 1.0 | 14 | 340 | 469 s |

- With consistent BC (χ 0.10, from the ghost state), ANDERSON 5 vs RELAX 1.0 took 16 / 16 iterations, 453 / 431 steps, 902 / 765 s.
- **Diagnosis check:** the level-factor overshoots coincide with large Anderson background updates ("change" 0.066–0.086 at iterations 3, 7, 12, 22), not with the plasma solve. Without Anderson, convergence is smooth and geometric (ratio ~0.8 at RELAX 0.5) with no overshoot. The slow drift in T_t is the Picard slow mode itself (9.1 → 6.2 eV monotone).
- Anderson on the ln-backgrounds alone extrapolates a mode that also lives in the plasma state, and hurts. Plain Picard at RELAX 1.0 is 2× fewer iterations and 4× fewer Sol2D steps.
- The first plasma solve after a perturbation dominates wall time (600–700 s of ~1200 s).
- **Acceptance (answers match the unaccelerated run) cannot be judged yet.** Runs with different schemes land on different adaptive grids, and the grid-induced spread (failure 2) is larger than any scheme effect.
- D₂ χ 0.04 and ARC S30 RELAX 1 benches are running (valc/m04c_r10, arc_c_r10).

### 2026-11-27 — Sheath form decided (consistent); correction to the 11-25 entries; outcome of the 11-26 runs still in flight
**Decisive pair** (SPARC atoms χ 0.04, 240 cells, 2 mm monitor floor vs the default 2 cm; valc/{c,g}04_c240_mon2mm, valc/c04_cells240):

| sheath | T_t,peak, 2 cm floor | T_t,peak, 2 mm floor | resolution row |
|---|---|---|---|
| consistent | 94.9 eV | 93.1 eV (not converged, see below) | 0.29 → 0.19 |
| ghost | 33 eV | 52.7 eV (converged, 29 it, 5155 s) | → 0.21 |

- Consistent moves 2 % under 3× near-target refinement; ghost moves 60 % *toward* consistent. Ghost is a resolution artefact. **Consistent is the production form** (the 11-15 decision stands; the driver default set on 11-26 is kept).
- `c04_c240_mon2mm` ran 22 654 s (6.3 h, 81 iterations) without converging: atom residual stuck at ~0.19, lag rows 0.2. The grid keeps moving (failure 2 of 11-26), so this is the grid-path problem, not the sheath.
- **Correction to 11-25:** the "SPARC 2-D vs Lore 2024" table and the ARC S30 numbers there are ghost-sheath results and are superseded. Do not quote them.

**Outer-loop benches, finished:**
| case | scheme | iterations | wall | T_t,peak | core leak |
|---|---|---|---|---|---|
| SPARC + D₂ χ 0.04 (consistent) | ANDERSON 5 / RELAX 0.5 | 23 | 1950 s | 119.3 | 8.55e21 |
| | RELAX 1.0 | 15 | 2373 s | 117.2 | 7.13e21 |
| SPARC atoms χ 0.10 (consistent) | ANDERSON 5 / RELAX 0.5 | 16 | 902 s | 13.0 | 1.99e22 |
| | RELAX 1.0 | 16 | 765 s | 9.2 | 1.63e22 |

- RELAX 1.0 is not a uniform win: with D₂ it takes fewer iterations but more wall time.
- The two schemes still land on different answers (core leak 17–20 %, T_t up to 40 %) because they end on different adaptive grids. No acceleration result is admissible until the converged state is grid-unique.
- ARC runs `valc/arc_c`, `valc/arc_c_r10`, `val/pa_arc_legacy` are still running (slow: ~10 outer iterations each, Sol2D not steady, 7–8 rows open as of 12:00). An earlier version of this line said they had stopped; that was wrong.

## 2026-11-28 — Item 1 FIXED: grid-path dependence gone (state-independent graded grid); runs in stonelab-runs/exhaust-sparc/prod (StoneLab-exhaust c6cbdfb)
**Change.** `EdgePlasmaConfig.grid` (required): `graded`, a fixed grid from `TubeFan.gradedPhiFaces`.
- Cell density along tube 0 is 1/(a + x) + b, with x the distance to the target. That is geometric grading from the target into uniform cells upstream; b is set so half the cells are uniform. a = 0.2 mm.
- Faces are shared in phi through tube 0, and there is no regridding. Doubling CELLS halves every cell, so a cell-count study refines one fixed mapping.
- At 240 cells the target cell is 0.022 mm (tube 0) / 0.020 mm (outer tube), against 0.85–3.6 mm on the adaptive grids. Growth ratio 1.11, largest cell 0.34 m.
- `adaptive` is kept for exploration only.
- I rejected nothing from the suggested design. The 1.5-cell regrid hysteresis is gone by construction. A test checks that two different start grids land on identical faces, that the faces never move, and that a restart is exact.

**Two numerical fixes the fine target cells needed** (both in c6cbdfb):
- **Newton damping.** With the momentum scale at 1e22, one near-target cell whose flow reverses (n v ~ 1e23–1e24 through zero) damped every Newton update to ~1 %. The march stalled at dt ~ 1e-10 s, 2000 steps per iteration, ~30 min per iteration. `Sol2D momentumScale` is now 1e24 in EdgeSimulation; dt then reaches 1e3 s within ~60 steps.
- **Steady test.** The rate norm |du/dt| τ/u alone cannot certify steadiness on 0.02 mm cells. At a state 1e-9 from the fixed point in flux terms, conduction stiffness (χ∥/ds² ~ 1e19 /s) still shows ~1e-3. Now the plasma is also steady when a step of at least `steadyDt` (1e3 s) converges at its first Newton iteration. The ledger's dN/dt and power rows still gate convergence on conserved totals.

**Acceptance: two paths per case, CONVERGED (every row closed), RESTOL 1e-4, CLOSETOL 1e-3, plain Picard (ANDERSON 0, RELAX 0.5).**
- Production configuration: graded 240 cells, footprint gas mapping, separatrix-flux core deposit, gas 2.5 mm. Items 2 and 3 are below.
- `scripts/exhaust/edge-compare.ts` makes the comparison.

| case | path A (start) | path B (start) | T_t,peak eV | fuel /s | core leak /s | pumped /s | worst difference | iterations / wall |
|---|---|---|---|---|---|---|---|---|
| atoms χ 0.04 | valc/c04_cells240 (adaptive 240) | valc/c04_c240_mon2mm (the 6.3 h unconverged run) | 62.497 / 62.496 | 1.5965e21 / 1.5965e21 | 5.0979 / 5.0982e21 | 1.5965e21 | **0.01 % PASS** | 17 / 1617 s; 15 / 1237 s |
| atoms χ 0.10 | valc/c10c (Anderson, 13.0 eV) | valc/c10c_r10 (RELAX 1, 9.2 eV) | 0.791 / 0.791 | 5.3179e21 / 5.3179e21 | 1.0832e22 / 1.0832e22 | 5.3179e21 | **0.00 % PASS** | 30 / 2523 s; 29 / 2498 s |

- q⊥ peak, X-point q∥ and both λq agree to the same digits.
- The 11-26 pair differed by 12 % in fuel and 28 % in core leak. The 11-27 χ 0.10 pair had T_t 13.0 vs 9.2 eV; it is now one state.
- The new numbers differ from 11-26/27 mainly through the core-power deposit (item 3): χ 0.10 is now detached at 10 MW.
- Convergence is geometric: the residual falls ×0.58 per iteration at χ 0.04 and ~×0.7 at χ 0.10. With the plasma steady in 31 Sol2D steps, an iteration takes 60–80 s at 2.5 mm gas.

**Resolution row (target heat flux, extrapolated face vs last cell; tolerance 0.1).**
- Adaptive grids gave 0.29 (2 cm monitor floor) and 0.19 (2 mm floor) at χ 0.04, and 0.43 at χ 0.10.
- Graded grid at χ 0.04: 0.109 (120 cells), 0.082 (240), 0.062 (480). At χ 0.10: 0.063 (240).

**Cell-count study (χ 0.04, against 480 cells; all CONVERGED).**
- 240 cells: worst difference 1.2 % (T_t,peak); fuel −0.7 %, leak −0.3 %, q⊥ +0.3 %, λq fit +0.2 %.
- 120 cells: worst 4.5 % (leak); T_t +3.3 %.
- **Production: 240 cells.**

## 2026-11-28 — Item 2 FIXED: gas grid converged at 2.5 mm, after two mapping fixes (StoneLab-exhaust c6cbdfb, f2f1d3f)
**Diagnosis on a frozen plasma** (the converged χ 0.04 consistent state, one gas solve per resolution).
- The pumped flux and the core leak would not converge however fine the gas grid was. The plenum was not the cause.

| gas cell | 10 mm | 5 mm | 2.5 mm | 1.25 mm |
|---|---|---|---|---|
| pumped /s, centre mapping (as 11-26) | 1.70e21 | 1.66e21 | 1.45e21 | 1.26e21 |
| core leak /s, centre mapping | 0.92e22 | 1.06e22 | 2.01e22 | 2.53e22 |
| far-loss recycling deposited *inside the plenum* /s | 1.13e21 | 0.90e21 | 0.65e21 | – |
| pumped /s, footprint + plenum stop | 1.741e21 | 1.542e21 | 1.295e21 | 1.264e21 |
| core leak /s, footprint + plenum stop | 1.04e22 | 7.79e21 | 6.92e21 | 7.00e21 |

1. **The fan was porous to the gas.**
   - Each tube cell went to the one gas cell holding its centre. At the target the fan is ~1 cm wide with tubes 0.2–2 mm apart.
   - On grids finer than that, the plasma (collisionality, edge-tube absorption) sat only on the tubes' centre lines. The gas streamed through the gaps; the core leak rose 2.7×.
   - Fix, `mapping: "footprint"` (required in EdgeGasConfig): each tube cell's real poloidal extent is sampled (width dPsi/(R B_p) across, poloidal length along) and shared among the gas cells it covers, weights ∝ R summing to 1. A test checks the weights and that every hand-off still holds.
2. **Far-SOL recycling was deposited inside the pump plenum.**
   - The outward march from the outer tube ran up the plenum neck. It deposited ~1e21 /s, comparable to the whole pumped flux, at the plenum's back wall.
   - That share fell with the cell size.
   - Fix: the march stops at plena (`sideRecycleStop`). The far-SOL plasma reaches the vessel wall, not the inside of a pump duct.

**Coupled, converged** (χ 0.04 atoms, graded 240, separatrix-flux deposit; CONVERGED, RESTOL 1e-4):

| gas cell | 5 mm | 2.5 mm | 1.25 mm | 2.5 vs 1.25 |
|---|---|---|---|---|
| pumped = fuel /s | 1.860e21 | 1.5965e21 | 1.5707e21 | +1.65 % |
| T_t,peak eV | 60.67 | 62.50 | 61.20 | +2.1 % |
| core leak /s | 5.38e21 | 5.10e21 | 5.06e21 | +0.7 % |
| q⊥ peak MW/m² | 24.0 | 24.7 | 24.4 | +1.0 % |
| pump face Pa | 4.82 | 4.14 | 4.07 | |
| iterations / wall | 18 / 838 s | 17 / 1617 s | 17 / 4261 s | |

- **PASS: ≤3 % on the next halving.** `SPARC_LSN.neutralRes` is now 2.5 mm (265k gas cells).
- 1 cm and 5 mm are not converged: pumped is 16–18 % high at 5 mm.
- No local refinement was needed. A gas solve costs ~25 s at 2.5 mm and ~4 min at 1.25 mm.
- The driver's RES now defaults to the START's. It used to take the machine's, which silently put one 480-cell restart back on 1 cm; that run was killed and redone.
- ARC's 2 cm default is untouched and unvalidated. ARC is out of scope.

## 2026-11-28 — Item 3: core power deposited as the separatrix flux; X-point spike gone; q⊥ and λq tube-converged (StoneLab-exhaust c6cbdfb, 6166b2c)
**Diagnosis.** The X-point spike was poloidal, not radial.
- addCoreSources deposited P_div uniformly per unit *volume* of tube 0 above its X-point.
- A near-separatrix tube dwells at the X-point, where B_p → 0. With the volume form, 49.6 % of P_div landed within 10 cm of the X-point (0.03 mm tube); 56 % at 0.005 mm. The share grows as tube 0 narrows, which is the 6e9 → 2.3e10 W/m² trend of 11-26.

**Change: `coreDeposit: "separatrix-flux"`** (required in EdgePlasmaConfig; "volume" is legacy).
- Inside the separatrix, n, T and their ψ-gradients are flux functions. So q⊥ = n χ R B_p |dT/dψ| ∝ R B_p, through a side area 2πR (B_p/B) ds.
- The deposit per unit length is therefore ∝ R² B_p² / B: mostly outboard, 0.3 % within 10 cm of the X-point.
- Particles (fuel + core leak) follow the same weight.
- addCoreSources uses exact per-cell shares of a cumulative weight. The totals are P_div and fuel + leak to round-off, for any weight. A test checks |ΣP/P_div − 1| < 1e-12 and < 5 % near the X-point; the ledger's core-power and core-particle hand-off rows hold to 1e-13 on every run.
- **Radially it is still a boundary flux into tube 0.** A finite-volume boundary flux enters the first cell, and with the poloidal form fixed the profile converges (below).
- I did **not** add a radial spreading width. Any such width would be a free physics parameter, for example finite orbit width. Whether to add one is the user's decision.

**Tube-set study** (χ 0.04 atoms, production configuration; all CONVERGED).

| tubes (tube 0 band) | 8 (0–0.1 mm) | 11 (0–0.055 mm, production) | 16 (0–0.015 mm) | 11 vs 16 |
|---|---|---|---|---|
| q⊥ peak MW/m² | 23.73 | 24.68 | 25.47 | −3.1 % PASS |
| λq, fit on a common 0.1–1.5 mm grid (mm) | 0.640 | 0.637 | 0.644 | −1.0 % PASS |
| λq, fit over the tubes ≤ 1.5 mm (mm) | 0.521 | 0.495 | 0.456 | +8.5 % |
| λq, integral width (mm) | 0.464 | 0.411 | 0.355 | +15.6 % |
| X-point q∥, innermost tube (W/m²) | 3.01e9 @ 0.05 mm | 3.41e9 @ 0.03 mm | 3.95e9 @ 0.01 mm | |
| T_t,peak eV / core leak /s | 60.1 / 5.12e21 | 62.5 / 5.10e21 | 62.7 / 5.31e21 | −0.3 % / −4.0 % |
| (volume deposit, 11-26: q∥ tube 0 / q⊥ peak) | 6.0e9 / 42 | 9.6e9 / 44 | 2.3e10 / 68 | |

- The X-point q∥ profile agrees to 1–2 % at the depths the sets share: 0.15 mm 1.87/1.84/1.86e9; 0.5 mm 7.02/7.02/6.94e8; 1.3 mm 2.42/2.44/2.43e8. It rises smoothly to ~4e9 at the separatrix; there is no spike.
- The per-tube fit and the integral width move because they sample that near-separatrix rise differently, not because the profile moves. A per-tube fit is not tube-converged by construction.
- `edge-compare.ts` reports the common-grid fit (`lambdaGridMm`) next to it for comparisons.
- **Acceptance: peak q⊥ 3.1 % and λq (common grid) 1.0 % PASS. The per-tube fit (8.5 %) and integral width (15.6 %) FAIL** for that sampling reason.
- **The answer moved a lot.** Consistent sheath, χ 0.04: T_t,peak 95 → 62.5 eV, q⊥ peak 44 → 24.7 MW/m². χ 0.10 detaches: T_t,peak 0.79 eV, was 9–13 eV.
  - This is the deposit and the converged gas grid together. I did not separate them: the graded runs on the old physics were stopped.
  - Nothing here is compared with Lore yet. That needs n_sep 1–3e19, as noted on 11-26.

## 2026-11-28 — THE BASELINE (stonelab-runs/exhaust-sparc/baseline; StoneLab-exhaust f2f1d3f)
**Configuration** (baseline/run.sh sets every setting explicitly):
- SPARC LSN, atoms only, consistent sheath, P 10 MW, f_div 0.67, n_sep 1e20 held by the gas level (NSEPCTL gas), D = 10 χ, FAR 15 mm.
- Grid: graded 240 cells (a 0.2 mm, uniform share 0.5).
- Gas: 2.5 mm, footprint mapping, plenum stop. Core deposit: separatrix-flux.
- Solver: MOMSCALE 1e24, STEADYDT 1e3.
- Outer loop: **plain Picard, ANDERSON 0, RELAX 0.5**. Convergence: RESTOL 1e-4, CLOSETOL 1e-3, CONV_STREAK 2.

| case | start | iterations | wall | Sol2D steps (after it. 1) | 1st iteration | T_t,peak eV | fuel = pumped /s | core leak /s | q⊥ peak MW/m² | λq grid mm |
|---|---|---|---|---|---|---|---|---|---|---|
| χ 0.04 (11 tubes 0.03–2.5 mm) | start_c04 (= valc/c04_cells240) | 17 | 1483 s | 579 (496) | 455 s | 62.50 | 1.5965e21 | 5.098e21 | 24.68 | 0.637 |
| χ 0.10 (10 tubes 0.1–3.6 mm) | start_c10 (= valc/c10c) | 30 | 2234 s | 979 (868) | 535 s | 0.791 | 5.318e21 | 1.083e22 | 2.21 | – |

- Each case was reached by two paths that agree to ≤0.01 % (item 1).
- The baseline/run.sh rerun reproduces prod/c04_A and prod/c10_A **bit for bit** (state max relative difference 0.0). The wall clock differs with machine load: 1617 s vs 1483 s.
- Every ledger row is closed; the resolution row is 0.082 (χ 0.04) and 0.063 (χ 0.10).
- **Files:** ref_c04/ref_c10 .json/.ckpt.json/.log (the references); start_*.ckpt.json; history_*.tsv (per iteration: residual, change, Sol2D steps, steady, cumulative and per-iteration wall, fuel, leak, worst lag/balance, status; `history.sh LOG`).
- **Yardstick, for acceleration work** (nothing was accelerated here):
  - The residual falls geometrically, ×0.58 per iteration (χ 0.04) and ×0.7 (χ 0.10).
  - Every iteration after the first takes ~31 Sol2D steps and 50–80 s. The 31 steps are mostly the pseudo-time ramp from DT0 1e-6 s to STEADYDT 1e3 s (2^30): a cost per iteration independent of how far the plasma moves.
  - The first iteration (cold gas on the new grid) takes 455–535 s.
- **Acceptance for an accelerated run:** same run.sh with only the outer-scheme variables changed, then `edge-compare.ts ref_c04.json NAME.json` ≤ 1 %.

## 2026-11-30 — External comparison at 1e20, 10 MW: does not pass; the guessed far boundary controls χ 0.10 (runs in stonelab-runs/exhaust-sparc/ext, StoneLab-exhaust f2f1d3f, no code change)
**Setup.** Every run is the 11-28 baseline with only the named ENV changed (`ext/run.sh`, `ext/chain.sh`, `ext/launched.txt`), RESTOL 1e-4, CLOSETOL 1e-3. All numbers below are CONVERGED with every ledger row closed. The benchmarks are SOLPS-ITER calculations, not measurements.

**Against Lore 2024 Table 2 (outer-target maximum, FAR 15):**

| χ | T_e,t ours / Lore (eV) | q⊥ ours / Lore (MW/m²) | n_e,t ours / Lore (1e21) |
|---|---|---|---|
| 0.01 | 253 / 64.8 | 72.6 / 30.5 | 1.28 / 4.0 |
| 0.02 | 145 / 81.8 | 45.9 / 33.3 | 1.50 / 3.5 |
| 0.04 | 62.5 / 45.9 | 24.7 / 17.6 | 2.00 / 2.3 |
| 0.08 | 12.0 / 12.4 | 8.7 / 6.7 | 2.75 / 1.6 |
| 0.10 | 0.8 / 6.3 | 2.2 / 4.6 | 3.13 / 1.8 |
- Too steep in χ. The 0.08 temperature agreement is where the curves cross, not a pass (q⊥ +30 %, n_e +70 % there).

**Far boundary (the FAR decay length, a guess):**

| χ | FAR 15 | 20 | 25 | 50 | 150 | 500 | published |
|---|---|---|---|---|---|---|---|
| 0.10, T_e,t (eV) | 0.8 | 10.0 | 20.5 | 40.3 | 52.5 | – | 6.3 (Lore) |
| 0.10, q⊥ (MW/m²) | 2.2 | 7.4 | 10.5 | 14.6 | 16.6 | – | 4.6 |
| 0.10, power out of the far edge (MW of 6.7) | 4.49 | 3.62 | 3.00 | 1.59 | 0.55 | – | not stated |
| 0.04, T_e,t (eV) | 62.5 | – | – | 99.2 | 113 | 118 | 45.9 |
- χ 0.10 would need FAR between 15 and 20 mm; χ 0.04 would need FAR below 15 mm (T rises with FAR). No value tested matches both. Choosing one would be fitting. Closed failed from a cold jump; 500 mm is near-closed.

**χ 0.10 density scan, FAR 15 (target flux = ledger target recycling):**

| n_sep (1e20) | 0.45 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | 1.2 |
|---|---|---|---|---|---|---|---|
| T_e,t (eV) | 142 | 59 | 34 | 16 | 5.0 | 0.8 | 0.2 |
| target flux (1e23 /s) | 1.03 | 1.88 | 2.33 | 2.70 | 2.83 | 2.34 | 0.06 |
| T_e,OMP ours (eV) | 205 | 185 | 181 | 177 | 174 | 170 | 138 |
- Rollover at ~0.9e20 against ~1.12e20 (Lomanowski 2026 Fig. 4): 20 % low, at the edge of the ±20 % criterion, and moved by FAR.
- T_e,OMP from Lomanowski Fig. 4 (10 MW, χ 0.10; read by eye): ~157 at 0.6e20, ~140 at 0.8, ~127 at 1.0. Ours is +18, +26, +34 %: the density trend is too flat. χ 0.05 at 1e20: ours 200 vs ~176 (+14 %).
- Same tube as ours in both (theirs 0.1 mm from the separatrix), but their core fuelling differs (Γ_D,core scan; the paper says it lowers T_e,OMP by convection). Not yet separated. n_sep 0.3 not reached yet.
- **Second start:** n_sep 1.0 reached from the attached 0.9 state equals ref_c10 to 2e-5. So 0.8 eV is not a hysteresis artefact for these two paths.

**Single changes at χ 0.04 (baseline T_e,t 62.5 eV, q⊥ 24.7):** ghost sheath 59.0; tubes to 4 mm 74.1; D₂ on 75.7; old (volume) core deposit 86.1; P_sep 7.5 MW (5.0 MW to the leg) 33.1.
- Power share at χ 0.10: 5.5 MW to the leg gives 0.2 eV; 7.6 MW gives 4.3 eV (baseline 6.7 MW: 0.8). The published bracket is wide enough to move between detached and near-published.
- D₂ at χ 0.10: 0.8e20 with D₂ gives 10.3 eV (16.2 without). χ 0.10 at 1e20 with 300 K D₂ did NOT converge (atom residual 1.4e-3, D₂ lag 2e-2) and is not used.
- D₂ raises T_e,t at χ 0.04 and lowers it at χ 0.10 0.8e20.

**Structural gaps found in the code review (not fixed):** no private-flux region (text search of src/edge and the sol2d exchange code: the innermost tube has no inward neighbour); no parallel heat-flux limiter; atoms fixed at 3 eV with T_n,eff = min(3 eV, T_i); the public equilibrium's d_Rsep ~ -1.9 mm by the audit agent's calculation, against the 2 cm used by Lore / Lomanowski.

**Corrections to earlier entries**
- **11-27 "Sheath form decided".** The consistent fine run never converged, and both runs were on the adaptive grid. On the fixed graded grid, ghost and consistent differ by 6 % in T_e,t (59.0 vs 62.5), so "ghost moves toward consistent under refinement" and the threefold gap were adaptive-grid results. "The grid keeps moving" as the cause of the 6.3 h stall was not shown.
- **Lore fuelling.** The "~4e21 /s at 1.4 Pa" for Lore's pump (11-22 era) is not supported by the paper, per the audit agent; I have not found it in the text. "SPARC runs at 15–18 Pa" (11-18) is a strike-point patch average; the pump chamber is ~1.6 Pa (agent, not checked by me).
- **Pump.** The page said the baseline is pumped 15x faster than the papers. Per pascal, the 3 eV atoms are pumped ~15x *slower* in nuclei than 300 K D₂ (3.9e20 vs 5.9e21 nuclei/s/Pa).
- **11-27 ARC line.** The three ARC runs were stopped on 30 Nov at the user's request, unconverged (last iterations 110, 109, 42; NOT steady, 8 rows open). No consistent-sheath ARC result exists.
- **Runs not previously logged (able-ada's handoff; checked in the logs):** val/p_cold converged only at the old tolerances (lag 1.5e-3, resolution row 0.36), T_t0 33.0. 2d-v3/mol_chi0.01 (T_t0 297) and mol_chi0.10 (T_t0 10.1; lag 6.4e-3) also passed only the old CLOSETOL 1e-2. All predate the sheath and grid changes; do not quote.
- The driver's defaults are still RESTOL 1e-3 / CLOSETOL 1e-2; acceptance runs set 1e-4 / 1e-3 explicitly. Left unchanged.

**Process.** Four first-batch runs (chi001, s04_farclosed, n03_c04, n03_c10) jumped too far from their start state and were still on their first iteration after 2.5–3 h (level factor 2e-7 to 0.4, NOT steady); stopped and redone in steps. Verdict: the model is not validated against published SPARC results. Next code, in order: real-wall tubes / published equilibrium (removes FAR), private-flux region, neutral energy, flux limiter (off by default).

## 2026-12-01 — Physical far boundary (simple-SOL width) and consistency checks: χ 0.04 matches Lore, the χ trend is still too steep (StoneLab-exhaust e5c2aa0; runs in stonelab-runs/exhaust-sparc/ext)
**Code.** `far: {kind: "simple-sol"}` (driver `FAR=simple`, off by default) replaces the guessed FAR decay length with λ = √(D L_sh / c_s). L_sh is the connection length of the field line midway between the fan's outer edge and the outboard-midplane wall (11.6–12.4 m here). c_s is from the outer tube's upstream T_e + T_i, updated every iteration and exact on restart. A new ledger lag row covers it. The test is on the ARC fixture; 64/64 edge+neutrals tests pass.

**Placement.** On the public PRD wall, tubes reach the outer target out to 4 mm (the midplane wall gap is 7.4 mm). 5–6 mm tubes end on the baffle (L ≈ 12 m) and 8 mm+ on the main wall. So the physical domain edge is ~4 mm, not the baseline 2.5 mm. At χ 0.04 the 2.5 mm domain gives T_e,t 10.5 eV and the 4 mm domain 43.6 eV, so the result depends strongly on domain width.

**All χ on the 4 mm domain, FAR=simple, 1e20, 10 MW (converged, all rows closed; Lore Table 2 outer-target max):**

| χ | λ_far (mm) | T_e,t ours / Lore (eV) | q⊥ ours / Lore (MW/m²) | n_e,t ours / Lore (1e21) | far loss (MW of 6.7) |
|---|---|---|---|---|---|
| 0.01 | 3.9 | 213 / 64.8 | 61.3 / 30.5 | 1.25 / 4.0 | 0.54 |
| 0.02 | 5.1 | 111 / 81.8 | 37.0 / 33.3 | 1.51 / 3.5 | 1.26 |
| 0.04 | 6.9 | 43.6 / 45.9 | 18.8 / 17.6 | 2.19 / 2.3 | 2.57 |
| 0.05 | 7.6 | 19.4 / – | – | – | 3.31 |
| 0.08 | 9.5 | 0.4 / 12.4 | 1.7 / 6.7 | 2.45 / 1.6 | 4.66 |
| 0.10 | 11.0 | 0.2 / 6.3 | 0.9 / 4.6 | 0.07 / 1.8 | 4.51 |
| 0.10, 0.8e20 | 10.6 | 1.6 / 6.3 (1e20) | 2.6 / 4.6 | 2.82 / 1.8 | 4.41 |
- χ 0.04 is within 5–7 % on all three. That is again a crossing: from χ 0.01 to 0.08 ours spans 213 → 0.4 eV, Lore's 65 → 12.
- The far loss rises from 8 % to 70 % of the leg power, and 96–98 % of it leaves the main SOL above the X-point (`diag/farwhere.ts`). The outer tube is at 44–64 eV upstream. In SOLPS, power crossing the 4 mm surface still reaches baffle/target structures that our grid lacks, so the high-χ collapse is at least partly a domain artefact.
- χ 0.10 at 1e20 sits in a fuelling run-away (fuel 2.3e22 /s, target flux 0.08e23 /s). Do not quote it beyond "collapsed".
- The low-χ side is too hot by 35–230 %. The candidates are the missing ion flux limiter (T_i,u 628 eV at χ 0.01) and the missing private-flux region.

**Consistency checks (no experiment; `diag/consistency.ts` on converged runs):**
- Ion conductive flux / free streaming: 1.0–2.5 (SOLPS caps at 0.5). The worst point is upstream, 25–33 m from the target. Electrons are at 0.09–0.17 (cap 0.15).
- Total pressure target/upstream: 0.80–0.86 attached, 0.80 at 5 eV, 0.44 at 0.8 eV. SOLPS (Lomanowski Fig. 3a) has 1.1–1.3, ~1.0 and ~0.6. With D₂ ours gives 1.17, a gain that is not explained.
- ν* 4–13. Kn at the target 0.5–8, so fluid closure is marginal at the target for the hot cases.
- Fixed 3 eV atoms pull T_i from 14 to 3 eV in the last cm while T_e stays at 62 eV (ref_c04).
- Hermes-3 slab rerun is identical to 11-14 (n_u decay 8.28 vs 8.53 mm, T_e,u 24.9 vs 25.8 eV, Γ_t 37.8 vs 33.5).

**Other.** n06_c04 (30 Nov chain) converged: T_e,t 213 eV at 0.6e20, χ 0.04.

**Verdict.** Still not validated. The physical boundary fixes one point (χ 0.04) without a tuned number, but not the χ trend. Next, in order:
1. Ion and electron flux limiter, and atoms at T_i (all off by default).
2. Baffle-ending tubes for 4–7.4 mm.
3. TCV-X21 with the current model (measurements).
