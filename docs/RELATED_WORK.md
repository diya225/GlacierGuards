# Comparison with published work (updated 2026-12-06)

Status of each source: **read** = full text or the key sections read by Claude from the PDF; **abstract only** = only the text the owner pasted; **not read** = never opened. Numbers are quoted as the papers state them; the metrics are different quantities, so the IoU values below must not be ranked against ours without the caveats in the right-hand column.

| Paper (status) | Inputs | Model | Labels | Test on unseen lakes? | Reported result | Cloud test | Outbursts |
|---|---|---|---|---|---|---|---|
| **GlacierGuards (this work)** | S1, S2 indices, GLO-30 terrain, 10 m | U-Net, EfficientNet-B3 | GLOID polygons (model product), no hand drawing | **Yes:** 6 held-out lakes and 50 independent lakes against the Third Pole manual inventory | Mean target IoU 0.832 +- 0.010 (3 seeds, 50 lakes) | **Yes** (simulated) | 4 events, mixed |
| **Adhikari, Regmi, Shrestha**, arXiv:2512.24117, preprint (read) | S1 only (20 m) + DEM | U-Net, EfficientNet-B3 | 244 hand-drawn masks, 4 Nepal lakes | No: metrics are validation on the training lakes | IoU 0.9130 (validation) | No | None tested |
| **Abdrash**, CryoSentinel, EarthArXiv preprint, May 2026 (read) | S1 + S2 (12 bands) + GLO-30 DEM | TerraMind-1.0 Large foundation model + UperNet | Kumar and Vijay 2022 inventory (manual with QC) | Yes, spatial-block split (17 km blocks) inside the Almaty region | Validation IoU 0.9557; held-out test IoU 0.8918 (0.9082 after dropping 7 chips judged mislabelled) | No | None |
| **Qu et al. 2025**, J. Hydrology: Regional Studies 60:102578 (read) | S1 only, single band, 256 px tiles | U-Net (chosen over D-LinkNet and ResNet) | Visual interpretation | Not stated for South Lhonak | IoU 0.984 to 0.986 in three sub-regions of terrestrial lakes (not South Lhonak); South Lhonak area 1.12 km2 (2016) to 1.63 km2 (2023) | No | Analyses the 2023 outburst; no detection test |
| **Ali et al. 2025**, Remote Sens. Applications: Society and Environment, doi 10.1016/j.rsase.2025.101579 (abstract only) | S1, S2, PlanetScope; RGB, NIR, NDWI, SAR coherence | U-Net | Inventory of Wang et al. (2020) | "Three test regions" (details not read) | Overall accuracy 89% | Claims robustness to cloud and shadow; no test seen | None |
| **Pathak et al. 2025**, Scientific Reports 15:36619 (read) | S1, S2, SRTM; Planet in a second run | Random forest, pixels | 2022 inventory, 950 non-lake points | A random 80/20 split of sample points; no unseen-lake test described | Accuracy 93.69%, 94.44% with Planet (precision 0.94, recall 0.92) | No | None |

## What this means for the novelty claim
- **Not new:** a U-Net with EfficientNet-B3 on Himalayan lakes (Adhikari and others), fusing Sentinel-1, Sentinel-2 and terrain for lake segmentation (CryoSentinel, Pathak, Ali), or U-Net lake mapping at South Lhonak (Qu et al.). Avoid "first" claims.
- **CryoSentinel is the closest competitor** (same three data types, held-out test, Himalaya-adjacent region). It is a non-peer-reviewed preprint by a single author, and its numbers are on different lakes, labels and regions, so a direct IoU comparison is not valid.
- **What we can say is distinctive, subject to a final literature check:**
  1. training labels are not hand drawn (GLOID polygons) yet the model is tested against a different, manual inventory;
  2. a 50-lake independent test across several Himalayan sub-regions, with confidence intervals, size classes and paired significance tests against baselines (forest, thresholds, single sensors);
  3. a cloud stress test and three training seeds (none of the papers above reports either);
  4. outburst-detection case studies reported with baselines and negative results.
- **Do not copy:** CryoSentinel's validation IoU of 0.9557 and ours are not comparable; neither is Adhikari's 0.9130 (validation on training lakes). If cited at all, say "reported under different protocols".

## Facts that affect other parts of the project
- **Trigger of the 2023 South Lhonak outburst is disputed in the sources we hold.** Qu et al. 2025 conclude that a transient ice and rock avalanche generated surge waves that overtopped the dam; Zhang et al. 2024 (Landslides) describe a lateral moraine collapse. Do not state either as established; say "reported triggers differ".
- Qu et al. report the lake at 1.63 km2 in 2023 from Sentinel-1 U-Net; ours is about 1.4 to 1.7 km2 in 2023 before the outburst and the manual inventory gives 1.68 km2 (2022). Consistent.

## Still to do
- Read the rest of Ali et al. 2025 (results table, test regions, cloud claims).
- Optional: Wu et al. 2020; Kaushik et al. 2022 (GLNet; Pathak et al. quote accuracy 0.98 for it); Aggarwal 2024 (DeepLabv3+ on Sentinel-2, cited by CryoSentinel); the Residual-attention U-Net++ paper (GNEST); Zhang et al. 2024 (Landslides) is already in the repo.
- Search once more for 2026 papers using S1+S2+DEM U-Net with an independent test before writing "to our knowledge".
- Confirm each paper's reference details (volume, pages) before citing.
