---
title: "Street-level greenery, sky and built density in Singapore: a reproducible baseline and a perception-survey design"
author: "Wenjie Luo (independent personal project; not affiliated with the Singapore-ETH Centre or NUS Urban Analytics Lab)"
date: "November 2026 (working paper, not peer reviewed)"
---

## Abstract

We ask how street-level visual features vary with built density in Singapore,
and how one would test whether greenery makes density feel less crowded.

* **Reproduction.** We re-segmented <!--n:agree_n-->477<!--/n--> KartaView
  images from the open Global Streetscapes dataset with Mask2Former (Mapillary
  Vistas). The provided green view index (GVI) was reproduced with Lin's CCC
  <!--n:agree_gvi_gs_vs_m2f_ccc-->0.993<!--/n--> and the sky view index (SVI)
  with <!--n:agree_svi_gs_vs_m2f_ccc-->0.999<!--/n-->.
* **Model sensitivity.** A SegFormer/Cityscapes model agrees on GVI and SVI
  but less so on building share (CCC
  <!--n:agree_building_share_gs_vs_segf_ccc-->0.863<!--/n-->).
* **Coverage.** Global Streetscapes covers only a ~2.4 km window of
  Singapore. We therefore also segmented an island-wide sample of
  <!--n:isl_images-->2,580<!--/n--> public KartaView photos.
* **Density link.** Planned floor-area intensity from the URA Master Plan 2019
  is associated with more building façade in view and with less greenery.
  The adjusted GVI slope per unit log intensity is
  <!--n:win_gvi_adjusted_b-->-0.113<!--/n--> in the dataset window (mixed
  model) and <!--n:isl_gvi_adjusted_b-->-0.053<!--/n--> island-wide. Park
  land confounds this strongly, the window result depends on image weights and on
  whether undeveloped reserve land is controlled for, and density explains little held-out variance.
* **Survey design.** We specify a pairwise-comparison survey with Bradley–Terry
  scoring and a simulated power analysis. No responses have been collected.

## 1. Introduction

High-density housing is central to Singapore's land-use strategy. Whether it
*feels* dense depends partly on what people see at street level: trees, sky,
façades. Street-view imagery with semantic segmentation has become the
standard way to measure that view at scale (e.g. GVI and SVI). Large open
datasets such as Global Streetscapes (Hou et al., 2024) now ship these
measures pre-computed.

Before such measures are linked to density or used to pick survey stimuli,
three questions matter. Can we reproduce them? How sensitive are they to the
model? How do they relate to density once obvious confounders are handled?
This note answers the first two directly. It gives a cautious, confounder-aware
answer to the third. For the perceptual question that images alone cannot
answer, it designs (but does not run) a survey.

## 2. Data

**Global Streetscapes.** We retrieved all Singapore rows from the Hugging Face
release (CC BY-SA 4.0) with DuckDB HTTP range reads: segmentation pixel
counts, GVI/SVI, contextual labels, perception predictions and OSM road
attributes. There are <!--n:gs_sg_images-->22,327<!--/n--> images. All of them
lie in one ~2.4 × 2.4 km box, covering parts of Tanglin,
Queenstown and Bukit Timah. Mapillary images need a token and were not
downloaded. KartaView images are public.

**Island-wide KartaView sample.** We queried the public KartaView API on a
1 km hexagonal lattice with a 500 m search radius. That returned
<!--n:isl_api_photos-->12,804<!--/n--> unique photos. We kept those taken
08:00–17:59 local time, in 2015 or later, and non-panoramic, then took at most
two per 250 m cell from distinct sequences, and downloaded
<!--n:isl_downloaded-->2,580<!--/n-->, all of which were segmented
(<!--n:isl_images-->2,580<!--/n--> photos in <!--n:isl_cells-->1,868<!--/n--> cells and
<!--n:isl_pas-->53<!--/n--> planning areas).

**Density proxies** come from data.gov.sg under the Singapore Open Data
Licence:

* URA Master Plan 2019 Land Use, with parcel GPR and land-use class;
* HDB Existing Building footprints.

We did not use OSM footprints, to avoid mixing ODbL and CC BY-SA in
redistributed derived tables.

## 3. Methods

**Segmentation.** We ran inference only, on 1280×720 thumbnails in fp16
(GTX 1650, 4 GB). Two models were used:
`mask2former-swin-large-mapillary-vistas-semantic` (65 classes, identical to
the dataset's label set) and `segformer-b2-finetuned-cityscapes` (19 classes).
GVI = vegetation / all pixels and SVI = sky / all pixels, following the
dataset's definition (its denominator includes ego-vehicle pixels). Building
share = (building + wall) / all pixels. Agreement is summarised with Pearson's
r, Lin's concordance correlation coefficient (CCC), mean absolute error and
Bland–Altman limits.

**Spatial unit and density.** We used a 250 m square grid in SVY21. The GFA
intensity of a cell is Σ(GPR × parcel area) / cell area. Landed-housing
parcels ("LND", which have no numeric GPR) are assigned 1.4; a sensitivity run
excludes them. Park/open-space share counts the land-use classes PARK and OPEN SPACE
only; RESERVE SITE (use not yet decided) enters as a separate sensitivity covariate. Parcels with GPR "EVA" or "SDP", parks and roads contribute
zero. Covariates: park/open-space, residential and road land shares, and HDB
footprint coverage.

**Models.**

* *Tier A* (dataset window, provided attributes): image-level linear mixed
  models with a random intercept per cell. Fixed effects are log(1 + GFA
  intensity), land-use shares and image covariates: walking vs driving
  platform, source, side view, major road and year. Robustness checks are
  image-level OLS with cell-clustered SEs and the no-landed variant.
* *Tier B* (island-wide, our values): image-level OLS with SEs clustered by
  2 km block. A sensitivity run drops <!--n:isl_reuploads-->114<!--/n--> photos that repeat another photo's
  timestamp and coordinates and <!--n:isl_non_street-->77<!--/n--> tunnel, covered-car-park, indoor or unusable photos.
* *Both tiers:* cell-level OLS feature sets were compared by spatially blocked
  5-fold CV (whole 500 m or 2 km blocks held out, 10 fold assignments). We
  report residual Moran's I on 6-nearest-neighbour weights with permutation
  p-values.

**Survey instrument.** A static web page shows two scenes and asks which
"feels less crowded". The stimuli are <!--n:n_stimuli-->40<!--/n-->
face/plate-blurred scenes stratified by density quartile × GVI tertile. Each
respondent gets 20 trials, including one swapped repeat. The planned analysis
has two stages:

1. Bradley–Terry scores (Hunter's MM algorithm with a weak prior), with
   TrueSkill as a check.
2. OLS of the scene scores on z(GVI), z(SVI) and z(density), with inference at the
   scene level.

Power was estimated by simulating that pipeline without the z(SVI) term. GVI and SVI
are negatively correlated across the 40 scenes, so the planned regression with both
terms has less power for GVI than the simulated one.

## 4. Results

**Reproduction and model sensitivity.** Against the dataset values, our
Mask2Former run gives CCC <!--n:agree_gvi_gs_vs_m2f_ccc-->0.993<!--/n--> for
GVI (MAE <!--n:agree_gvi_gs_vs_m2f_mae-->0.012<!--/n-->),
<!--n:agree_svi_gs_vs_m2f_ccc-->0.999<!--/n--> for SVI and
<!--n:agree_building_share_gs_vs_m2f_ccc-->0.973<!--/n--> for building share.
SegFormer gives <!--n:agree_gvi_gs_vs_segf_ccc-->0.981<!--/n-->,
<!--n:agree_svi_gs_vs_segf_ccc-->0.991<!--/n--> and
<!--n:agree_building_share_gs_vs_segf_ccc-->0.863<!--/n--> respectively, with
a building-share bias of
<!--n:agree_building_share_gs_vs_segf_bias-->+0.027<!--/n-->. GVI and SVI are
therefore robust to model choice. Building share is model-specific and should
not be pooled across models.

![Agreement between provided and re-computed indices (477 images).](figures/agreement.png)

**Density, Tier A** (<!--n:win_images_used-->22,104<!--/n--> images,
<!--n:win_cells-->110<!--/n--> cells).

* *Building share.* The adjusted mixed-model slope on log(1 + GFA intensity)
  is <!--n:win_building_share_adjusted_b-->+0.078<!--/n-->
  <!--n:win_building_share_adjusted_ci-->[+0.050, +0.107]<!--/n-->.
* *GVI.* The slope is <!--n:win_gvi_adjusted_b-->-0.113<!--/n-->
  <!--n:win_gvi_adjusted_ci-->[-0.168, -0.058]<!--/n-->, and
  <!--n:win_gvi_adjusted_ols_clustered_b-->-0.089<!--/n--> <!--n:win_gvi_adjusted_ols_clustered_ci-->[-0.177, -0.000]<!--/n--> when images rather than cells carry
  equal weight. With reserve-site share as an extra control the two become
  <!--n:win_gvi_adjusted_reserve_b-->-0.089<!--/n--> <!--n:win_gvi_adjusted_reserve_ci-->[-0.147, -0.031]<!--/n--> and <!--n:win_gvi_adjusted_reserve_ols_clustered_b-->-0.022<!--/n--> <!--n:win_gvi_adjusted_reserve_ols_clustered_ci-->[-0.108, +0.065]<!--/n-->.
  The negative GVI association in the window is thus not robust to
  weighting once undeveloped land is held constant.
* *SVI.* No clear association: <!--n:win_svi_adjusted_b-->-0.000<!--/n-->
  <!--n:win_svi_adjusted_ci-->[-0.030, +0.030]<!--/n-->.
* *Out of sample.* Density alone explains
  <!--n:win_building_share_cv_density-->0.28<!--/n--> of held-out variance in
  building share but only <!--n:win_gvi_cv_density-->0.13<!--/n--> in GVI.
  Land-use and image controls raise GVI to
  <!--n:win_gvi_cv_density_controls-->0.36<!--/n-->; the image controls alone reach <!--n:win_gvi_cv_view_controls-->0.32<!--/n-->.
* *Park confounding.* Density and park share correlate at
  r = <!--n:win_corr_park-->-0.56<!--/n-->.

**Density, Tier B** (<!--n:isl_images-->2,580<!--/n--> images). The adjusted
slopes are <!--n:isl_building_share_adjusted_b-->+0.067<!--/n-->
<!--n:isl_building_share_adjusted_ci-->[+0.041, +0.094]<!--/n--> for building
share, <!--n:isl_gvi_adjusted_b-->-0.053<!--/n-->
<!--n:isl_gvi_adjusted_ci-->[-0.081, -0.024]<!--/n--> for GVI and
<!--n:isl_svi_adjusted_b-->-0.017<!--/n-->
<!--n:isl_svi_adjusted_ci-->[-0.051, +0.017]<!--/n--> for SVI. Dropping repeated and non-street
photos gives <!--n:isl_building_share_adjusted_clean_b-->+0.066<!--/n-->, <!--n:isl_gvi_adjusted_clean_b-->-0.056<!--/n--> and <!--n:isl_svi_adjusted_clean_b-->-0.018<!--/n-->. In blocked CV,
density alone reaches R² <!--n:isl_building_share_cv_density-->0.11<!--/n-->
for building share and <!--n:isl_gvi_cv_density-->0.01<!--/n--> for GVI.
With one or two photos per cell, the slopes are well-estimated, but density
predicts any single street view poorly. Residual Moran's I remains positive
(GVI <!--n:isl_gvi_moran-->0.11<!--/n-->), which is why SEs are clustered and
CV holds out whole 2 km blocks.

![Cell mean GVI against planned floor-area intensity, coloured by park share.](figures/density_gvi.png)

**Softened-density candidates.** These are top-quartile-intensity cells that
are greener than predicted (Tier A: from density plus image-composition
controls; Tier B: from density alone): <!--n:win_soft_n-->15<!--/n--> of
<!--n:win_soft_hi-->28<!--/n--> in Tier A and <!--n:isl_soft_n-->110<!--/n--> of
<!--n:isl_soft_hi-->467<!--/n--> in Tier B (the latter also requiring
median-or-better sky view). The counts carry no evidence themselves: about half of any
group lies above a fitted line, and <!--n:isl_soft_indep-->118<!--/n--> Tier B cells would pass if the two filters
were unrelated. They are listed for visual inspection as possible
design precedents. They are not established precedents.

**Survey power (simulated).** With a scene-level SD of 0.5 and 20 pairs per
respondent, an effect of 0.35 logit per SD of GVI is detected with probability
<!--n:power_e35_n50_s05-->96%<!--/n--> at 50 respondents and
<!--n:power_e35_n100_s05-->95%<!--/n--> at 100. At β = 0.2, power is
<!--n:power_e20_n100_s05-->57%<!--/n--> at 100 and
<!--n:power_e20_n200_s05-->66%<!--/n--> at 200 respondents. The false-positive rate
under β = 0 is <!--n:power_e00_n100_s05-->1%<!--/n--> at 100 respondents. With 200
simulated studies per cell, each figure is uncertain by up to about ±7 points. Power
grows only slowly with respondents. Scene-level appeal is shared by everyone, so
with 40 scenes it is the binding constraint, and at a scene-level SD of 1.0
even β = 0.35 reaches only <!--n:power_e35_n100_s10-->49%<!--/n--> at 100
respondents. The practical implication is to enlarge the stimulus set before
recruiting more people. Simulating larger stimulus sets is the next step.

![Simulated power of the planned two-stage analysis.](figures/power.png)

## 5. Limitations

* *Coverage and selection.* Global Streetscapes covers one 2.4 km window of
  Singapore. KartaView imagery is crowdsourced dashcam footage concentrated on
  roads; one fleet-mapping account took <!--n:gs_kv_top_account-->83%<!--/n--> of the dataset's KartaView photos here.
  The island-wide sample has at most two images per cell, and it was not screened for
  tunnels or car parks before the main models were fitted.
* *Density measurement.* GPR is a planning control, not built floor area. The
  landed-housing GPR of 1.4 is an assumption. "EVA" and "SDP" parcels (schools, civic
  uses, but also some residential land) are treated as zero.
* *Confounding.* Park land, road hierarchy, capture year and camera all
  co-vary with density. The models are associational.
* *Segmentation.* We used thumbnails rather than full-resolution images.
  Building share is model-dependent.
* *Perception.* The dataset's perception scores are model predictions trained
  on Place Pulse, not Singaporean respondents, and our survey has not been run.

## 6. Ethics note

No human-subject data were collected. Any deployment of the survey requires
institutional ethics approval, informed consent and anonymous data handling
(protocol §7). The demo page transmits nothing. Imagery is CC BY-SA 4.0
volunteered content. Survey stimuli are restricted to photos the platform
reports as face/plate-blurred, and derived tables contain no images or
personal data.

## References

* Hou Y, Quintana M, Khomiakov M, Yap W, Ouyang J, Ito K, Wang Z, Zhao T,
  Biljecki F (2024). Global Streetscapes — a comprehensive dataset of 10
  million street-level images across 688 cities for urban science and
  analytics. *ISPRS J. Photogramm. Remote Sens.* 215:216–238.
* Hunter DR (2004). MM algorithms for generalized Bradley–Terry models.
  *Annals of Statistics* 32(1):384–406.
* Herbrich R, Minka T, Graepel T (2007). TrueSkill: a Bayesian skill rating
  system. *NeurIPS 19*.
* Cheng B, Misra I, Schwing AG, Kirillov A, Girdhar R (2022). Masked-attention
  mask transformer for universal image segmentation. *CVPR*.
* Xie E, Wang W, Yu Z, Anandkumar A, Alvarez JM, Luo P (2021). SegFormer.
  *NeurIPS 34*.
* Lin LI (1989). A concordance correlation coefficient to evaluate
  reproducibility. *Biometrics* 45(1):255–268.
