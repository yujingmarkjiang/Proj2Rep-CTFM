# Does motion in a chest CT acquisition carry information about airflow obstruction?

**Proposed primary question.** Among adults referred for chest CT, does adding the scanner's projections *before respiratory-motion correction* improve prediction of independently measured post-bronchodilator airflow obstruction beyond a thoracic radiologist's assessment and a model of the reconstructed images from that same acquisition?

A patient who struggles to sustain a breath hold could produce a reproducible physiological signal. A table vibration, a swallow or a reconstruction artifact could produce a similar pattern. These are competing explanations. The scientific result is the difference in predictive performance after measuring those alternatives. Visual and quantitative emphysema assessments already diverge in some patients. The proposed contribution is the within-acquisition test of projection information, with motion measured independently. [COPDGene study of visual and quantitative discordance](https://pmc.ncbi.nlm.nih.gov/articles/PMC8106452/)

## Paired acquisition and reference measurements

- Enroll consecutive adults undergoing clinically indicated noncontrast chest CT. Retain motion-degraded and reader-nondiagnostic examinations in the enrollment denominator. Collect quality-controlled post-bronchodilator FEV1 and FVC during the same stable clinical episode, targeting the same day and recording the elapsed time and intervening treatment. The prespecified binary endpoint is measured FEV1/FVC below 0.70. Also analyze the continuous ratio and a lower-limit-of-normal sensitivity endpoint.
- Preserve the earliest accessible detector samples read-only, their view angles, timestamps, table positions, detector calibration and correction history. Save the ordinary clinical reconstruction. Where vendor access permits, also produce two reconstructions from the same exposure with identical kernel, slice geometry, dose and denoising settings, changing only the motion-correction setting. Record exactly where the research projection stream branches off. A site with unknown motion-correction history can contribute to engineering work and a separately reported exploratory stratum.
- Obtain a synchronized respiratory belt trace or external optical motion trace, technician-recorded breath-hold interruptions, and independent ratings of respiratory motion, gross body movement, streaks and image interpretability. Track coaching, scanner, dose, reconstruction kernel and slice thickness. These variables enable tests of competing explanations. Acquiring additional patient scans solely to introduce motion is unnecessary.
- Have three thoracic radiologists independently estimate the probability of the **same physiological endpoint**, record visible emphysema and airway disease, and grade confidence and quality. Blind readers to spirometry and algorithm scores. Define the reader-negative subgroup before data collection, for example at least two readers reporting neither visible emphysema nor airway disease. Retain the full cohort for the primary analysis.

## Comparisons that could disprove the hypothesis

| Same-patient comparison | What it tests |
|---|---|
| Clinical covariates alone, then covariates plus blinded reader probabilities | How much routine human interpretation adds |
| Reader and clinical inputs plus a reconstruction encoder | The strongest comparison available from the ordinary image and human assessment |
| The preceding model plus the pre-motion-correction projection encoder | **Primary incremental test** of acquisition-domain information |
| Matched reconstruction models with motion correction off and on | Whether that particular correction changes usable information |
| Acquisition settings and independently measured motion alone | Whether scanner protocol, coaching or breath-hold behavior can account for the apparent gain |
| Static and moving lung phantoms of known density, plus motion-stratified human results | Whether predictions respond to movement when phantom structure is fixed, and whether the human result depends on severe artifact |

For a projection-domain foundation model, encode short blocks of adjacent views with their projection angles and table positions. Pretrain by predicting withheld detector regions and neighboring views. Use the recorded measurements as reconstruction targets so the pretraining objective does not demand a cosmetically clean image. Read out an obstruction probability and a separate acquisition-quality score. Test whether access to the synchronized motion trace explains any gain before attributing the signal to tissue.

Fit all preprocessing, probability calibration, thresholds and fusion weights on development patients. Keep all views, dose simulations and reconstructions for each person together. Compare capacity-matched image and projection branches under the same training budget. Freeze the models before evaluating an external scanner/site. The primary estimate is the paired change in Brier score between the projection-augmented and image-plus-reader models, with patient-level bootstrap intervals and site-specific results. Establish a worthwhile improvement and the required number of endpoint events using a development pilot before locking the external cohort. Report calibration, AUROC, and paired sensitivity at a development-fixed specificity. Report coverage and failures by quality stratum.

A gain concentrated in poor breath holds and reproduced by the motion-only model supports a **functional or acquisition cue**. Evidence for lung structure beyond routine interpretation would require a gain on externally held-out high-quality scans, a gain in the reader-negative subgroup, and stability across scanner protocols and controlled phantom movement. If correction improves performance, report that direction as a finding. A model can outperform readers at estimating physiology without demonstrating that a reader overlooked a visible lesion.

## Engineering feasibility in this workspace

The importer accepts classic single-frame CT images and Mayo DICOM-CT-PD projection exports. Its primary output preserves the decoded integer samples in their stored DICOM row/column layout, together with per-instance source and sample hashes. The importer applies no motion correction, denoising, interpolation, HU conversion or intensity normalization to this array. Rescale parameters and upstream projection flags are recorded separately. Slice order follows physical position when an affine stack can be established. Irregular image geometry is recorded and retained for native-sample work. Proprietary vendor binaries and enhanced multiframe CT need separate readers.

The available public pilot covered 12 of 11,072 full-dose chest projection views from TCIA participant C002. All 565,248 decoded samples agreed exactly with their original DICOM planes. All sampled views report upstream beam-hardening, gain, dark-field, flat-field, bad-pixel and scatter correction, plus a log transform. Source motion-correction status is unknown. These views demonstrate ingestion; they cannot establish fully uncorrected acquisition, whole-scan motion or disease detection. The archive's full-dose and simulated reduced-dose series represent a dose comparison, not a motion-correction pair. [TCIA collection](https://www.cancerimagingarchive.net/collection/ldct-and-projection-data/) · [Format manual](https://www.cancerimagingarchive.net/wp-content/uploads/DICOM-CT-PD-User-Manual_Version-3.pdf) · Exact public instances and license

A separate public OSIC chest series supplied 30 reconstructed slices. All 7,864,320 decoded pixels matched the source. The optional NV-Reason-CT encoder ran on a separate HU-calibrated copy and exactly reproduced the project's previous 23,040 image features. The scans come from different people and datasets. This pilot contains no paired projection, human-reader assessment and obstruction reference for the same person. Verification

On the same OSIC reconstruction, shifting every slice by 2.61 mm changed the embedding by 3.72% in relative L2 norm. Alternating the shift direction every four slices changed it by 3.53%. The roughly equal responses show why a rigid-position control belongs in the study. These were deterministic image-copy perturbations on one participant. Actual breathing motion during acquisition changes individual projections and requires a physical phantom or synchronized patient motion reference. Perturbation results · [Reproduction script](../scripts/ct_motion_stress.py)

### Use the importer

From the project root, choose a fresh output directory. This command preserves the as-exported samples. The original DICOM files retain the complete scanner headers.

```bash
.venv/bin/python scripts/ingest_ct_device.py \
  --dicom-dir data/raw/public/ctpd_chest_pilot/C002 \
  --output-dir /tmp/copd_projection_bundle
```

For a reconstructed chest series, add `--embed-chest --device cuda:0` to also generate the image embedding. A mixed DICOM export requires `--series-uid UID`. The manifest records the output domain, stored layout and any geometry issue. The projection path exports native input for research. The existing obstruction head requires spirometry.

The public projection data are credited to McCollough, Chen, Holmes, Duan, Yu, Leng and Fletcher (2020), distributed by TCIA under CC BY 4.0, with support from NIBIB grants EB017095 and EB017185. [Dataset DOI](https://doi.org/10.7937/9npb-2637)
