# CT encoder provenance and benchmark audit

Checked 2026-11-15. Keep **NV-Reason-CT plus GLINT-CT** as the first fusion experiment. Both already have verified, frozen features for the same OSIC patients. GLINT contributes a larger, CT-adapted visual encoder and complementary local representations. This is a reason to test the combination; an improvement in FVC forecasting still requires our patient-disjoint validation experiment.

The machine-readable companion is `metadata/encoder_upgrade_audit.json`. This audit reads public papers, author results, checkpoint headers, and existing feature provenance. It does not inspect new project test, calibration, or stress outcomes, and does not train or download another large encoder.

## What the downloaded models actually contain

Counts below refer to the visual branch used to produce features. Full multimodal checkpoint size includes language encoders and training modules that image-only inference does not execute.

| Downloaded model | Visual parameters | Checkpoint weight bytes | Visual features already cached |
|---|---:|---:|---|
| NV-Reason-CT | 147,049,024 | Full-model snapshot recorded separately | Projected regional/global 2560-dimensional features |
| GLINT-CT | 304,680,960 | 1,708,162,556 | Global 1024; global plus depth thirds 4096 |
| DALE-CT-0 | 303,674,368 | 1,214,729,760 | Slice mean/std and depth thirds, 5120 |
| DALE-CT-1S, legacy patch14 | 303,966,208 | 1,215,897,120 | Same 5120 layout |
| DALE-CT-2S | 303,674,368 | 1,214,729,760 | Same 5120 layout |
| RadFinder | 337,422,240 local backbone; 415,535,256 including global combiner and both visual projections | 4,119,337,064 | Retrieval 512 plus disease 512 |

GLINT's saved checkpoint has 427,025,155 tensor elements, including its text encoder and training modules. Its training ViT-G teacher is **not** the deployed ViT-L encoder. RadFinder's 1,029,802,680 saved elements include a 600,364,032-element text backbone. Two persistent rotary-position buffers account for 30 visual elements excluded from its parameter counts. These counts come from local safetensors headers and published module definitions; NV's count comes from the existing actual-load manifest. Frozen does not mean that a parameter disappears from model size.

NV's full model has 4,686,314,560 unique parameters, rounded to “5B,” and combines the 147M native 3D visual encoder with Qwen3.5-4B. Our cached-feature pipeline does not execute that released language decoder. Its published full-model scores therefore do not describe the current Qwen3-1.7B plus frozen-feature pipeline.

## Shared CT-RATE exposure and supervision

**GLINT-CT:** V-JEPA 2.1 ViT-L/16 video initialization, subsequently adapted on CT-RATE v2 using radiology-report sentences, sparse image/text alignment, and dense feature regularization against a frozen ViT-G teacher. The paper reports 43,337 training and 2,990 validation reconstructed volumes, with the official 3,002-volume validation pool used as test. ReXGroundingCT evaluation volumes are excluded from alignment training. Reconstructions are not unique patients. [Paper](https://arxiv.org/html/2606.03180v1), [released architecture and preprocessing](https://huggingface.co/Deepnoid/GLINT-CT).

**Downloaded DALE family:** ViT-Large slice encoders trained from scratch on 25,692 unique CT-RATE scans. DALE-0 uses depth-aware LeJEPA without auxiliary labels; 1S uses TotalSegmentator anatomy; 2S adds ReXGroundingCT abnormality masks. The downloaded legacy 1S uses patch14 and is a different release from the paper's patch16 **1S-v2**. The newer **0-L** scales the unsupervised recipe to 287,302 training scans across 32 collections, dominated by NLST and an institutional archive, plus public chest collections. It is a different checkpoint from our downloaded 0. [DALE paper](https://arxiv.org/html/2606.07775v2), [downloaded legacy 1S card](https://huggingface.co/Kentucky-Open-Science/DALE-CT-1S).

**RadFinder:** initialized from SPECTRE; a local ViT-Large backbone plus global combiner, with Qwen3-Embedding-0.6B text supervision. Training combines approximately 78k internal RefCT training pairs, 47k CT-RATE, 15k Merlin, and 19k INSPECT, totaling about 159k report/volume pairs. Report-derived binary findings and 262k mined snippet/slice links supply disease and axial-location supervision. The local visual backbone is frozen during RadFinder adaptation; other components are trained. [Paper](https://arxiv.org/html/2603.02026), [author model card](https://huggingface.co/lmb-freiburg/radfinder).

**NV-Reason-CT:** starts from COLIPRI's CT-pretrained Primus visual encoder and Qwen3.5-4B. End-to-end supervised adaptation and GRPO use approximately 550k instruction examples derived from 70,111 unique CT image inputs. Sources include CT-RATE, internal NIH CT, and CancerVerse, with expert interpretations and report-derived synthetic reasoning. Its upstream COLIPRI initialization also uses CT-RATE reports and approximately 72k NLST scans. [NV paper](https://arxiv.org/html/2609.27511), [author model card](https://huggingface.co/nvidia/NV-Reason-CT).

COLIPRI's [official model card](https://huggingface.co/microsoft/colipri/blob/cf2d372fcc2995e0cef8e07f0c542b11640747ef/model_card.md) explicitly lists both CT-RATE (approximately 25.7k acquisitions) and NLST (approximately 26k patients). The Kentucky summary abbreviates its corpus as CT-RATE training volumes/reports. Preserve the official broader lineage: that shorter benchmark row does not establish CT-RATE-only pretraining. Patient, acquisition, and reconstruction counts describe different units.

All four families consequently have CT-RATE exposure. Our longitudinal downstream study uses **OSIC and COMET**, rather than CT-RATE labels; CT-RATE-trained does not mean OSIC-trained. No OSIC or COMET pretraining is disclosed in the checked GLINT, downloaded DALE, RadFinder, or NV cards/papers. This is a provenance finding, not proof of absence: private archives and incompletely enumerated multi-source pools prevent an independent patient-level overlap guarantee.

**TANGERINE has a known OSIC overlap flag.** Its author's [published pretraining supplement](https://static-content.springer.com/esm/art%3A10.1038%2Fs43856-025-01328-1/MediaObjects/43856_2025_1328_MOESM3_ESM.xlsx), preserved locally in `metadata/models_sources/tangerine/PRETRAINING_DATASETS.json`, explicitly includes 160 OSIC scans/patients, as well as CT-RATE and RIDER. Its strong external classification result below does not make OSIC a foundation-pretraining-unseen evaluation. CT-FM's broad public-IDC pretraining also requires collection-level overlap qualification. Keep these encoders as qualified engineering controls. A held-out CT-RATE patient split likewise measures in-domain performance rather than transfer to another hospital.

## Comparisons that share a protocol

The Kentucky author benchmark freezes every encoder and fits volume-level multiple-instance probes. CT-RATE partitions contain 3942/1000/992 train/validation/test volumes; RAD-ChestCT contains 2286/984/360. The frozen external arm transfers the CT-RATE classifier; the retrained external arm fits a new classifier while keeping the encoder frozen. CT-RATE test IDs come from its official validation namespace. The repository publishes the split identifiers and bootstrap intervals. Seed coverage differs between models. [Pinned protocol](https://github.com/Kentucky-Open-Science/chest-ct-foundation-model-benchmark/tree/ecb6a1ee13bdaa493c60ae24e3c0d6cb40b1f3c1).

| Encoder | CT-RATE macro AUROC | RAD transferred classifier | RAD retrained classifier |
|---|---:|---:|---:|
| COLIPRI-CRM | 0.8480 | 0.7469 | 0.7982 |
| DALE-CT-2S | 0.8247 | 0.6252 | 0.7389 |
| Curia-2 | 0.8184 | 0.6545 | 0.7763 |
| DALE-CT-0-L | 0.8156 | 0.6281 | 0.7572 |
| Tangerine | 0.8136 | 0.6851 | 0.7825 |
| DALE-CT-1S-v2 | 0.8098 | 0.6284 | 0.7334 |
| DALE-CT-0 | 0.8057 | 0.5946 | 0.7477 |

Values and confidence intervals are preserved in the companion JSON from the author's [CT-RATE](https://github.com/Kentucky-Open-Science/chest-ct-foundation-model-benchmark/blob/ecb6a1ee13bdaa493c60ae24e3c0d6cb40b1f3c1/results/ctrate_indomain.csv), [external transferred](https://github.com/Kentucky-Open-Science/chest-ct-foundation-model-benchmark/blob/ecb6a1ee13bdaa493c60ae24e3c0d6cb40b1f3c1/results/rad_frozen.csv), and [external retrained](https://github.com/Kentucky-Open-Science/chest-ct-foundation-model-benchmark/blob/ecb6a1ee13bdaa493c60ae24e3c0d6cb40b1f3c1/results/rad_retrained.csv) tables. Overlapping intervals do not establish superiority. GLINT, RadFinder, and NV-Reason-CT are absent from these particular tables.

Separate author protocols provide additional evidence, without creating a common leaderboard:

| Source protocol | Evidence | What it establishes |
|---|---|---|
| GLINT zero-shot image/text scoring | CT-RATE 18-label macro AUROC 0.850; external RAD-ChestCT 16-label 0.789 | CT-aligned representations transfer under the paper's mapped-label protocol |
| GLINT frozen visual encoder with trained downstream head | LIDC-IDRI AUROC 0.916 versus unadapted V-JEPA 2.1 0.798; MSD-Lung Dice 0.648 versus 0.508 | CT adaptation improves these lesion classification/segmentation tasks in the same experiment |
| RadFinder prompt classification and retrieval | CT-RATE AUROC 0.838, RAD-ChestCT 0.770; CT-RATE text-to-image R@10 0.315 | Disease-aware retrieval/localization; different prompts, cases, and label processing |
| NV full generative VLM | CT-RATE macro AUROC 0.871, macro F1 0.614 | Full encoder/projector/LLM capability, with next-token Yes scoring; not a frozen-vision probe |

Sources are the GLINT, RadFinder, and NV papers linked above. GLINT additionally reports 0.855/0.794 when excluding two classes; those values must not be substituted into the full-class rows. None of these findings measures longitudinal FVC error or spirometry-defined COPD generalization.

## Independent benchmark and next experiment

The separate [TUM frozen-feature study](https://arxiv.org/html/2608.05960) evaluates ten other released encoders on CT-RATE, RAD-ChestCT, and an unseen internal cohort. It uses patient-grouped five-fold kNN, zero-shot, and linear probes. It finds no universal winner: COLIPRI and FlexiCT are strong across readouts; small, low-contrast abnormalities remain difficult with global embeddings. GLINT, DALE, RadFinder, and NV are not directly ranked there. Its cohorts and protocols differ from the Kentucky tables.

Train the small fusion adapter over the existing NV and GLINT banks, retain separate FVC and COPD heads, and compare single-encoder ablations using only the project's current training/validation patients. Preserve regional features, explicit missing-CT masks, and patient identifiers used only for joins. Existing DALE-2S and RadFinder banks are ready for optional additional branches; adding every branch should be justified by validation and missing-modality behavior.

COLIPRI is the strongest next benchmark control among the directly compared models, but NV already inherits its visual initialization, so incremental complementarity is uncertain. DALE-0-L offers broader pretraining rather than a larger ViT; its public HF API and README returned **401** at this check, so availability is unconfirmed. A generic V-JEPA giant would increase visual parameter count but lacks this CT-adaptation evidence. No giant weights were downloaded during this audit.

## Additional larger-model and benchmark challengers

The initial paper audit checked size, medical pretraining and matched external evidence without downloads. The follow-up downloaded and executed nnFoundation on the current94 development patients; measured counts below supersede its headline size.

| Challenger | Actual visual scale / release | Pretraining and directly relevant evidence | Decision |
|---|---|---|---|
| FlexiCT | Author lists 144M vision; 741M VLM includes text. Public checkpoint links. | 266,227 CT volumes / 56 public collections, including CT-RATE, NLST, Merlin and INSPECT. Strong independent TUM frozen-feature results. | Benchmark-backed alternative; visual tower is smaller than GLINT. OSIC is not listed by name in checked paper tables; patient overlap remains unverified. |
| VoxelFM | Public ungated `rmaguado/VoxelFM`, pinned `7a58beab42c0ba213f40b9dbcaae43d3488416dd`; ViT-B configuration, width 864 / 12 layers / patch14. | Image-only DINO; paper lists 137,107 pretraining CT studies, including CT-RATE training data. A later frozen-feature study locally measures CT-RATE AUROC 0.8653 and external RAD-ChestCT 0.7603. | Useful CT-specific benchmark challenger; not a giant encoder. |
| nnFoundationViT | **551,364,704 executed visual parameters**; the full MAE checkpoint has674,308,849 tensor elements, including122,944,145 unused reconstruction/decoder elements. 40-layer Primus, width1056 / 16 heads / patch8³. Public ungated `MIC-DKFZ/nnFoundationViT`, pinned `c691f2115140458ec64017712eb8ebbc8dde6ae4`. | MAE on 2,158,570 CT/MR/PET volumes, without report supervision. CT-RATE appears as downstream adaptation/evaluation, not in checked pretraining table. Frozen encoder plus common Qwen2.5-VL-3B adapter/LoRA scores report F1 0.437 versus CURIA 0.428, with overlapping intervals. | **Verified larger medical-vision candidate**; CT-RATE-pretrained and superior external FVC/COPD performance are unestablished. Native loader/normalization preflight and94-patient frozen feature extraction passed in the follow-up. |

Primary sources: [FlexiCT author repository](https://github.com/ricklisz/FlexiCT/tree/fd74ac06a31813fe02805674e96f811e9b2a5c43), [FlexiCT paper](https://arxiv.org/html/2605.21906v1), [VoxelFM paper](https://arxiv.org/html/2604.04133v1), [later frozen-feature study](https://arxiv.org/html/2610.13237v1), [nnFoundation paper](https://arxiv.org/html/2609.26924v1), [nnFoundation released model card](https://huggingface.co/MIC-DKFZ/nnFoundationViT/blob/c691f2115140458ec64017712eb8ebbc8dde6ae4/README.md).

VoxelFM's original study also evaluates **cross-sectional OSIC FVC at CT time**, with normalized MAE 0.591 versus RadFM 0.693; the difference is not significant (p=0.20). This is neither a longitudinal FVC result nor evidence that its pretraining used OSIC. The later external RAD comparison gives TAP-JEPA 0.7590 versus VoxelFM 0.7603 with overlapping paired intervals; its COLIPRI row is transcribed from another publication, not locally rerun. Keep that protocol separate from the Kentucky table.

The 674M/2.16M nnFoundation findings belong to arXiv **2609.26924**. The separate report-generation paper **2608.08713** compares Primus, Curia, Merlin and CT-FM under different visual token compression schemes; it is not the nnFoundation release. The official nnFoundation card specifies single-channel, z-score-normalized volumes and a recommended 192³ patch; its downstream report-generation code is marked TBA. No additional candidate in this focused pass establishes all three properties simultaneously: larger vision than GLINT, confirmed CT-RATE pretraining, and stronger matched external clinical forecasting performance.

The follow-up actual-load audit found1,824,768 nonpersistent rotary-position buffer elements in addition to551,364,704 image parameters. Its1,665 native192³ tiles cover all source voxels of the94 development scans without resampling. All seven GPU workers retained exact frozen parameter/buffer digests; a fresh cross-GPU replay reproduced the selected feature vector exactly. Feature evidence. This is an encoder execution check, not a new clinical validation.
