# Downloaded CT backbones

Checked and downloaded 14 November 2026. These are research initialization checkpoints. No diagnostic model, treatment recommender, clinical performance estimate or deployment clearance is supplied by these downloads.

Three imaging checkpoints are present, totaling **2,085,022,381 bytes (1.94 GiB)**. A separate compact language model is described below. Source cards, licenses and configuration snapshots are in `metadata/models_sources/`; machine-readable imaging sources/revisions/checksums are in `metadata/model_registry.json`; safe structural inspection is in `metadata/model_integrity.json`.

| Checkpoint | Local path | Appropriate role | Main limitation |
|---|---|---|---|
| CT-FM feature extractor | `models/pretrained/ct_fm/model.safetensors` | Efficient 3D anatomical feature encoder; primary engineering baseline | Broad CT anatomy rather than lung-specific pretraining; public IDC overlap must be audited |
| TANGERINE | `models/pretrained/tangerine/tangerine.pth` | Lung-specific 3D ViT-Large/MAE representation; strongest downloaded chest-specific comparator | CT-RATE, NLST-LSS, RIDER, OSIC and LIDC appeared in pretraining; licensing descriptions differ across the weight record and source repository |
| Swin UNETR SSL backbone | `models/pretrained/swin_unetr_ssl/model_swinvit.pt` | Generic 3D medical CT SSL baseline | Not a lung-specific foundation model; LIDC/LUNA pretraining overlap; old checkpoint naming may require an explicit compatibility adapter |

## CT-FM

Official [model card](https://huggingface.co/project-lighter/ct_fm_feature_extractor), [source](https://github.com/project-lighter/CT-FM), [paper](https://arxiv.org/abs/2501.09001).

- Pinned model revision: `527b0d1c262b433396c85ff2de84c427b26945a1`.
- Size: 311,116,176 bytes. SHA-256: `b521ff13764ad0fce67f8ad2e5aa9ccc0823f69e4544b446581d8a2dee686215` (matches publisher Hugging Face LFS digest).
- Encoder: 3D SegResEncoder with one input channel, initial filters 32, blocks `[1,2,2,4,4]`; final feature map has 512 channels. Publisher describes about 77 million parameters.
- Pretraining: 148,000 public Imaging Data Commons CT volumes, spanning multiple anatomical regions.
- Publisher preprocessing example: orient to SPL; clip HU to `[-1024,2048]`; scale to `[0,1]`; crop foreground. Physical spacing and application-specific patches still need explicit specification in our protocol.
- Model card declares Apache-2.0; source code repository is MIT. Keep the model card and source license together when reusing.
- Safetensors header, tensor shapes and data offsets passed structural inspection. A subsequent native MONAI 1.6.1 `SegResEncoder` load matched **all** keys strictly, with 77,760,992 trainable parameters.
- A real RIDER 64-cube CT patch passed GPU BF16 forward inference on an NVIDIA B200 under PyTorch 2.14.1+cu130, producing 512 finite representation values. Mean warmed-up patch-only forward time was 0.00210 seconds across three repetitions, with 427,426,816 peak allocated GPU bytes. This excludes DICOM loading, preprocessing and whole-volume inference; it is not a clinical throughput claim. The full record is `metadata/model_ctfm_smoke.json`; output is `results/model_smoke/ct_fm_patch_embedding.npy`.
- The DICOM geometry preflight rejected the first candidate for irregular slice positions (one 2.5 mm gap among 1.25 mm gaps) and recorded the excluded series before selecting a regular series. This is an engineering QC finding, not a diagnosis.
- Public RIDER/NLST samples must be used for engineering unless exact pretraining membership is resolved. A newly held-out random public subset is not automatically an independent foundation-model test.

## TANGERINE

Official [publication](https://doi.org/10.1038/s43856-025-01328-1), [source](https://github.com/niccolo246/mae_reconstruction), [weight record](https://zenodo.org/records/18835750).

- Weight version: Zenodo record 18835750, v1.0, DOI `10.5281/zenodo.18835750`.
- Source snapshot: `5bc575f593197097e4d68503bb94bb1c9bb4f1d3`.
- Size: 1,362,743,936 bytes. SHA-256: `ebd9a60eb8cce3fbc05012dc89a0b075750e166ce4b432d1c75a0e1839702c6c`.
- The downloaded file matches Zenodo's supplied MD5 `d594de5ec0f59c55a1c20ec9f6ad3bef`.
- It contains a model dictionary with 398 tensors and 340,647,424 tensor elements, including MAE decoder weights. Encoder fine-tuning should explicitly exclude decoder/mask-token tensors, rather than silently ignoring arbitrary missing keys.
- Model architecture is 3D ViT-Large with 1024-dimensional patch embeddings and 16-cube patches; the fixed positional tensor supports 4096 patches plus a class token (256-cube input).
- Source preprocessing clips HU to `[-1200,800]` and scales to `[0,1]`; the paper resizes to 256 cubed while preserving physical field of view through adjusted spacing. Raw intensity assumptions, anatomical orientation and interpolation require consistency checks.
- **Primary-paper versus model-card discrepancy:** the model card describes a private pretraining cohort. The paper reports 98,588 volumes: SUMMIT 12.3%, CT-RATE 47.0%, NLST-LSS 31.2%, plus other public datasets. Its Supplementary Data 1 explicitly lists RIDER Lung CT (63 series, 32 patients), OSIC (160 patients), LIDC-IDRI and further collections. The supplementary total is 98,593, a small discrepancy from main text. The source XLSX and parsed JSON are saved as `metadata/models_sources/tangerine/PRETRAINING_DATASETS.*`. Use the primary paper and its supplementary membership table for overlap assessment. Do not claim random holdouts from CT-RATE, NLST-LSS, RIDER, OSIC or LIDC were unseen by this backbone.
- **License discrepancy:** Zenodo labels the weights CC-BY-4.0; source code and model card label CC-BY-NC-4.0. Noncommercial academic use is consistent with both descriptions. Commercial clinical distribution needs clarification rather than assuming the more permissive description applies to every component.
- Safe `torch.load(..., weights_only=True, map_location='cpu')` succeeded; all floating tensors were finite. This did not execute publisher model code or establish prediction quality.

## Swin UNETR self-supervised baseline

Official [pretraining code and card](https://github.com/Project-MONAI/research-contributions/tree/main/SwinUNETR/Pretrain), [checkpoint release](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/tag/0.8.1), [CVPR paper](https://openaccess.thecvf.com/content/CVPR2022/html/Tang_Self-Supervised_Pre-Training_of_Swin_Transformers_for_3D_Medical_Image_Analysis_CVPR_2022_paper.html).

- Release 0.8.1, checkpoint asset 66378902. Size 411,162,269 bytes.
- SHA-256: `1cf19eca3ed0472daf33dedd2f095b118db16edac0fc53d9e878f328ca68c988`.
- The linked source and distribution repositories carry Apache-2.0; no separate checkpoint-specific license was identified in the release.
- Pretraining used approximately 5,050 CTs spanning HNSCC, LUNA16, TCIA colonography, COVID19 and LIDC-IDRI. LUNA16 itself derives from LIDC-IDRI.
- Safe weights-only CPU loading succeeded, with all floating tensors finite. This checkpoint contains `state_dict` and optimizer metadata. Its encoder keys start with `module.*`; load only deliberately mapped backbone keys and report strict compatibility outcomes.
- Preprocessing depends on the target protocol; do not apply a universal image normalization shared blindly across all three backbones.

## Important candidates not downloaded

`metadata/model_candidates.json` records access checks and limitations.

- **CT-CLIP:** official checkpoint is distributed in gated CT-RATE. Anonymous access returned HTTP 401 and an existing local Hugging Face credential returned HTTP 403/GatedRepoError. No access terms were accepted and no mirror bypass was used. The repository declares CC-BY-NC-SA-4.0. Request legitimate account access before downloading. Primary pretraining is paired chest CT/report learning on CT-RATE.
- **LCTfound:** released pretraining source is a **2D** DDPM with ChineseBERT conditioning, despite broad lung-model branding. The official weight link is on Google Drive. A clear checkpoint license was not found in the repository; the article's open-access license does not itself settle weight terms. It is therefore a candidate with unresolved reuse terms, not a directly interchangeable 3D encoder.
- **Pillar0-ChestCT:** gated Hugging Face release, ECL-2.0 card. Existing credential access also returned HTTP 403. Account-holder name/organization gate needs completion through normal access procedures.

## Reproduction and next checks

```bash
python scripts/models_download.py
python scripts/models_validate.py
.venv/bin/python scripts/models_ctfm_smoke.py
```

The first script verifies pinned public downloads against size and available publisher checksums and calculates SHA-256 for every file. It never executes downloaded code. The second validates the safetensors structure and uses PyTorch's restricted weights-only loader for pickle-based checkpoints.

CT-FM architecture-key compatibility and one real CT patch forward pass are complete. Before experiments: lock preprocessing per backbone, validate full-volume inference, measure GPU and CPU end-to-end latency, and perform patient/institution/pretraining overlap audits. TANGERINE/Swin architecture-forward compatibility remains to be tested. Compare frozen features, fine-tuning and non-image clinical baselines under the same patient-level splits. Independent local treatment cohorts should be preserved for locked evaluation.

No cache copies of weight files were created. Active `.part` downloads automatically rename after verification; preserve final checkpoint and provenance files.

## Compact language backbone: Qwen3-1.7B

Official [model card](https://huggingface.co/Qwen/Qwen3-1.7B), [technical report](https://arxiv.org/abs/2505.09388).

A separate general-purpose language model is acquired for the user's requested public-data adaptation experiment. It is **not** a CT encoder, medical model, or validated treatment guidance system.

- Public Apache-2.0 release, pinned revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Local directory: `models/pretrained/qwen3_1_7b/`.
- Native Transformers `Qwen3ForCausalLM`; 28 layers, hidden size 2048, 16 query heads and 8 key/value heads, BF16 weights.
- The tokenizer, chat template, configuration, generation configuration, safetensors index and LICENSE are preserved alongside both weight shards.
- All 11 release files downloaded and verified, totaling 4,079,448,540 bytes (3.80 GiB). Both safetensors shard SHA-256 hashes match publisher LFS digests. The 311 mapped tensors match the shard headers exactly. Native local-only Transformers configuration and tokenizer loading passed with `trust_remote_code=False`; see `metadata/model_llm_integrity.json`. This integrity check did not run language generation or fine-tuning.
- Use built-in Transformers support with `trust_remote_code=False`; no repository Python code was downloaded or executed.
- For faithful structured findings tasks, explicitly disable thinking via `enable_thinking=False` in the chat template. Fine-tune against real report/findings supervision when available. If labels are rendered into templates, identify that experiment as structured label-to-text adaptation and evaluate factual consistency; it is not evidence of open-ended radiology reporting or treatment benefit.
- Keep image-encoder and language-model evaluations distinct unless an actual image-conditioning interface has been trained and tested. A language model cannot interpret CT pixels merely because its prompts mention CT.

Download provenance and exact file checksums are in `metadata/model_llm_registry.json`. Reproduce the pinned download with `python scripts/models_download_llm.py`, then validate with `.venv/bin/python scripts/models_validate_llm.py`.

## Frozen-backbone image-to-language implementation

The new default keeps both original CT-FM and Qwen3 frozen. `src/lungct/multimodal.py` implements `ImagePrefixCausalLM`: a 512-dimensional CT feature passes through a small two-layer projector into four Qwen prefix embeddings. Only 2,237,696 projector parameters are trainable. Autograd passes through the frozen language model to the projector; CT features are detached by default. Callers can preserve explicitly configured language LoRA trainability, but no LoRA was enabled in this smoke run.

Image-prefix, instruction, question and padding tokens are excluded from answer loss. The source report and answer are not interpolated into the image-only prompt. Native Qwen generation returns new tokens only when supplied through `inputs_embeds`; the wrapper handles that convention and supports left-padded generation.

`scripts/multimodal_smoke.py` completed two optimizer steps on the two acquired CT-RATE training images. All six projector tensors updated with finite gradients. Exact Qwen parameter/buffer digests, including nonpersistent rotary buffers, and frozen input features remained unchanged. The projected-image path changed logits when images were swapped, but that alone is not semantic grounding. Training loss increased from 2.59 to 3.58; generated answers were Yes/Yes against the weak source labels Yes/No. These results verify the implementation, not useful learned alignment, medical accuracy or generalization. A randomly initialized image bridge needs substantially more paired data; use an already aligned model as a separate inference baseline.

Evidence and the small projector checkpoint are in `results/multimodal_frozen_smoke_20261114/`. The new multimodal component/script have 12 CPU tests; the combined CT-development, multimodal and download-safety suite passed 29 tests.

## NV-Reason-CT frozen aligned baseline

Official [model card and example](https://huggingface.co/nvidia/NV-Reason-CT). Pinned revision: `386b93e034983f6c1fc841a43833a1b6a0cd9c13`; OpenMDW-1.1 license. It combines a 3D Primus/COLIPRI visual encoder with Qwen3.5. The full local snapshot in `models/pretrained/nv_reason_ct/` has 18 files totaling 10,665,955,295 bytes, all verified against pinned provider content identifiers. All 1,103 saved tensors were finite. The checkpoint contains tied/shared state entries; its 5,322,014,624 saved tensor elements are not the unique model parameter count. The materialized model has 4,686,314,560 unique parameters.

The two custom Python modules were reviewed and pinned before loading. Local-only model and processor loading uses their declared custom code and the official `images3d=[nifti_path], anatomy_region='chest'` route. A separate `.venv_nv_reason` provides the required Transformers 5.6.2 and small compatibility dependencies while reusing the project's existing CUDA Torch; the main environment remains on Transformers 5.23.0. The dedicated environment lock is `metadata/models_sources/nv_reason_ct/isolated_requirements-lock.txt`.

`scripts/nv_reason_ct_infer.py` completed an actual corrected-CT inference with **zero trainable parameters**, no gradients/optimizer updates, no parameter-version changes and unchanged checkpoint files. Strict loading had no missing/unexpected/mismatched keys. One short response took 2.58 seconds of generation and peaked at 12.18 GiB allocated GPU memory. Answer correctness was not adjudicated; this is a frozen execution baseline. Full provenance, finite-tensor checks and the executed command are in `results/nv_reason_ct_baseline/summary.json` and adjacent reports.

NV-Reason-CT and the other supplied CT-RATE-trained candidates have pretraining overlap with CT-RATE. The bounded CT-RATE sample cannot establish independent external generalization. DALE-CT-2S is a possible smaller frozen slice-feature comparator; GLINT-CT and RadFinder provide other feature/retrieval interfaces. They were reviewed but not downloaded.
