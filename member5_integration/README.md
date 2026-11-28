# Han / Member 5 — integration, local models and experiment evidence

Prepared **2026-11-28** from completed local work through **2026-11-13**. This is a curated research archive, not a new training run or a claim that the competition is still open.

**Best known PUBLIC score: 0.49749, lower is better.** [Exact best CSV](submissions/threshold015_locked_BEST_PUBLIC_0.49749.csv) · [0.50739 comparison](submissions/threshold015_free_0.50739.csv) · [all reported public scores + SHA-256](public_scores.csv). Final private score, final rank and selected final submissions have not been verified here. Public scores come from the team owner's Kaggle reports/screenshots, not a live Nov 28 leaderboard check.

## Start here

| Need | Location |
|---|---|
| Short Chinese guide / what to read and run | [使用说明](GUIDE_中文.md) |
| Submission files with observed public scores | [submissions/](submissions/) |
| Exact local-model comparison (U-Net, ResNet, SegFormer) | [model family comparison](experiments/UMUD_RoadTo040_2026-11-09/reports/model_family_best_measurements.csv) |
| Final local results and rejected alternatives | [final-round rankings](experiments/UMUD_Final_Round_2026-11-13/reports/local_ranking.json) · [threshold refinement](experiments/UMUD_Threshold_Refinement_2026-11-13/reports/ranking.json) |
| Geometry / PA, FL, MT implementation | [geometry_suite.py](experiments/UMUD_Final_Round_2026-11-13/code/geometry_suite.py) · [official_metric.py](experiments/UMUD_Final_Round_2026-11-13/code/official_metric.py) |
| MT calculation audit | [reproduction summary](experiments/UMUD_MT_Protocol_Audit_2026-11-13/reports/reproduction_summary.json) · [fallback audit](experiments/UMUD_MT_Protocol_Audit_2026-11-13/reports/fallback_audit.json) |
| Training source and historical details | Experiment directory table below |
| Missing model files / exact identifiers | [checkpoint inventory](checkpoint_inventory.json) |
| File origin and original vs shared-copy hashes | [delivery manifest](delivery_manifest.json) |
| New checks performed for this GitHub delivery | [verification](verification.json) |

## Scope and attribution

This delivery contains Han's local backup U-Net training, inference/integration, automatic ruler calibration, line geometry, model and postprocessing experiments, submission generation, and analysis. **The standalone Member 2 OpenCV module is deliberately excluded, as requested.** Existing `member2_opencv/` and `member4_aponeurosis/` elsewhere in the repository are not modified.

Tam / **TamHoaVo** owns the fascicle U-Net work and supplied model artifacts. Tam adapters, frozen references and comparison outputs are dependencies/evidence; their presence does not mean Han trained or authored Tam's original model. Shared source retains attribution and third-party licenses. Member 1's manifests are reused inputs. The local backup aponeurosis/fascicle models are independent support experiments and must not be reported as taharry's or Tam's completed contribution.

Some integration code uses the `cv2` library or records an earlier OpenCV fallback. That dependency/history is retained to explain exact frozen predictions; it does not re-upload the OpenCV baseline module.

## Experiment map

Paths below are under `experiments/`; original dated folder names are retained because scripts import sibling packages.

| Folder | Contents / outcome |
|---|---|
| `UMUD_Member4_Aponeurosis` | Local backup aponeurosis and fascicle U-Net training, selected cohorts, validation tables and inference/geometry helpers. |
| `UMUD_Competition_Submission_2026-11-06` | Initial Tam + local-model integration, ruler/OCR calibration and first submission (0.73796 public). |
| `UMUD_Improvement_AB_2026-11-07` | A: geometry refinement (0.53152); B: ResNet34 U-Net experiment (0.54454). |
| `UMUD_Optimization_Suite_2026-11-08` | Geometry/ensemble/TTA comparisons. Aponeurosis ensemble reached 0.51346 public. |
| `UMUD_Tam_Update_Review_2026-11-09` | Evaluation of Tam's updated artifacts; preserves evidence without claiming ownership of her model. |
| `UMUD_RoadTo040_2026-11-09` | Six local training experiments, including U-Net variants, ResNet34 variants, scratch SegFormer-B0 and pretrained PVTv2 + SegFormer decoder; no new architecture beat the frozen baseline on the reused local diagnostic. |
| `UMUD_MT_Protocol_Audit_2026-11-13` | Inner-edge, three-column MT/export audit. Original scored exports were reproduced byte for byte; fallback exception documented. |
| `UMUD_Final_Round_2026-11-13` | Threshold consensus and image-orientation alternatives, stored feature replay, final selection and two exported prior-threshold candidates. |
| `UMUD_Threshold_Refinement_2026-11-13` | Frozen 0.49749/0.50739 references; nearby thresholds 0.125/0.175/0.20 failed the local gate. No new recommended submission from this round. |

## What the results mean

The best known public export uses the **frozen Tam fascicle U-Net at threshold 0.15 with a locked aponeurosis pair**, retaining the established MT values. The free-pair alternative scored 0.50739. Architecture complexity alone did not improve the measured endpoint.

Local model comparisons use **34 benchmark images and a nested screened subset of 14**. These images were reused for development/selection, and the subsets are not independent held-out tests. Their balanced average is a diagnostic ranking, **not a predicted Kaggle score, independent generalization estimate, or clinical validation**. Training/development masks, cohort sizes and resolution conventions differ across experiments; do not mix Dice values without their cohort definitions. Model-family tables include postprocessing selection and are not architecture-only causal comparisons.

SegFormer-B0 was trained from scratch; the pretrained PVTv2 encoder + SegFormer decoder experiment is a different construction. The report does not equate these with a fully pretrained original SegFormer. Failed alternatives are preserved for an honest comparison. No new leaderboard submission was made for this upload.

## Reproduce what is actually included

From this directory, create a Python environment and install the lightweight replay dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-replay.txt
python verify_delivery.py
python replay_results.py
```

`verify_delivery.py` checks the shared snapshot hashes, Python syntax and the eight scored CSVs (309 unique images each, consistent IDs/columns, finite PA/FL/MT values). `replay_results.py` copies the final-round package to a temporary directory, runs analytic geometry checks and replays saved features for 34 benchmark images and 309 test images. It asserts that the two selected CSVs exactly match the frozen **0.50739 and 0.49749** files, without altering the archive.

This is **feature-to-measurement/export reproduction**, not image-to-mask inference or retraining. The feature JSON files contain derived numerical geometry/orientations, not ultrasound images. Replay still needs `cv2` for analytic image operations; no Member 2 source package is required.

For full image inference/retraining, separately obtain authorized competition data, benchmark data where required, and the exact checkpoints listed in `checkpoint_inventory.json`. Consult each package's own `requirements.txt`, configs/manifests and historical README. Several early scripts retain historical data/cache locations; use `UMUD_DATA_ROOT` where supported or adapt their documented paths. Original folder names referring to Member 2's old data location are historical path conventions, not an included OpenCV module. There is no claim of a working public checkpoint download link or a one-command full retrain from this Git checkout alone.

## Packaging and integrity

Excluded: raw ultrasound images/masks, environments, credentials, segmentation/probability caches, large model weights, duplicate bulk intermediate outputs, and the OpenCV module. Checkpoint hashes identify external prerequisites without uploading weights. Scientific summary charts are included where available; historical image-gallery links may point to omitted local-only images.

Nested READMEs and verification reports describe the original experiment packages, including their then-current recommendations. This top-level README and `public_scores.csv` take precedence for the final known result and the scope of this curated upload. Historical checksum reports are evidence of earlier runs; use the new `delivery_manifest.json` / `snapshot_sha256.json` for this shared copy. Three historical documents had private local home paths replaced with generic paths; the manifest records original and shared-copy hashes. Source code and submission bytes otherwise remain unchanged unless explicitly listed in the manifest.

Related work: repository issues #9, #11, #12 and #13. This archival delivery does not automatically close those broader tasks or certify the course bonus requirements.
