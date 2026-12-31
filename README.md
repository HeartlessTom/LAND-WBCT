# LAND for accessory navicular detection on weight-bearing CT

LAND uses a predicted navicular mask to localize the region to inspect. A shared ResNet-18 encodes axial, coronal and sagittal slices. Three attention modules pool the embeddings. A binary classifier reads the concatenated vector. LAND-Cascade uses a separate multinomial logistic regression head on those frozen features.

## Scope

This repository contains the classifier architecture used in the study (model.py) and portable reference code for the rest of the workflow. The wrappers replace institutional storage, preprocessing caches, and orchestration. The study configuration, seeds, weights, patient data, identifiers, annotation files, splits, scores and local logs are excluded. No training defaults are provided in the configuration template. Researchers need their own authorized data, labels, compute resources and configuration. The package alone cannot regenerate the paper's tables. It does not distribute the four third-party comparator models.

Use for research. A positive finding describes morphology only.

## Setup and checks

Use Python 3.12 in a clean virtual environment. Install a compatible PyTorch build for your hardware. From this directory run

~~~sh
python -m pip install -r requirements.txt
python -B -m unittest -v test_land
~~~

The tests use artificial arrays and records. They check fold isolation, geometry, attention loss, repeated examinations, patient deletion, reference substitution, subtype denominators and paired statistics. No downloads of model weights are needed for the tests.

Keep all private files outside the source tree. Copy config.template.json to a private location, fill in every null and keep the resulting file unchanged between training and prediction. Supply JSON booleans for switches, arrays of three real numbers for channel means and standard deviations, and positive integer counts. Use your own settings.

- input controls isotropic spacing and margins in millimetres, a positive intensity clipping bound in IQR units, resize dimensions and normalization. Set long_side no greater than canvas_size.
- model.variant is A0 (expanded ROI), A1 (directional crop), or A2 (directional crop plus attention supervision). Enable model.cascade only for A2. Specify the attention and head widths, dropout, slice chunk size and checkpointing switch.
- training.initialization is a local ResNet-18 state dictionary path compatible with the ImageNet classification head, or the string "random" for training without pretrained weights. The latter changes the experiment. The encoder remains frozen for head_warmup_epochs. After warmup its weights are optimized with fixed batch normalization running statistics. Provide the fold seed base, optimization, rotation and auxiliary loss settings. Only A2 uses the attention loss.
- subtype controls inverse L2 penalty strength, solver iterations and tolerance. Class weights are balanced by subtype frequency.
- analysis controls the common decision threshold, resampling seed and bootstrap counts. Choose values before examining evaluation outcomes. Use a separate analysis configuration if a paired analysis needs a different seed.

## 1. Navicular localization

If you already have independent predicted navicular masks, start at step 2. For a new localizer install nnunetv2==2.6.2, configure the three nnU-Net environment paths, and prepare a new single-channel CT dataset with binary navicular labels. Follow the [nnU-Net dataset format](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md) and [usage guide](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/how_to_use_nnunet.md). The input filenames use the nnU-Net suffix _0000.nii.gz and labels use .nii.gz. Use a clean dataset namespace. Do not reuse a previous splits_final.json. The training mask for a fused type III includes the fused complex.

Supply a local CSV with columns exam,patient,fold containing the development cases only. Use consecutive zero-based folds. Keep every examination of a patient together. Substitute the full dataset name for DATASET in these commands. On a GPU machine choose a suitable device in place of cpu.

~~~sh
python localize.py plan DATASET 3d_fullres --manifest ../private/localization.csv
python localize.py train DATASET 3d_fullres --device cpu
python localize.py oof DATASET 3d_fullres --device cpu --output ../private/oof_masks
python localize.py predict DATASET 3d_fullres --device cpu --images ../private/eval_images --output ../private/eval_masks
~~~

The development output is in fold-specific directories. Each held-out case uses only its own fold model. Evaluation uses all trained localizers. Supply the resulting masks to the classifier. Reusing precomputed localization predictions is not fully nested cross-validation. For a nested study, refit localization inside each classification split.

## 2. Input to the classifier

Use one CSV row per examination and globally unique, consistently coded exam and patient keys. Provide absolute paths or paths relative to the current working directory. CT, predicted navicular and separate ossicle masks must share the same physical grid. Only scalar 3D volumes are supported. Align oblique volumes and their masks before use. The mask must select the target foot. The classification step retains the largest six-connected component. Verify laterality independently.

Development CSV header

~~~text
patient,exam,side,ct,nav,ossicle,type,fold
~~~

side is L or R. nav points to a **predicted** binary navicular mask. Use the strings none, I, II and III for type. Supply binary ossicle masks for type I and II training cases for A1 and A2. Leave the field empty otherwise. Only training-fold masks determine the directional bounds. Fold assignments must be at patient level. Reference-positive repeat examinations for a participant must have the same subtype.

Evaluation CSV header

~~~text
patient,exam,side,ct,nav
~~~

Use independent subjects and predicted masks. Evaluation inputs require no reference labels. Keep each evaluation cohort separate. Use corresponding reference CSV files for evaluation only, with columns patient,exam,type. Do not reuse a development identifier for a different evaluation patient.

## 3. Train and predict

~~~sh
python pipeline.py train ../private/dev.csv ../private/config.json ../private/run --device cpu
python pipeline.py predict ../private/eval.csv ../private/config.json ../private/run --device cpu --output ../private/scores.csv
~~~

Choose a fresh run folder and output name. The training run writes one final checkpoint per fold, a local manifest, and out-of-fold predictions to oof.csv. The manifest contains local keys. Do not share it. All training patients have equal weight after averaging their examination losses. The auxiliary loss uses the negative log of attention mass on target-containing sections. Subtyping uses the highest-scoring reference-positive examination per positive training participant within each fold. Each training partition needs all three types for this option.

Predictions average fold probabilities per examination. When the cascade is active, the output also contains the mean subtype probabilities and the gated classification. The analysis uses the examination with the highest binary score per patient, taking the first row for exact ties. One positive reference examination makes the participant positive. Ensure a consistent row order across methods.

## 4. Statistics

Run each command on one cohort at a time. The commands print JSON. Use shell redirection to a private output directory to retain it.

~~~sh
python analysis.py detect ../private/config.json ../private/scores.csv --reference ../private/reference.csv
python analysis.py detect ../private/config.json ../private/scores.csv --reference ../private/reference.csv --initial ../private/initial.csv
python analysis.py paired ../private/config.json ../private/paired.csv
python analysis.py seg ../private/config.json ../private/masks.csv
~~~

- Detection reports patient-level confusion counts through the proportions, Wilson intervals, AUROC, average precision, balanced accuracy, reference-subtype detection and stratified bootstrap intervals. Delete-one ranges hold the model fixed. They are not confidence intervals. The initial reference file must contain the same keys as the final reference. The optional --exclude argument takes coded patient keys for a separate influence analysis. Classifier scores stay fixed throughout.
- With cascade probabilities, four-class matrices use reference rows and prediction columns in order none, I, II, III. Conditional subtyping uses true-positive detections. End-to-end positive accuracy includes all reference positives with missed detections counted as errors. Bypass accuracy applies the subtype head to every reference positive. Undefined per-class precision and F1 use zero in fixed-label summaries. Inspect supports when classes are absent.
- Paired input columns are patient,seed,fold,label,a,b with one row per patient and seed. Supply a binary reference label and the two patient-level scores. The change is balanced accuracy for b minus a, expressed as a fraction. Resampling preserves fold and status and uses the same participants across methods and seeds.
- Segmentation takes one method at a time with columns patient,exam,reference,prediction giving native binary mask paths. Alternatively supply patient,exam,dice,iou,hd95_mm,assd_mm. Empty masks stop the calculation and require explicit handling. The script averages within patients before cohort means. Use the same exclusions for all methods when assessing a specific participant's influence.

## Boundaries of the release

The localizer depends on the external nnU-Net package. The public wrappers and physical resampling code require validation on the user's data. They do not guarantee voxel identity with historical caches. Full-volume localization, training time, and memory depend on the local configuration. Only load trusted model files. Never commit participant records, logs, pretrained weights or real configurations. The ignore file is a convenience for Git clients and does not screen files dragged to a website.

