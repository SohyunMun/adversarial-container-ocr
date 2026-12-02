# Methods and evidence

The paper reports a detector/recognizer evaluation. YOLO first localizes a BIC code, and the crop is transformed to a CRNN input. The development report describes convolutional visual features, recurrent sequence processing, and CTC. A final-report excerpt documents a 608 × 608 YOLO input. It also shows vertical crop orientation, grayscale scaling, and a SavedModel output entry named `ctc_loss`. The clean adapter implements these conventions and exposes the model-specific dimensions, alphabet, and signature as local configuration.

The repository's clean evaluation metrics are additions. Exact match uses a labeled reference after case and whitespace normalization. Character error rate divides aggregate edits by total reference length. The ISO syntax rate checks letter and digit positions and the category letter. It does not validate a check digit or the existence of a container.

Historical Table 1 aggregates use a study-specific constrained recognition error. The setup section and result table disagree on FGSM versus PGD. Source filenames establish direct and ART PGD variants, but the file contents and the mapping to the published run could not be independently verified. The published Square row establishes a reported result. An independent runnable historical Square implementation was not confirmed in the supplied code folder.

The `RecogResult` log mixes multiple annotation types and contains individual records. It was reviewed for scope and excluded. Its cumulative counts cannot establish paper-specific OCR accuracy. Local tests verify decoding and aggregation on synthetic strings. Original models and image-level runs were not executed.
