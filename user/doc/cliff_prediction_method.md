# Spatially Correlated Ice-Cliff Prediction in IGM: Run 049

**Model:** 100 m, four category-specific random forests, trained on sampled cells from all 67 glaciers.

## End-to-End Pipeline

```mermaid
flowchart TB
	classDef train fill:#eaf3ff,stroke:#386a9b,color:#17324d
	classDef runtime fill:#edf7ef,stroke:#4b8056,color:#203d27
	classDef output fill:#fff3e5,stroke:#b87524,color:#4a3217

	subgraph Training["RUN 049 TRAINING AND CALIBRATION"]
		direction LR
		T1["Training data<br/>100 m; 67 glaciers<br/>50% seeded cells; cutoff 1e-3"]:::train
		T2["Features<br/>3x3 / 11x11 windows<br/>Upstream: all categories<br/>Downstream: stream<br/>Elevation: pond"]:::train
		T3["Grouped five-fold CV<br/>Hold out whole glaciers<br/>Generate OOF probabilities"]:::train
		T4["Nested Platt assessment<br/>Fit inner-fold calibrators<br/>Evaluate outer glaciers"]:::train
		T5["Final deployment bundle<br/>Forests fit on all 67 glaciers<br/>Calibrators fit from OOF<br/>IGM fraction/covariance parameters"]:::train
		T1 --> T2 --> T3 --> T4 --> T5
	end

	subgraph Runtime["IGM INFERENCE"]
		direction LR
		R1["IGM state<br/>Debris, stress, slope,<br/>velocity and elevation"]:::runtime
		R2["100 m model grid<br/>Resample inputs if needed"]:::runtime
		R3["Run 049 features<br/>Four category forests<br/>Raw probabilities"]:::runtime
		R4["Presence sampling<br/>Spatial stochastic uses<br/>calibrated probabilities"]:::runtime
		R5["Fraction sampling<br/>Category marginals<br/>Rescale overfull sums"]:::runtime
		R1 --> R2 --> R3 --> R4 --> R5
	end

	subgraph Output["IGM OUTPUT"]
		direction LR
		O1["Native IGM grid<br/>Resample predictions"]:::output
		O2["Cliff state fields<br/>Four categories and total"]:::output
		O3["Debris SMB<br/>Blend using total<br/>cliff fraction"]:::output
		O1 --> O2 --> O3
	end

	Training -->|"Final run-049 model and parameters"| Runtime
	Runtime -->|"Native-grid fields"| Output
```

## Scope

Run 049 predicts four separate cliff categories on debris-covered glacier cells: stream-influenced, pond-influenced, crevasse-originated, and undefined. For each category, the model predicts presence probability. IGM uses these probabilities to draw a spatially correlated presence field, samples a positive cell-area fraction where present, and combines the four fractions into a total cliff fraction for the debris-SMB calculation.

The deployed model is `user/code/processes/cliff_prediction_models_run049.joblib` (50.54 MiB). Its category outputs are ordered as stream, pond, crevasse, and undefined. The IGM adapter is in `user/code/processes/cliff_prediction.py` and feature construction is in `user/code/processes/cliff_utils.py`.

## Training and Features

A category is present when its raw area fraction exceeds $10^{-3}$. Eligible training cells have positive debris thickness and finite targets for all categories. Half of each glacier's eligible cells were sampled with the seeded per-glacier sampling procedure. The final model was fitted to the sampled cells from all 67 glaciers, giving 9,956 training cells per category; there is no held-out set for that final fit.

Each category uses a binary random forest with 500 trees, minimum leaf size 5, maximum feature fraction 0.5, class-balanced bootstrap samples, and random seed 42. Non-finite features are replaced with medians estimated from that model's training sample.

The common local windows are 3 x 3 and 11 x 11 cells at 100 m. For the four base predictors (`velocity_Millan2022`, `dStress`, `debris_thickness`, `slope_rad`), this gives 20 local features: center, neighbor mean, and neighbor standard deviation for the 3 x 3 window, followed by neighbor mean and standard deviation for the 11 x 11 window. The 11 x 11 summaries exclude the center.

All categories include upstream summaries. Upstream and downstream traces use mean, minimum, maximum, and trend at 200, 500, and 1000 m, sampled along 50 m midpoint steps. Mean/minimum/maximum exclude the center; trend is the least-squares slope against distance, includes the center, and is expressed per 100 m. Upstream traces move backward against flow. Downstream traces move forward with flow. Only the stream model includes downstream features. Pond uses `elevation_AW3D` as a fifth predictor in its local and upstream features.

| Category | Features | Composition |
|---|---:|---|
| Stream | 116 | 20 local + 48 upstream + 48 downstream |
| Pond | 85 | 25 local + 60 upstream, including elevation |
| Crevasse | 68 | 20 local + 48 upstream |
| Undefined | 68 | 20 local + 48 upstream |

Training flow direction is derived from Millan velocity components smoothed over about 100 m. When speed is below 1 m yr$^{-1}$ or velocity is missing, direction falls back to the negative gradient of surface elevation smoothed over about 150 m. Feature samples are bilinear; missing path samples are handled by the model's training-median imputation.

## Five-Fold Evaluation

The 67 glaciers are grouped into five fixed folds, keeping each glacier wholly in one fold. Every fold model trains on the other four folds and predicts all eligible cells in its held-out glaciers. Fold-specific medians are estimated only from the training glaciers. Native-grid fold metrics score the seeded half-sample; the common-grid comparison scores 19,812 shared eligible 100 m cells across all glaciers.

For nested calibration evaluation, each outer fold's calibrator is fitted using inner glacier-held-out predictions from the other four folds, then assessed on the untouched outer glaciers. This avoids evaluating a calibrator on the same OOF probabilities used to fit it. Both the final model and the deployed calibrators are then fitted using all 67 glaciers' seeded samples and their five-fold OOF predictions, respectively.

### Calibration

Run 049 uses a per-category monotone Platt transform:

$$
p^{\rm cal}=\operatorname{logit}^{-1}\!\left(a+b\,\operatorname{logit}(\operatorname{clip}(p^{\rm raw},10^{-5},1-10^{-5}))\right),\qquad b>0.
$$

The fit minimizes weighted binary log loss, with equal total weight per glacier and a small penalty on the log-slope. The final coefficients are:

| Category | Intercept $a$ | Slope $b$ |
|---|---:|---:|
| Stream | -0.369751 | 0.748595 |
| Pond | -0.609068 | 1.002573 |
| Crevasse | -1.010939 | 0.745201 |
| Undefined | -0.643224 | 0.676620 |

On pooled outer-fold predictions at common 100 m cells, raw versus calibrated scores were:

| Category | Brier | Log loss | 10-bin ECE | ROC AUC |
|---|---:|---:|---:|---:|
| Stream | 0.1871 -> 0.1848 | 0.5541 -> 0.5494 | 0.0496 -> 0.0239 | 0.6847 -> 0.6832 |
| Pond | 0.1040 -> 0.1028 | 0.3430 -> 0.3404 | 0.0394 -> 0.0295 | 0.7651 -> 0.7647 |
| Crevasse | 0.0695 -> 0.0637 | 0.2438 -> 0.2286 | 0.0420 -> 0.0078 | 0.7913 -> 0.7895 |
| Undefined | 0.1791 -> 0.1752 | 0.5385 -> 0.5294 | 0.0674 -> 0.0283 | 0.6680 -> 0.6672 |

Pooled Brier score, log loss, and ECE improved for all categories; fold-level improvements were less consistent. Platt calibration preserves ranking, so ROC AUC changes little. The full fold metrics and reliability plot are in `049_final_100m_directional_5fold_cv_results/nested_platt_common_100m_metrics.csv`, `nested_platt_native_metrics.csv`, and `nested_platt_reliability.png`.

## IGM Inference

Run 049 predicts on a 100 m feature grid. The IGM state adapter resamples other grid resolutions to 100 m and maps predictions back to the native grid. Prediction eligibility is finite, positive debris thickness within the glacier mask. Flow tracing uses cells with finite `dStress` or velocity. The modeled `uvelsurf` and `vvelsurf` provide flow direction at inference; the model's velocity predictor is the modeled speed magnitude. Pond elevation uses `state.elevation_AW3D` when supplied, otherwise `state.usurf` as a proxy for the training `elevation_AW3D` raster.

Set `processes.debris_cover.smb.cliff_prediction.model_file` to `cliff_prediction_models_run049.joblib`. The matching parameters are in `cliff_prediction_parameters_run049.json`, which the adapter selects automatically when the run-049 model is chosen and no other parameter file is specified. Calibration defaults on for this backend; set `probability_calibration=false` to use raw forest probabilities. The default `presence_mode=spatial_stochastic` uses calibrated probabilities. `independent_stochastic` also uses calibrated probabilities without spatial presence correlation; `threshold` uses raw probabilities at the configured threshold.

Spatial presence fields and positive fraction magnitudes are sampled separately for each category. The run-049 parameter file retains the IGM category fraction distributions and spatial correlation ranges; these marginal distributions and ranges were not refitted as part of run 049. If category fractions sum above one, the default `rescale` policy scales them to sum to one. The resulting category fractions and their total are written to the IGM cliff state fields and used by the debris-SMB coupling.

## Limitations and Artifacts

The evaluation uses one fixed five-fold glacier partition. The common-grid cell metrics are pooled over glaciers, so larger glaciers contribute more cells to pooled scores. The nested outer-fold calibration assessment is the basis for using the Platt transforms; gains were not uniform in every fold. At inference, modeled velocity and the `state.usurf` elevation proxy differ from the observed velocity and `elevation_AW3D` used for training and should be validated for the target application.

The final model bundle, run-specific parameters, calibration script, nested metrics, and reliability plot are stored under `049_final_100m_directional_5fold_cv_results/`. The inference bundle is installed at `user/code/processes/cliff_prediction_models_run049.joblib` and is 50.54 MiB.