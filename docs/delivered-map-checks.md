# Independent checks on a delivered map

DroneStrata can measure the camera reconstruction, the orthomosaic and the DSM against independently surveyed targets. It also measures direct image coverage of the requested parcel and displacement across identified seams. Register the survey and the assessment plan before building. Use the exact GeoTIFF exported by the run for all map marks.

## Build

1. Inspect the project photos. Prepare a `dronestrata.survey-points/v1` file. Each physical point has one ID, a control or check role, projected easting and northing, height, target type, reference survey uncertainty and source-image observations. Declare the horizontal EPSG code, metre units, reference epoch, vertical datum, survey method and date. Image filenames and coordinates refer to the stored image array. Use the declared `corner` or `center` origin. The admission check flags a display rotation that makes the frame ambiguous. The survey CLI also imports point and observation tables or MicMac XML.

   ```sh
   python -m dronestrata.survey_points validate survey.json --photos /path/to/photos
   ```

2. Define the requested parcel, tolerances, independent survey basis, epoch basis and sampling decisions. The example below shows the shape of a plan. Supply the actual parcel coordinates and all eligible IDs from the survey. Each repeat ID and surface check ID must be on the check roster. A seam window is a preselected search rectangle in the survey CRS. Use a window small enough to identify the physical seam feature unambiguously.

   ```json
   {
     "evidence_kind": "field",
     "horizontal_rmse_m": 0.10,
     "vertical_rmse_m": 0.15,
     "aoi_bounds": [442000, 9112000, 442100, 9112100],
     "strata": {"east parcel": [442050, 9112000, 442100, 9112100]},
     "map_coordinate_epoch": "2026.0",
     "epoch_basis": "Reference realization, epoch and source of the map coordinates",
     "independence_basis": "How the survey and checks were withheld from all fitting and tuning",
     "surface_check_ids": ["K01", "K02"],
     "repeat_ids": ["K01", "K02"],
     "seam_ids": ["roof_edge"],
     "seam_windows": {"roof_edge": [442053, 9112037, 442059, 9112042]}
   }
   ```

   For an irregular parcel, use `aoi_polygon` with GeoJSON Polygon geometry in **projected survey metres**. Close the rings and include interior rings for exclusions. Either omit `aoi_bounds` or use its exact envelope. The coverage denominator includes areas outside the produced map. A height check belongs on the surface returned by the DSM. State how changes between surveying and flying were ruled out in `epoch_basis`. Use `fixture` for synthetic or engineering data. The application treats the field declaration as an operator assertion.

3. In **Automatic build plan → Independent map checks**, upload both JSON files and choose **Freeze survey and plan**. The project stores the receipt and the run binds the exact survey bytes and plan. COLMAP measures triangulated checks in its georeferenced camera frame. For a survey-controlled MicMac build, select **MicMac** and **Ground control** in Expert controls. The engine requires at least three noncollinear controls with usable marks and fits only those controls. Supply legacy GCP XML through the separate legacy workflow. MicMac photo-GPS georeferencing supports a horizontal comparison when the transform is measurable. A controlled orientation can supply the survey epoch and height datum. A missing or mismatched reference limits the affected result.

## Review and export

1. Open the finished run in **Review → Independent map checks**. Camera, ortho, DSM, coverage and seams each have a separate result. Download the blind marking template and supply the observer with the exact ortho and target identification information. Keep reference coordinates and residuals withheld until marking is complete. The template carries hashes, check IDs, repeat IDs and seam windows.
2. The first observer records continuous GDAL pixel coordinates from the top-left corner. The centre of the first pixel is `(0.5, 0.5)`. A second observer independently marks the preselected repeat targets. At each seam record the two visible positions of the same physical feature within its frozen window. For a feature the observer cannot identify, omit the observation. The scorer retains its frozen ID and reports the missing evidence. Example entries for the downloaded template follow.

   ```json
   {
     "observer": "observer-a",
     "blind_to_survey": true,
     "repeat_observer": "observer-b",
     "repeat_blind": true,
     "marks": [{"id": "K01", "column": 12.5, "row": 20.5}],
     "repeat_marks": [{"id": "K01", "column": 12.4, "row": 20.6}],
     "seams": [{"id": "roof_edge", "left": {"column": 103.5, "row": 41.0}, "right": {"column": 104.2, "row": 41.3}}]
   }
   ```

3. Keep the schema, pixel convention and both hashes from the template. Upload the completed file and score it once both observers have finished. A later submission may add observations for diagnostics. Recorded observations and observer identities are immutable, and additions made after seeing scores cannot promote the project to measured pass.
4. Select **Require a passing independent map assessment** in Export for a delivery that requires an independently assessed product. It requires a passing field assessment and an accepted product without a QA override. The package includes the assessment, the product identities and checksums. The local private input store holds the raw survey and source-image marks. An ordinary export records the available assessment status. Older unassessed runs remain available through their existing workflow. A COLMAP resume inherits the bound plan from its checkpoint.

The CLI also accepts larger local files within the survey size limit. Pass the admission receipt's `plan_id` as `accuracy_plan_id` in the normal build configuration.

```sh
python -m dronestrata.delivery_accuracy admit survey.json plan.json
python -m dronestrata.delivery_accuracy review /path/to/completed/run raster-marks.json
```

## Reading the result

- Signed error is measured minus surveyed. Each component reports raw RMSE, survey uncertainty, the root-sum-square combination used for the decision, signed bias, counts and missing checks. The DSM scorer uses its native containing cell, valid-data mask, band scale and offset. The output records the map and survey epochs. A declared epoch conflict prevents comparison.
- The internal engineering screen requires at least 20 eligible checks for each requested positional component, all four quadrants, at least half the mapped area spanned by the check hull, and an eligible check in each occupied cell of a three-by-three grid for the delivered raster. Each declared stratum is evaluated separately. Reference survey RMSE may use at most half the target budget. The independent repeat P95 in metres must also fit half the horizontal budget.
- The coverage gate requires at least 98% direct support of the frozen parcel and no enclosed unsupported component larger than 4 m². It reports the measured alpha fraction separately. COLMAP uses winning source pixels, source overlap, directly reconstructed surface and the renderer's sampled RGB agreement. MicMac uses grid-verified native Tawny source labels with the measured alpha mask. These observations describe processing support. Independent target measurements establish positional error. The default seam gate is P95 ≤2 pixels over the frozen, observed seam roster.
- A failed measurement, missing evidence and a passed measurement have different meanings. An accepted legacy product can still have untested absolute accuracy. This screen supports a project-level engineering decision. Field conformance to a positional accuracy standard and comparative performance across sites require their own evidence.

The run-level result is `QA/accuracy_report.json`. It includes the frozen plan ID, product and survey hashes, component results and a link by hash to the previous report. Assessments, source manifests and any failed candidate are local to the project. For the exact score calculation, see the [camera evaluator](../dronestrata/accuracy_check.py) and [raster evaluator](../dronestrata/delivered_rasters.py).
