"""Fixed, versioned STEP08 candidate policy. Not a training authorization."""
VERSION = 'alternative_processing_v1'
ADC_MAX = 16383
ADC_NEAR_HIGH_FRACTION = .025  # matches existing adc_review; low rail only, no low-near rule
ADC_MIN_RETAIN = .90
GAP_PERIODS = 3.0
WELCH_WINDOWS = (1.0, .5)
NOTCH_HZ = 60.0
NOTCH_Q = 30.0
ROBOT_MAX_BRACKET_MS = 60.0  # 3 nominal 50-Hz intervals, exploratory
ROBOT_MIN_COVERAGE = .95
ROBOT_POSITIVE_RECEIPT_TOL_S = 30.0  # screening, not clock calibration
ROBOT_LONG_RECEIPT_LAG_S = 60.0
WEIGHT_MEDIAN_SAMPLES = 5  # 100 ms nominal, full windows only
PROFILES = {
 'material': ('FSR_RAW','FSR_RAIL_MASK','FSR_NEAR_RAIL_MASK','FSR_ROBUST','IMU_TIME','IMU_FREQ_1S','IMU_FREQ_0P5S'),
 'content': ('FREQ_BASELINE','FREQ_NOTCH','FREQ_SHORT','FREQ_NOTCH_SHORT'),
 'stiffness': ('STIFF_NEAREST_MATCHED','STIFF_LINEAR_MATCHED','STIFF_ROBUST_LINEAR'),
 'weight': ('WEIGHT_RAW','WEIGHT_RAW_MATCHED','WEIGHT_SMOOTH','WEIGHT_DYNAMIC','WEIGHT_COMBINED'),
}
# Only compare candidate profiles within modality on common trial IDs and folds.
# No Cartesian product search; no holdout inspection. No absolute physical units for robot.
