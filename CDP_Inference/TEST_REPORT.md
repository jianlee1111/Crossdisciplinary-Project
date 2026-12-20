# STEP 01 TEST REPORT

- static_five_models: PASS
- model_mutation_blocked: PASS
- missing_model_blocked: PASS
- schedule_mutation_blocked: PASS
- contract_mutation_blocked: PASS
- core_runtime_mismatch_blocked: PASS
- content_runtime_mismatch_blocked: PASS
- routing_stub_all_experts: PASS
- routing_no_fallback: PASS
- required_nan_abstains: PASS
- compile: PASS

## Source checks
- Export v2 artifact SHA256: 33/33
- Weight source SHA256: 6/6
- Temperature training source SHA256: matched
- Content training artifacts: 9/9
- Content training code: 32/32
- Integrated schedule: 72/72 historical receipts matched
- New Content golden expected predictions: 12 cases, verified lineage, not yet rerun.

## Not verified
- Actual joblib deserialization/prediction: blocked by runtime mismatch in the available Python environment.
- Core exact stored prediction parity: pending exact final evaluation artifacts.
- Windows hardware, live acquisition, GUI, Raw-to-Feature: later stages.
- Source exports authorize no deployment. Selected exploratory models remain exploratory.
