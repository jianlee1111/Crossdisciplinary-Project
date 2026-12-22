# Demo quality update (STEP04)
Close GUI before replacing all three code/manifest files. Includes previous Content endpoint fix.
Normal Weight path uses original 80% RAW_MATCHED support. Only if that fails, all three phases have at least 90% nominal recorded rows and each has at least 75% matched support, allow 75% threshold using unchanged feature equations. Diagnostics explicitly mark WARN and demo_relaxation_used. This is exploratory, not validated accuracy or an alternative model.
Keep capture/robot receipt, hashes, ADC, clock, phase checks and Stiffness ABSTAIN unchanged.
Actual raw.zip: T001/T005 stopped; T004 unconfirmed Robot; T002 constant position proxy unavailable; T003/T006/T007 all five features ready. T002/T003/T004/T006/T007 Content ready. 66/66 archived feature vectors reproduced. Synthetic timestamp-gap tests based on T006 copy: 76% accepted; 72% and fewer than 90% nominal rows rejected. Static audit and 27 kernel hashes pass. Windows model prediction not tested here.
