"""Legacy Content raw column order; independent reduced metadata schema."""
RAW_COLUMNS=['trial_id','time_ms','arduino_time_us','phase','piezo']
PLAN_COLUMNS=['trial_id','experiment_block_id','condition_id','cup_id','content_label','planned_split','protocol_id','sensor_placement_id']
TRIAL_COLUMNS=['trial_id','cup_id','content_group_id','content_label']
DETAIL_COLUMNS=['trial_id','planned_trial_id','experiment_block_id','condition_id','planned_split','session_id','content_sample_id','protocol_id','sensor_placement_id','piezo_channel','notes']
