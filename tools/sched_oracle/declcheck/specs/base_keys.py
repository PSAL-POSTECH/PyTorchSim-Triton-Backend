"""The base v6e machine keys the specs vary: TOGSim configs/tpuv6e.yml's coprocessor block (every key the v6e model
requires; fb3ad5f) and vpu_num_lanes. Test code."""
BASE_V6E = {"tpu_mxu_queue_entries": 512, "tpu_mxu_delay_cycles": 187, "tpu_mxu_registers": 2,
            "tpu_mxu_issue_slots": 2, "tpu_mxu_word_a_cycle": 1, "tpu_mxu_int8_macs_per_pe": 2, "tpu_mxu_units": 2,
            "tpu_xlu_input_entries": 256, "tpu_xlu_fold_latency_cycles": 137, "tpu_xlu_move_latency_cycles": 123,
            "tpu_xlu_issue_width": 2, "tpu_xlu_units": 2, "tpu_xlu_bytes_per_cycle": 1024,
            "tpu_xlu_exchange_32bit_latency_cycles": 123, "tpu_xlu_exchange_16bit_latency_cycles": 97,
            "tpu_xlu_output_entries": 392, "tpu_sfu_latency_cycles": 10, "tpu_sfu_queue_registers": 16,
            "tpu_misc_issue_width": 2, "vpu_num_lanes": 128}
BASE_RDU = dict(BASE_V6E, rdu_latency_cycles=96, rdu_queue_registers=16, rdu_result_entries=4)
