"""The base v6e machine keys the specs vary (the proof of concept's base machine, the tutorial image's tpuv6e). Test code."""
BASE_V6E = {"tpu_mxu_queue_entries": 512, "tpu_mxu_delay_cycles": 187, "tpu_mxu_registers": 2,
            "tpu_mxu_issue_slots": 2, "tpu_mxu_word_a_cycle": 1, "tpu_xlu_queue_entries": 256,
            "tpu_xlu_latency_cycles": 137, "tpu_xlu_move_latency_cycles": 123, "tpu_xlu_elements_per_cycle": 16,
            "tpu_xlu_issue_per_cycle": 2, "tpu_sfu_latency_cycles": 10, "tpu_sfu_queue_registers": 16,
            "vpu_num_lanes": 128}
BASE_RDU = dict(BASE_V6E, rdu_latency_cycles=96, rdu_queue_registers=16, rdu_result_entries=4)
