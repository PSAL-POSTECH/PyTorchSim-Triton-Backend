"""A JSON spec, as the Triton backend's pytorchsim_spec option carries it: each tensor's memory, sizes and strides reach
its Arg; a field JSON_FIELDS or ARG_FIELDS does not name, or a tensor no slot of the scratchpad holds, is refused.
    python3 tests/passes/json_spec_cases.py        exit 0 iff every case holds"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.contract.kernel_spec import spec_from_json  # noqa: E402
from pytorchsim_triton_compiler.contract.scratchpad import scratchpad_layout  # noqa: E402

SIGNATURE = {"in_ptr0": "*i8", "in_ptr1": "*i8", "out_ptr0": "*i32", "xnumel": "i32"}
ARGS = [{"role": "in", "shape": [64]}, {"role": "in", "shape": [64]}, {"role": "out", "shape": [64]}]


def _json(first=None, **kw):
    args = [dict(ARGS[0], **(first or {})), *ARGS[1:]]
    return json.dumps(dict(name="probe", signature=SIGNATURE, args=args, grid=[1], **kw))


def _refused(text, said):
    try:
        spec_from_json(text)
    except ValueError as e:
        assert said in str(e), e
        return
    raise AssertionError(f"taken: {text}")


def a_tensor_states_its_memory_sizes_and_strides():
    x = spec_from_json(_json({"memory": "scratchpad", "sizes": [4, 16], "strides": [16, 1]})).args[0]
    assert (x.memory, x.sizes, x.strides, x.shape) == ("scratchpad", (4, 16), (16, 1), (64,)), x


def a_tensor_that_states_none_is_a_row_of_its_storage_in_dram():
    x = spec_from_json(_json()).args[0]
    assert (x.memory, x.sizes, x.strides) == ("dram", (64,), (1,)), x


def a_transposed_tensor_is_laid_out_by_the_dimension_that_steps_one():
    at = spec_from_json(_json({"memory": "scratchpad", "sizes": [16, 4], "strides": [1, 16]})).args[0].layout(8)
    assert (at.rows, at.columns, at.lane_rounds, at.padded_rows, at.rows_per_lane) == (4, 16, 2, 8, 16), at
    assert at.position(16 + 9) == (1, 8 + 1), at.position(25)


def a_tensor_short_in_its_last_dimension_is_laid_out_by_the_longest():
    at = spec_from_json(_json({"memory": "scratchpad", "sizes": [32, 2], "strides": [2, 1]})).args[0].layout(16)
    assert (at.rows, at.columns, at.step, at.lane_rounds, at.rows_per_lane) == (2, 32, 2, 2, 16), at
    assert [at.position(at.element(k)) for k in (0, 1, 2, 33, 63)] == [(0, 0), (0, 1), (1, 0), (0, 9), (15, 9)]
    at = spec_from_json(_json({"memory": "scratchpad", "sizes": [2, 16, 2], "strides": [32, 2, 1]})).args[0].layout(16)
    assert [at.position(at.element(k)) for k in (0, 1, 2, 32, 33)] == [(0, 0), (0, 1), (1, 0), (0, 2), (0, 3)], at


def a_dimension_shorter_than_the_sublanes_lies_outside_a_longer_one():
    at = scratchpad_layout((8, 16, 2), (32, 2, 1), 16)
    assert [at.position(at.element(k)) for k in (0, 1, 2, 32, 33)] == [(0, 0), (0, 8), (1, 0), (0, 1), (0, 9)], at
    at = scratchpad_layout((8, 3, 16), (48, 16, 1), 16)
    assert [at.position(at.element(k)) for k in (0, 1, 16, 48, 49)] == [(0, 0), (1, 0), (0, 8), (0, 1), (1, 1)], at


def a_product_of_equal_slots_is_laid_out_by_its_longer_dimension():
    assert scratchpad_layout((64, 32), (32, 1), 16).columns == 32
    at = scratchpad_layout((64, 32), (32, 1), 16, "dot")
    assert (at.columns, at.step, at.rows_per_lane) == (64, 32, 128), at


def a_tensor_a_call_takes_is_laid_out_in_its_dimensions():
    at = scratchpad_layout((10, 16, 4), (4, 40, 1), 8, "call")
    assert (at.columns, at.step, at.rows_per_lane) == (4, 1, 160), at
    assert [at.position(at.element(k)) for k in (0, 1, 4, 40)] == [(0, 0), (1, 0), (0, 16), (0, 1)], at


def a_field_no_table_names_is_refused():
    _refused(_json(on_chip=[0]), "on_chip")
    _refused(_json({"space": 1}), "space")


def a_scratchpad_tensor_no_slot_holds_is_refused():
    _refused(_json({"memory": "sram"}), "Arg.memory")
    _refused(_json({"memory": "scratchpad", "sizes": [4, 8], "strides": [16, 1]}), "storage of 64")
    _refused(_json({"memory": "scratchpad", "sizes": [4, 16], "strides": [32, 1]}), "not dense")


CASES = [a_tensor_states_its_memory_sizes_and_strides,
         a_tensor_that_states_none_is_a_row_of_its_storage_in_dram,
         a_transposed_tensor_is_laid_out_by_the_dimension_that_steps_one,
         a_tensor_short_in_its_last_dimension_is_laid_out_by_the_longest,
         a_dimension_shorter_than_the_sublanes_lies_outside_a_longer_one,
         a_product_of_equal_slots_is_laid_out_by_its_longer_dimension,
         a_tensor_a_call_takes_is_laid_out_in_its_dimensions,
         a_field_no_table_names_is_refused,
         a_scratchpad_tensor_no_slot_holds_is_refused]

if __name__ == "__main__":
    failed = 0
    for case in CASES:
        try:
            case()
            print("PASS ", case.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL ", case.__name__, "--", type(e).__name__, e)
    sys.exit(1 if failed else 0)
