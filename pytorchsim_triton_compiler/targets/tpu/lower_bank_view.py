"""tpu-lower-bank-view: every pytorchsim.bank_view written back as the memref.reinterpret_cast to its result type, whose
strided layout is all the view states."""
from ...dialect.pytorchsim import BankViewOp
from ...passes.utils.bank_layout import lower_bank_views

MARKERS = (BankViewOp.OPERATION_NAME,)


def run(module, **_):
    """Each bank view its cast."""
    lower_bank_views(module)
