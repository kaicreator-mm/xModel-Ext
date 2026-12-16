"""Explicit server-owned extension binding for the bounded native fixture.

This function constructs the fixed handler map; it does not start a run,
authenticate arbitrary application assets or grant execution authority.
"""
from ..contracts import require
from ..contracts.extension_sdk import recovery_extension
from .recovery import CAP,VERSION,recovery_handler

def bind_recovery_fixture(extension,namespace,**trusted_inputs):
    require(namespace=="engineering_fixture" and extension==recovery_extension(),
            "only the exact verified native recovery fixture binding is supported")
    require(extension.capability.capability_id==CAP and extension.support.adapter_version==VERSION,
            "native extension identity mismatch")
    return {CAP:recovery_handler(**trusted_inputs)}
