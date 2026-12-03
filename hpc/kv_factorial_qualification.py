"""Keep original numerical gates distinct from streaming diagnostic admission."""


def classify(cached_error,max_logit,relative_l2,target_ce,repeated_parallel=None,repeated_streaming=None):
    mixed=max_logit<.01 and relative_l2<.001 and target_ce<.001
    # This is a separate diagnostic admission, never a replacement gate pass.
    cached_exact=cached_error==0.
    diagnostic=cached_exact and (mixed or (repeated_parallel is True and repeated_streaming is True))
    return {'original_mixed_gate_passed':mixed,'cached_oracle_exact':cached_exact,
            'streaming_diagnostic_allowed':diagnostic,
            'qualification':'all_original_checks_passed' if mixed and cached_exact else 'FAILED_ORIGINAL_MIXED_GATE_DIAGNOSTIC_ONLY'}
