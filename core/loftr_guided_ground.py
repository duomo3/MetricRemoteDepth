from .loftr_motion import LoFTRMatcher


class LoFTRCoarseMatcher(LoFTRMatcher):
    initializer_name = "LoFTR"
    diagnostic_prefix = "coarse_loftr"
