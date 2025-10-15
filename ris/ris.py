class RIS:
    """
    Reconfigurable Intelligent Surface (RIS) model.

    This implementation uses a simplified gain model where ideal_gain_db
    represents the net effective SNR enhancement (G_RIS - E_phase) from
    the paper's Equation (22). This approach is appropriate for Monte Carlo
    simulation-based information-theoretic analysis.

    Example: For N=256 elements with 10° phase error standard deviation,
    the net gain is approximately 20 dB (24 dB ideal gain - 4 dB phase loss).
    """

    def __init__(self, num_elements=256, ideal_gain_db=10):
        self.num_elements = num_elements
        self.ideal_gain_db = ideal_gain_db  # Net effective gain (G_RIS - E_phase)

    def apply_ris_gain(self, snr_db):
        """
        Apply RIS gain enhancement to SNR.

        Implements simplified version of Equation (22): SNR_eff = SNR_0 + G_RIS - E_phase
        Uses pre-calculated net gain for computational efficiency in simulations.
        See paper Section 4.5 for theoretical framework.
        """
        effective_snr_db = snr_db + self.ideal_gain_db
        return effective_snr_db