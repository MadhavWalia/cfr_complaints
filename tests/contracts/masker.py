from __future__ import annotations

from cfr_v2.redaction import PII_TOKEN, align_masked

# Invented: example.com and 555 numbers.
TEXT = "Customer: write to avery.lindqvist@example.com about the fee. Agent: noted, the fee was $39.\nCustomer: thanks."


class MaskerContract:
    """Give ``implementation``, a masker, as a fixture."""

    def test_personal_data_becomes_the_token_and_the_rest_is_untouched(self, implementation):
        masked = implementation.mask(TEXT)
        assert "avery.lindqvist@example.com" not in masked and PII_TOKEN in masked
        # the ranges it replaced can be found again, which is how redaction gets its offsets (LDR-0010)
        removed = [TEXT[start:end] for start, end in align_masked(TEXT, masked, PII_TOKEN)]
        assert any("avery.lindqvist@example.com" in r for r in removed)

    def test_text_without_personal_data_comes_back_as_it_was(self, implementation):
        for text in ("The fee was reversed.", "", "  two  spaces\nand a line "):
            assert implementation.mask(text) == text

    def test_the_same_text_is_masked_the_same_way(self, implementation):
        assert implementation.mask(TEXT) == implementation.mask(TEXT)

    def test_it_names_its_version(self, implementation):
        """Stored with every redaction, so a change of masker can be told."""
        assert isinstance(implementation.version, str) and implementation.version
