"""
Standalone test for shutdown weight logic.
Tests that weights are correctly allocated to the subnet owner hotkey.
"""
import unittest
import torch
from scalecodec.utils.ss58 import ss58_encode

SS58_FORMAT = 42  # Bittensor SS58 format


def decode_account_id(account_id_bytes):
    """Decode raw account bytes to SS58 string (mirrors bittensor chain_data.utils)."""
    if isinstance(account_id_bytes, tuple) and isinstance(account_id_bytes[0], tuple):
        account_id_bytes = account_id_bytes[0]
    return ss58_encode(bytes(account_id_bytes).hex(), SS58_FORMAT)


def build_shutdown_weights(hotkeys: list, owner_hotkey: str) -> torch.Tensor:
    """
    Build a weight tensor with 100% allocated to the owner hotkey.
    This mirrors the logic in BettensorValidator.build_shutdown_weights().
    """
    weights = torch.zeros(256, dtype=torch.float32)
    if not hotkeys or not owner_hotkey:
        return weights

    try:
        burn_index = hotkeys.index(owner_hotkey)
    except ValueError:
        return weights

    weights[burn_index] = 1.0
    return weights


class TestShutdownWeights(unittest.TestCase):

    def test_owner_hotkey_gets_full_weight(self):
        """Owner hotkey should receive weight=1.0, all others 0."""
        owner = "5DcErZoVeG7ZShXwKFgJURuGXmdAVwmYzyvLAgpPjrPznDMB"
        hotkeys = ["5Foo", "5Bar", owner, "5Baz"]

        weights = build_shutdown_weights(hotkeys, owner)

        self.assertEqual(len(weights), 256)
        self.assertEqual(weights[2].item(), 1.0)  # owner is at index 2
        self.assertEqual(weights.sum().item(), 1.0)  # only one non-zero

    def test_missing_owner_returns_zeros(self):
        """If owner hotkey not in metagraph, weights should be all zeros."""
        owner = "5NotInMetagraph"
        hotkeys = ["5Foo", "5Bar", "5Baz"]

        weights = build_shutdown_weights(hotkeys, owner)

        self.assertEqual(weights.sum().item(), 0.0)

    def test_decode_raw_owner_bytes(self):
        """Raw tuple bytes from chain should decode to proper SS58 address."""
        # Example raw bytes tuple as returned by metagraph.owner_hotkey (before decode)
        raw_bytes = (68, 73, 48, 186, 162, 250, 73, 178, 57, 186, 200, 145, 152, 54, 164, 229, 129, 0, 104, 17, 112, 34, 7, 188, 120, 240, 34, 45, 240, 122, 2, 87)

        decoded = decode_account_id(raw_bytes)

        # Should be a valid SS58 string starting with 5
        self.assertTrue(decoded.startswith("5"))
        self.assertEqual(len(decoded), 48)  # SS58 addresses are 48 chars

    def test_decode_nested_tuple(self):
        """Handles nested tuple format ((bytes,),) that sometimes appears."""
        raw_bytes = ((68, 73, 48, 186, 162, 250, 73, 178, 57, 186, 200, 145, 152, 54, 164, 229, 129, 0, 104, 17, 112, 34, 7, 188, 120, 240, 34, 45, 240, 122, 2, 87),)

        decoded = decode_account_id(raw_bytes)

        self.assertTrue(decoded.startswith("5"))


if __name__ == "__main__":
    unittest.main()
