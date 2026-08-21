"""
tests/test_cycle_detection.py

Unit tests for StreamingAMLGraphProcessor cycle detection.
Covers: cycle found, no cycle, fan-out unaffected, depth limit, known-mule priority.

Run: python -m pytest tests/test_cycle_detection.py -v
"""
import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.production.streaming_aml_graph import StreamingAMLGraphProcessor


def _tx(src, dst, email="e@test.com", device="dev-test", merchant="Merchant"):
    return {"account_from": src, "account_to": dst,
            "client_email": email, "device": device, "merchant": merchant}


def _commit(proc, src, dst):
    """Score then update (mirrors kafka_streaming call order)."""
    result = proc.score(_tx(src, dst))
    proc.update(_tx(src, dst))
    return result


class TestCycleDetection(unittest.TestCase):

    # ── A: 3-node cycle A→B→C→A ──────────────────────────────────────────────
    def test_A_three_node_cycle_detected(self):
        p = StreamingAMLGraphProcessor()
        _commit(p, "A", "B")   # commit A→B
        _commit(p, "B", "C")   # commit B→C
        result = p.score(_tx("C", "A"))  # score C→A: should find A→B→C→A

        self.assertTrue(result["cycle_detected"], "3-node cycle C→A must be detected")
        self.assertIn("A", result["cycle_path"])
        self.assertIn("B", result["cycle_path"])
        self.assertIn("C", result["cycle_path"])
        # Score must include the 0.35 cycle bonus
        self.assertGreaterEqual(result["aml_graph_score"], 0.35)
        # Reason must mention cycle
        reasons_combined = " ".join(result["aml_graph_reasons"])
        self.assertIn("Cycle", reasons_combined)

    # ── B: A→B alone — no cycle ──────────────────────────────────────────────
    def test_B_single_edge_no_cycle(self):
        p = StreamingAMLGraphProcessor()
        result = p.score(_tx("A", "B"))

        self.assertFalse(result["cycle_detected"], "Single edge must not trigger cycle")
        self.assertEqual(result["cycle_path"], "")

    # ── C: A→B, B→C, no return — no cycle ───────────────────────────────────
    def test_C_open_chain_no_cycle(self):
        p = StreamingAMLGraphProcessor()
        _commit(p, "A", "B")
        _commit(p, "B", "C")
        result = p.score(_tx("C", "D"))   # C→D, not back to A

        self.assertFalse(result["cycle_detected"], "Open chain C→D must not trigger cycle")

    # ── D: 4-node cycle A→B→C→D→A ───────────────────────────────────────────
    def test_D_four_node_cycle(self):
        p = StreamingAMLGraphProcessor()
        _commit(p, "A", "B")
        _commit(p, "B", "C")
        _commit(p, "C", "D")
        result = p.score(_tx("D", "A"))  # D→A closes the cycle

        self.assertTrue(result["cycle_detected"], "4-node cycle must be detected (within max_depth=4)")
        self.assertIn("A", result["cycle_path"])

    # ── E: depth limit — 5-node cycle exceeds max_depth=4 ───────────────────
    def test_E_depth_limit_five_node_not_detected(self):
        p = StreamingAMLGraphProcessor()
        _commit(p, "A", "B")
        _commit(p, "B", "C")
        _commit(p, "C", "D")
        _commit(p, "D", "E")
        result = p.score(_tx("E", "A"))  # 5 hops: A→B→C→D→E→A, max_depth=4

        # Depth=4 means we look up to 4 hops from E, so we can reach A at hop 4 (E→D is wrong)
        # Actually: BFS from E, max_depth=4: E→D is not an edge (D→E is), so no path E→...→A
        # The committed edges are A→B, B→C, C→D, D→E; there is no edge from E backward
        self.assertFalse(result["cycle_detected"],
            "5-node cycle should NOT be detected within max_depth=4 (no reverse edges)")

    # ── F: fan-out detection unaffected by cycle detection ───────────────────
    def test_F_fanout_unaffected(self):
        p = StreamingAMLGraphProcessor()
        _commit(p, "SRC", "DST1")
        _commit(p, "SRC", "DST2")
        _commit(p, "SRC", "DST3")
        result = p.score(_tx("SRC", "DST4"))

        # Fan-out should still work
        self.assertGreaterEqual(result["distinct_dests"], 3,
            "Fan-out detection must remain functional alongside cycle detection")
        reasons = " ".join(result["aml_graph_reasons"])
        self.assertIn("Fan-out", reasons)
        # No cycle in this topology
        self.assertFalse(result["cycle_detected"])

    # ── G: cycle path string format ──────────────────────────────────────────
    def test_G_cycle_path_format(self):
        p = StreamingAMLGraphProcessor()
        _commit(p, "ACC-A", "ACC-B")
        _commit(p, "ACC-B", "ACC-C")
        result = p.score(_tx("ACC-C", "ACC-A"))

        self.assertTrue(result["cycle_detected"])
        # Path must be human-readable: ACC-C → ACC-A → ACC-B → ACC-C
        # (src=ACC-C, dst=ACC-A, raw=[ACC-A, ACC-B, ACC-C])
        # full = [ACC-C, ACC-A, ACC-B, ACC-C]
        path = result["cycle_path"]
        self.assertIn(" → ", path, "Cycle path must use ' → ' separator")
        parts = path.split(" → ")
        # First and last node should both be the source (ACC-C)
        self.assertEqual(parts[0], parts[-1], "Cycle path must start and end at same node")

    # ── H: self-loop ignored ──────────────────────────────────────────────────
    def test_H_self_loop_ignored(self):
        p = StreamingAMLGraphProcessor()
        result = p.score(_tx("ACC-A", "ACC-A"))

        self.assertFalse(result["cycle_detected"],
            "Self-loop (src==dst) must not trigger cycle detection")

    # ── I: UNK accounts ignored ───────────────────────────────────────────────
    def test_I_unk_accounts_ignored(self):
        p = StreamingAMLGraphProcessor()
        result = p.score(_tx("", ""))   # both normalize to UNK

        self.assertFalse(result["cycle_detected"],
            "UNK accounts must not trigger cycle detection")

    # ── J: _find_cycle returns correct raw path ───────────────────────────────
    def test_J_find_cycle_raw_path(self):
        p = StreamingAMLGraphProcessor()
        p.update(_tx("A", "B"))  # direct update, bypass score
        p.update(_tx("B", "C"))
        raw = p._find_cycle("A", "B", max_depth=4)

        # From B, look for A: B→C is the only edge, C has no outgoing edges yet → no path
        self.assertEqual(raw, [], "No path B→...→A because C has no outgoing edges yet")

        # Now add C→A
        p.update(_tx("C", "A"))
        raw2 = p._find_cycle("A", "B", max_depth=4)
        # From B, look for A: B→C→A — found
        self.assertEqual(raw2, ["B", "C", "A"],
            "_find_cycle must return [B, C, A] for the 3-node cycle")


if __name__ == "__main__":
    unittest.main(verbosity=2)
