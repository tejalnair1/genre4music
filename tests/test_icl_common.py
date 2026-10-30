import sys, unittest
from collections import Counter
sys.path.insert(0, "src")
from icl_common import (build_conversation, pick_demos, shot_order, summarize)

LABELS = [g for g in ["Rock", "Pop", "Folk", "Hip-Hop"] for _ in range(10)]
NAMES = ["Rock", "Pop", "Folk", "Hip-Hop"]

class T(unittest.TestCase):
    def test_nested_prefixes(self): # test shot sets are nested
        for strat in ("random", "balanced"):
            o = shot_order(LABELS, 1, strat)
            self.assertEqual(sorted(o), list(range(len(LABELS))))
            self.assertEqual(set(pick_demos(LABELS, 4, 1, strat)) - set(o[:8]), set())
            self.assertTrue(set(pick_demos(LABELS, 4, 1, strat)) <= set(pick_demos(LABELS, 8, 1, strat)))

    def test_balanced(self): # balanced sampling is balanced
        for k in (4, 8, 12):
            c = Counter(LABELS[i] for i in pick_demos(LABELS, k, 3, "balanced"))
            self.assertEqual(set(c.values()), {k // 4})
        c = Counter(LABELS[i] for i in pick_demos(LABELS, 6, 3, "balanced"))
        self.assertLessEqual(max(c.values()) - min(c.values()), 1)

    def test_seed_deterministic_and_varies(self): # seeds are deterministic and different seeds give different shots
        self.assertEqual(pick_demos(LABELS, 8, 5, "random"), pick_demos(LABELS, 8, 5, "random"))
        self.assertNotEqual(pick_demos(LABELS, 8, 5, "random"), pick_demos(LABELS, 8, 6, "random"))

    def test_conversation_audio_count(self): # The prompt has k+1 audio slots, ends on the query, and has the instruction exactly once
        for k in (0, 1, 5):
            conv = build_conversation(["Rock"] * k, NAMES)
            n_audio = sum(c["type"] == "audio" for m in conv if m["role"] == "user" for c in m["content"])
            self.assertEqual(n_audio, k + 1)          # k demos + query
            self.assertEqual(conv[-1]["role"], "user") # ends on the query
            instr = [c["text"] for m in conv for c in (m["content"] if isinstance(m["content"], list) else [])
                     if c["type"] == "text" and "genre classifier" in c["text"]]
            self.assertEqual(len(instr), 1)

    def test_summarize(self): # The metrics are correct on a small example.
        rows = [dict(label="Rock", pred="Rock"), dict(label="Pop", pred="Rock"), dict(label="Pop", pred="Pop")]
        s = summarize(rows, NAMES)
        self.assertAlmostEqual(s["accuracy"], 2 / 3)
        self.assertEqual(s["per_genre_recall"]["Pop"], 0.5)
        self.assertIsNone(s["per_genre_recall"]["Folk"])

if __name__ == "__main__":
    unittest.main()
