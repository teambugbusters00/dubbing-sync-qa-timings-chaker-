import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from demo.make_fixture import generate
from dub_sync_qa import Cue, read_srt, review

class DubSyncTests(unittest.TestCase):
    def test_real_wav_cli_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            generate(folder)
            cmd = [sys.executable, "dub_sync_qa.py", str(folder/"expected.srt"),
                   str(folder/"dubbed.wav"), "--json"]
            p = subprocess.run(cmd, capture_output=True, text=True, check=True)
            x = json.loads(p.stdout)
            self.assertEqual([r["flags"] for r in x["cues"]],
                [[], ["late_start"], ["early_end"], ["missing_activity"], ["late_start","late_end"]])
            self.assertEqual(x["cues"][1]["offsets"]["start_ms"], 300)
            self.assertEqual(x["unassigned_activity_ms"], [[8100, 8350]])
            self.assertEqual(subprocess.run(cmd+["--fail-on-flags"], capture_output=True).returncode, 1)

    def test_exact_tolerance_passes(self):
        x = review([Cue(1,100,1000,"")],[(280,1000)],2000)
        self.assertEqual(x["review_cues"],0)

    def test_missing_vs_truncated(self):
        x = review([Cue(1,100,500,""),Cue(2,800,1000,"")],[],600)
        self.assertEqual(x["cues"][0]["flags"],["missing_activity"])
        self.assertEqual(x["cues"][1]["flags"],["reference_extends_past_audio"])

    def test_equal_overlap_is_ambiguous(self):
        x = review([Cue(1,0,300,""),Cue(2,300,600,"")],[(0,600)],700)
        self.assertTrue(all(r["flags"]==["ambiguous_activity"] for r in x["cues"]))

    def test_overlapping_reference_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.srt"
            p.write_text("1\n00:00:00,000 --> 00:00:01,000\na\n\n2\n00:00:00,500 --> 00:00:01,500\nb")
            with self.assertRaises(ValueError):
                read_srt(p)

if __name__ == "__main__":
    unittest.main()
