import unittest
from pathlib import Path
from lora_lab import clean_records, read_jsonl, check_disjoint, format_prompt, response_stats, encode_example

ROOT=Path(__file__).resolve().parents[1]

class FakeTokenizer:
    eos_token_id=99
    def encode(self,text,add_special_tokens=False):
        return list(range(1,len(text.split())+1))

class LabTests(unittest.TestCase):
    def test_original_cleanup(self):
        clean,rejected=clean_records(read_jsonl(ROOT/"data/support_original.jsonl"))
        self.assertEqual(len(clean),15)
        self.assertEqual([r["reason"] for r in rejected],["placeholder"]*3)
    def test_duplicate_prompt(self):
        row={"instruction":"a","input":"b","output":"c"}
        self.assertEqual(clean_records([row,row])[1][0]["reason"],"duplicate_prompt")
    def test_invalid(self):
        self.assertEqual(clean_records([{"input":"something"}])[1][0]["reason"],"invalid_schema")
    def test_split(self):
        clean,_=clean_records(read_jsonl(ROOT/"data/support_original.jsonl"))
        heldout=read_jsonl(ROOT/"data/heldout.jsonl")
        self.assertEqual(len(heldout),6)
        check_disjoint(clean,heldout)
        with self.assertRaises(ValueError):
            check_disjoint(clean,clean)
    def test_masking(self):
        row={"instruction":"a","input":"b","output":"answer here"}
        enc=encode_example(row,FakeTokenizer(),100)
        self.assertTrue(all(x==-100 for x in enc["labels"][:-3]))
        self.assertEqual(enc["labels"][-3:],[1,2,99])
        with self.assertRaises(ValueError):
            encode_example(row,FakeTokenizer(),1)
    def test_prompt_and_repetition(self):
        row={"instruction":"a","input":"b","output":"SECRET"}
        self.assertNotIn("SECRET",format_prompt(row))
        self.assertTrue(response_stats("### Response: hello hello hello hello")["template_marker_repeated"])
        self.assertGreater(response_stats("a b c a b c a b c")["repeated_trigram_fraction"],0)
        self.assertTrue(response_stats("")["empty"])

if __name__=="__main__":
    unittest.main()
