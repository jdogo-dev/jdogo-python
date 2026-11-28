import unittest
import json
import os
from jdogo.optimizer import optimize, OptimizationResult

class TestOptimizerReceipt(unittest.TestCase):
    def test_basic_receipt(self):
        data = [{'id': i, 'name': f'item_{i}'} for i in range(20)]
        res = optimize(data)
        self.assertIsInstance(res, OptimizationResult)
        text, receipt = res
        self.assertEqual(receipt['chosen'], 'jdogo')
        self.assertEqual(receipt['reason'], 'fewest tokens')
        self.assertIn('measured', receipt['tokenizer'])
        self.assertIsInstance(receipt['candidates'], list)
        self.assertEqual(len(receipt['candidates']), 3)
        self.assertEqual(receipt['instructionTokens'], 41)
        self.assertGreater(receipt['savedTokens'], 0)
        self.assertGreater(receipt['savedPercent'], 0)
        self.assertIsNone(receipt['fallback'])
        self.assertGreater(len(text), 0)

    def test_vectors(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        vpath = os.path.join(root, 'optimizer_receipt_vectors.json')
        with open(vpath, 'r', encoding='utf-8') as f:
            v = json.load(f)
        for case in v['cases']:
            res = optimize(case['data'])
            self.assertEqual(res.receipt['chosen'], case['expected_chosen'], f"{case['name']}: chosen mismatch")
            self.assertEqual(res.receipt['reason'], case['expected_reason'], f"{case['name']}: reason mismatch")
            self.assertIn(res.receipt['chosen'], ('jdogo', 'json', 'toon'))

if __name__ == '__main__':
    unittest.main()
