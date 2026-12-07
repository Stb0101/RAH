import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file
from rah.io import load_encoder, test_shards
from rah.retrieval import top1


class ReleaseTest(unittest.TestCase):
    def test_reference_ids(self):
        path = Path(__file__).resolve().parents[1] / "reference/s1_captions.json"
        preds = json.loads(path.read_text())
        self.assertEqual(set(preds), set(map(str, range(982))))
        self.assertTrue(all(isinstance(v, str) and v.strip() for v in preds.values()))

    def test_retrieval_directions(self):
        sim = torch.tensor([[1., 3., 0.], [0., 2., 0.], [0., 0., 1.]])
        self.assertTrue(torch.allclose(top1(sim), torch.tensor([2/3, 2/3])))
        sim[0, 0] = 2.5
        sim[0, 1] = 2.1
        self.assertTrue(torch.allclose(top1(sim), torch.tensor([2/3, 1.])))

    def test_missing_shards_and_wrong_task(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                test_shards(temp, 1)
            p = Path(temp) / "wrong.safetensors"
            save_file({"x": torch.ones(1)}, str(p), metadata={"task": "caption"})
            with self.assertRaisesRegex(ValueError, "retrieval"):
                load_encoder(p, temp, "retrieval", "cpu")


if __name__ == "__main__":
    unittest.main()
