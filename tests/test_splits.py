"""Check the deterministic split of training policies into train and validation."""

import unittest

from agreewise.splits import VALIDATION_POLICIES, split_train_policies


class SplitTest(unittest.TestCase):
    def test_split_is_deterministic_and_disjoint(self):
        ids = [f"policy_{i}" for i in range(27)]
        train, validation = split_train_policies(ids)
        self.assertEqual((train, validation), split_train_policies(reversed(ids)))
        self.assertEqual(len(validation), VALIDATION_POLICIES)
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(sorted(train + validation), sorted(ids))

    def test_seed_changes_the_split(self):
        ids = [f"policy_{i}" for i in range(27)]
        self.assertNotEqual(split_train_policies(ids, seed=1)[1], split_train_policies(ids, seed=2)[1])

    def test_rejects_bad_validation_size(self):
        for n in (0, 2, 3):
            with self.assertRaises(ValueError):
                split_train_policies(["a", "b"], n_validation=n)


if __name__ == "__main__":
    unittest.main()
