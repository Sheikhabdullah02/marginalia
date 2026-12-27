import unittest

import numpy as np

import marginalia as m


class Marginalia(unittest.TestCase):
    def test_units_do_not_change_the_answer(self):
        # Without scaling inside the model, a column measured in larger units would take over.
        larger = m.everything * np.r_[1000, np.ones(12)]
        plain = m.svm(kernel="rbf").fit(m.everything, m.y).predict(m.everything)
        self.assertTrue((m.svm(kernel="rbf").fit(larger, m.y).predict(larger) == plain).all())

    def test_a_tiny_c_calls_every_wine_the_same(self):
        self.assertEqual(len(set(m.svm(kernel="rbf", C=0.01).fit(m.two, m.y).predict(m.two))), 1)

    def test_scores_match_the_readme(self):
        self.assertEqual(m.folds.get_n_splits(), 100)
        for data, expected in ((m.two, 81.1), (m.everything, 98.1)):
            score = 100 * m.cross_val_score(m.svm(kernel="rbf"), data, m.y, cv=m.folds).mean()
            self.assertAlmostEqual(score, expected, delta=0.5)


if __name__ == "__main__":
    unittest.main()
