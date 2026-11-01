import unittest

from analyze_classic_diagnostics import tick_size


class SetTickSizeTests(unittest.TestCase):
    def test_set_price_tiers(self):
        self.assertEqual(tick_size(1.99), 0.01)
        self.assertEqual(tick_size(2.0), 0.02)
        self.assertEqual(tick_size(5.0), 0.05)
        self.assertEqual(tick_size(10.0), 0.10)
        self.assertEqual(tick_size(25.0), 0.25)
        self.assertEqual(tick_size(100.0), 0.50)
        self.assertEqual(tick_size(200.0), 1.00)


if __name__ == "__main__":
    unittest.main()
