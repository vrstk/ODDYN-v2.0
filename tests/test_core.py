import math
import unittest
from oddyn.core import (expected_value, binary_ev, binary_break_even, payout,
    proportional_no_vig, price_clv, brier, log_loss, poisson_pmf, score_matrix, football_markets)

class CoreTests(unittest.TestCase):
    def test_binary_ev(self): self.assertAlmostEqual(binary_ev(2,.55),.1)
    def test_break_even(self): self.assertAlmostEqual(binary_break_even(2),.5)
    def test_void(self): self.assertAlmostEqual(expected_value(2,dict(WIN=.4,LOSS=.4,VOID=.2,HALF_WIN=0,HALF_LOSS=0)),0)
    def test_half(self): self.assertAlmostEqual(expected_value(3,dict(WIN=0,LOSS=0,VOID=0,HALF_WIN=.5,HALF_LOSS=.5)),.25)
    def test_full_win(self): self.assertEqual(payout(2,100,'WIN'),200)
    def test_full_loss(self): self.assertEqual(payout(2,100,'LOSS'),0)
    def test_void_payout(self): self.assertEqual(payout(2,100,'VOID'),100)
    def test_half_win(self): self.assertEqual(payout(2,100,'HALF_WIN'),150)
    def test_half_loss(self): self.assertEqual(payout(2,100,'HALF_LOSS'),50)
    def test_invalid_probs(self):
        with self.assertRaises(ValueError): expected_value(2,dict(WIN=.5,LOSS=.4,VOID=0,HALF_WIN=0,HALF_LOSS=0))
    def test_missing_probs(self):
        with self.assertRaises(ValueError): expected_value(2,{'WIN':1})
    def test_nan(self):
        with self.assertRaises(ValueError): binary_ev(2,math.nan)
    def test_odds(self):
        with self.assertRaises(ValueError): binary_ev(1,.5)
    def test_no_vig(self):
        r=proportional_no_vig([1.9,1.9]); self.assertAlmostEqual(r['overround'],2/1.9-1); self.assertEqual(r['probabilities'],[.5,.5])
    def test_clv(self): self.assertAlmostEqual(price_clv(2.1,2),.05)
    def test_brier(self): self.assertAlmostEqual(brier([.8,.2],[1,0]),.04)
    def test_log_loss(self): self.assertAlmostEqual(log_loss([.8,.2],[1,0]),-math.log(.8))
    def test_infinite_loss(self): self.assertTrue(math.isinf(log_loss([1],[0])))
    def test_perfect_loss(self): self.assertEqual(log_loss([1,0],[1,0]),0)
    def test_labels(self):
        with self.assertRaises(ValueError): brier([.5],[.5])
    def test_poisson_zero(self): self.assertEqual(poisson_pmf(0),[1.0])
    def test_poisson_analytic(self): self.assertAlmostEqual(poisson_pmf(2)[0],math.exp(-2))
    def test_tail(self):
        m,tail=score_matrix(1.7,.9); self.assertAlmostEqual(sum(map(sum,m))+tail,1); self.assertLessEqual(tail,2.1e-10)
    def test_symmetry(self):
        r=football_markets(1.3,1.3); self.assertAlmostEqual(r['home'],r['away']); self.assertAlmostEqual(r['home']+r['draw']+r['away']+r['omitted_probability'],1)
    def test_btts(self): self.assertAlmostEqual(football_markets(1.3,.8)['btts_yes'],(1-math.exp(-1.3))*(1-math.exp(-.8)))
    def test_negative_rate(self):
        with self.assertRaises(ValueError): poisson_pmf(-1)

if __name__ == '__main__': unittest.main()
