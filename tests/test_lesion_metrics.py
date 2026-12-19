import unittest
import numpy as np
from psib.learning.lesion_metrics import evaluate_lesions, size_bin


class LesionMetricsTests(unittest.TestCase):
    def test_exact_boundaries(self):
        self.assertEqual(size_bin(9.999),'<10 mm')
        self.assertEqual(size_bin(10),'10–<20 mm')
        self.assertEqual(size_bin(20),'≥20 mm')

    def test_perfect_missed_and_unmatched_false_positive(self):
        labels=np.zeros((32,32,8),np.uint8)
        labels[2:5,2:5,2:4]=2;labels[15:28,15:28,2:5]=2
        pred=np.zeros_like(labels,bool);pred[2:5,2:5,2:4]=True;pred[0,30,0]=True
        score,rows=evaluate_lesions(pred,labels,(1,1,1))
        small=next(r for r in rows if r['size_group']=='<10 mm')
        big=next(r for r in rows if r['size_group']=='10–<20 mm')
        self.assertEqual(small['dice'],1);self.assertEqual(big['dice'],0)
        self.assertEqual(score['unmatched_prediction_components'],1)
        self.assertEqual(score['fp_voxels'],1)
        self.assertLess(score['dice_all_tumors'],1)

    def test_excess_prediction_penalizes_lesion_dice(self):
        labels=np.zeros((12,12,4),np.uint8);labels[3:5,3:5,1:3]=2
        pred=np.zeros_like(labels,bool);pred[2:6,2:6,1:3]=True
        _,rows=evaluate_lesions(pred,labels,(1,1,1))
        self.assertAlmostEqual(rows[0]['dice'],16/40)
        self.assertEqual(rows[0]['coverage'],1)

    def test_merge_is_flagged_and_uses_complete_prediction(self):
        labels=np.zeros((12,12,4),np.uint8);labels[2:4,2:4,1:3]=2;labels[7:9,2:4,1:3]=2
        pred=np.zeros_like(labels,bool);pred[2:9,2:4,1:3]=True
        score,rows=evaluate_lesions(pred,labels,(1,1,1))
        self.assertEqual(score['shared_prediction_components'],1)
        for row in rows:
            self.assertTrue(row['shared_prediction']);self.assertAlmostEqual(row['dice'],16/36)

    def test_empty_reference(self):
        labels=np.zeros((8,8,8),np.uint8)
        score,rows=evaluate_lesions(labels>0,labels,(1,1,1))
        self.assertEqual(score['dice_all_tumors'],1);self.assertEqual(rows,[])
        self.assertIsNone(score['coverage_all_tumors'])


if __name__=='__main__':
    unittest.main()
