import unittest

import numpy as np
import scipy.stats as st

from sureal.config import SurealConfig
from sureal.dataset_reader import RawDatasetReader, PairedCompDatasetReader
from sureal.pc_subjective_model import BradleyTerryNewtonRaphsonPairedCompSubjectiveModel, \
    BradleyTerryMlePairedCompSubjectiveModel, ThurstoneMlePairedCompSubjectiveModel
from sureal.tools.misc import empty_object, import_python_file

__copyright__ = "Copyright 2016-2018, Netflix, Inc."
__license__ = "Apache, Version 2.0"


class PcSubjectiveModelTest(unittest.TestCase):

    def setUp(self):
        pc_dataset = import_python_file(SurealConfig.test_resource_path('lukas_pc_dataset.py'))
        self.pc_dataset_reader = PairedCompDatasetReader(pc_dataset)

    def test_dis_videos_not_in_asset_id_order(self):
        pc_dataset = self.pc_dataset_reader.dataset
        reversed_dataset = empty_object()
        reversed_dataset.ref_videos = pc_dataset.ref_videos
        reversed_dataset.dis_videos = pc_dataset.dis_videos[::-1]
        reversed_scores = PairedCompDatasetReader(reversed_dataset).opinion_score_3darray
        np.testing.assert_array_equal(reversed_scores[::-1, ::-1, :], self.pc_dataset_reader.opinion_score_3darray)

    def test_btnr_subjective_model(self):
        subjective_model = BradleyTerryNewtonRaphsonPairedCompSubjectiveModel(self.pc_dataset_reader)
        result = subjective_model.run_modeling(zscore_output=True)
        self.assertTrue('observers' in result)
        self.assertAlmostEqual(float(np.sum(result['quality_scores'])), 0, places=4)
        self.assertAlmostEqual(float(np.var(result['quality_scores'])), 1, places=4)
        self.assertAlmostEqual(st.kurtosis(result['quality_scores']), -0.05721221160408296, places=4)
        self.assertTrue(result['quality_scores_std'] is None)

    def test_btmle_subjective_model(self):
        subjective_model = BradleyTerryMlePairedCompSubjectiveModel(self.pc_dataset_reader)
        result = subjective_model.run_modeling()
        self.assertTrue('observers' in result)
        self.assertAlmostEqual(float(np.sum(result['quality_scores'])), -187.18634399309573, places=4)
        self.assertAlmostEqual(float(np.var(result['quality_scores'])), 3.1442888768417054, places=4)
        self.assertAlmostEqual(st.kurtosis(result['quality_scores']), 0.5649254682803901, places=4)
        self.assertAlmostEqual(float(np.sum(result['quality_scores_std'])), 12.58417412554588, places=4)
        self.assertAlmostEqual(float(np.var(result['quality_scores_std'])), 0.025942949209185412, places=6)
        self.assertAlmostEqual(st.kurtosis(result['quality_scores_std']), 2.5968077470963395, places=4)
        self.assertAlmostEqual(st.kurtosis(result['quality_scores_p']), 9.249782166616258, places=4)
        self.assertAlmostEqual(float(np.sum(result['quality_scores_p_std'])), 0.20915027014780252, places=4)
        self.assertAlmostEqual(float(np.sum(result['quality_scores_p_cov'])), 6.488285445421619e-16, places=4)
        self.assertAlmostEqual(float(np.sum(result['quality_scores_v_cov'])), 8.598553136403229, places=3)
        self.assertAlmostEqual(float(np.sum(np.sqrt(np.diag(result['quality_scores_v_cov'])))), float(np.sum(result['quality_scores_std'])), places=4)
        self.assertAlmostEqual(float(np.sum(result['quality_scores_v_cov'])), float(np.sum(result['quality_scores_p_cov'] / (np.expand_dims(result['quality_scores_p'], axis=1) * (np.expand_dims(result['quality_scores_p'], axis=1).T)))), places=4)

    def test_thrustone_mle_subjective_model(self):
        subjective_model = ThurstoneMlePairedCompSubjectiveModel(self.pc_dataset_reader)
        result = subjective_model.run_modeling(zscore_output=True)
        self.assertTrue('observers' in result)
        self.assertAlmostEqual(float(np.sum(result['quality_scores'])), 0.0, places=4)
        self.assertAlmostEqual(float(np.var(result['quality_scores'])), 1.0, places=4)
        self.assertAlmostEqual(st.kurtosis(result['quality_scores']), -0.3411839039618667, places=4)
        self.assertAlmostEqual(result['quality_scores'][0], 0.3791409047569019, places=4)
        self.assertAlmostEqual(result['quality_scores'][-1], -0.41006265745757303, places=4)
        self.assertAlmostEqual(float(np.sum(result['quality_scores_std'])), 6.228703506767067, places=4)
        self.assertAlmostEqual(float(np.var(result['quality_scores_std'])), 0.0012713158287414503, places=4)
        self.assertAlmostEqual(st.kurtosis(result['quality_scores_std']), 3.0600323376464225, places=4)
        self.assertAlmostEqual(result['quality_scores_std'][0], 0.13145858513415956, places=4)
        self.assertAlmostEqual(result['quality_scores_std'][-1], 0.1237518887951285, places=4)

    def test_thrustone_mle_subjective_model_std_matches_numerical_hessian(self):
        # stimuli are far apart, so that d^2/dx^2 log(phi(x)) differs much between x and -x
        alpha = np.array([
            [0, 9, 4, 1],
            [21, 0, 12, 3],
            [26, 18, 0, 10],
            [29, 27, 20, 0],
        ], dtype=float)
        v, std, cova = ThurstoneMlePairedCompSubjectiveModel.resolve_model(alpha)

        def nllf(v_):
            return -np.sum(alpha * st.norm.logcdf(v_[:, None] - v_[None, :]))

        M, h = len(v), 1e-3
        steps = h * np.eye(M)
        hessian = np.array([[
            (nllf(v + a + b) - nllf(v + a - b) - nllf(v - a + b) + nllf(v - a - b)) / (4 * h ** 2)
            for b in steps] for a in steps])
        # scores are determined up to an additive constant: constrain their sum
        expected_cova = np.linalg.inv(np.block([
            [hessian, np.ones([M, 1])], [np.ones([1, M]), np.zeros([1, 1])]]))[:-1, :-1]

        np.testing.assert_allclose(cova, expected_cova, atol=1e-5)
        np.testing.assert_allclose(std, np.sqrt(np.diag(expected_cova)), rtol=1e-3)


class PcSubjectiveModelTestSynthetic(unittest.TestCase):

    def setUp(self):
        dataset_filepath = SurealConfig.test_resource_path('NFLX_dataset_public_raw.py')
        dataset = import_python_file(dataset_filepath)
        dataset_reader = RawDatasetReader(dataset)
        pc_dataset = dataset_reader.to_pc_dataset(pc_type='within_subject')
        self.pc_dataset_reader = PairedCompDatasetReader(pc_dataset)

    def test_btnr_subjective_model(self):
        subjective_model = BradleyTerryNewtonRaphsonPairedCompSubjectiveModel(self.pc_dataset_reader)
        result = subjective_model.run_modeling(zscore_output=True)
        self.assertTrue('observers' in result)
        self.assertAlmostEqual(float(np.sum(result['quality_scores'])), 0, places=4)
        self.assertAlmostEqual(float(np.var(result['quality_scores'])), 1, places=4)
        self.assertAlmostEqual(st.kurtosis(result['quality_scores']), -0.6783168176396557, places=4)
        self.assertTrue(result['quality_scores_std'] is None)

    def test_btmle_subjective_model(self):
        subjective_model = BradleyTerryMlePairedCompSubjectiveModel(self.pc_dataset_reader)
        result = subjective_model.run_modeling()
        self.assertTrue('observers' in result)
        self.assertAlmostEqual(float(np.sum(result['quality_scores'])), -441.51458317430405, places=4)
        self.assertAlmostEqual(float(np.var(result['quality_scores'])), 4.286932098917939, places=4)
        self.assertAlmostEqual(st.kurtosis(result['quality_scores']), -0.6783168176396557, places=4)
        self.assertAlmostEqual(float(np.sum(result['quality_scores_std'])), 5.392266299610958, places=4)
        self.assertAlmostEqual(float(np.var(result['quality_scores_std'])), 0.000252917608811427, places=6)
        self.assertAlmostEqual(st.kurtosis(result['quality_scores_std']), 2.956983061824105, places=4)
        self.assertAlmostEqual(st.kurtosis(result['quality_scores_p']), -0.8426035121511268, places=4)
