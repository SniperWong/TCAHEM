import numpy as np
import scipy.io
import scipy.linalg
import sklearn.metrics
import random
from datetime import datetime
from numpy import *
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA
from scipy import stats
import warnings

warnings.filterwarnings("ignore")

def kernel(ker, X1, X2, delta):
    K = None
    if not ker or ker == 'primal':
        K = X1
    elif ker == 'linear':
        if X2 is not None:
            K = sklearn.metrics.pairwise.linear_kernel(np.asarray(X1).T, np.asarray(X2).T)
        else:
            K = sklearn.metrics.pairwise.linear_kernel(np.asarray(X1).T)
    elif ker == 'rbf':
        if X2 is not None:
            K = sklearn.metrics.pairwise.rbf_kernel(np.asarray(X1).T, np.asarray(X2).T, delta)
        else:
            K = sklearn.metrics.pairwise.rbf_kernel(np.asarray(X1).T, None, delta)

    elif ker == 'laplacian':
        if X2 is not None:
            K = sklearn.metrics.pairwise.laplacian_kernel(np.asarray(X1).T, np.asarray(X2).T, delta)
        else:
            K = sklearn.metrics.pairwise.laplacian_kernel(np.asarray(X1).T, None, delta)
    return K

class TCA:
    def __init__(self, kernel_type='linear', dim=14, miu=1, delta=0.1):
        self.kernel_type = kernel_type
        self.dim = dim
        self.miu = miu
        self.delta = delta

    def fit(self, Xs, Xt):
        X = np.hstack((Xs.T, Xt.T))
        m, n = X.shape
        ns, nt = len(Xs), len(Xt)
        l = np.vstack((1 / ns * np.ones((ns, 1)), -1 / nt * np.ones((nt, 1))))
        L = l * l.T
        H = np.eye(n) - 1 / n * np.ones((n, n))
        K = kernel(self.kernel_type, X, None, delta=self.delta)

        a, b = np.linalg.multi_dot([K, L, K]) + self.miu * np.eye(n), np.linalg.multi_dot([K, H, K])

        A_inv = np.linalg.inv(a)
        C = np.dot(A_inv, b)
        w, V = scipy.linalg.eig(C)

        w = np.real(w)
        V = np.real(V)

        sorted_indices = np.argsort(w)[::-1]
        W = V[:, sorted_indices[:self.dim]]

        Z = np.dot(W.T, K)
        Xs_new, Xt_new = Z[:, :ns].T, Z[:, ns:].T
        return Xs_new, Xt_new

# Rotation forest model
def fit_predict(Xs, Ys, Xt):
    Xs_new, Xt_new = Xs, Xt

    x_train = Xs_new
    y_train = Ys
    y_train.reshape(1, -1)
    x_test = Xt_new

    models = []
    r_matrices = []
    feature_subsets = []
    d = 500
    for i in range(d):
        feature_index = [i for i in range(Xs_new.shape[1])]
        np.random.shuffle(feature_index)

        subset1 = feature_index[0:7]
        subset2 = feature_index[7:14]
        feature_subsets = [subset1, subset2]

        R_matrix = np.zeros((Xs_new.shape[1], Xs_new.shape[1]), dtype=float)

        for i_subset in range(2):
            each_subset = feature_subsets[i_subset]
            # 75% training sample
            index0 = [i for i in range(x_train.shape[0])]
            np.random.shuffle(index0)
            x_subset0 = x_train[:, each_subset]
            x_subset1 = x_subset0[index0]
            x_subset = x_subset1[:int(len(x_train) * 0.75)]

            # PCA
            pca = PCA()
            pca.fit(x_subset)
            Com_pca = pca.components_.T

            R_matrix_orig = np.zeros((len(pca.components_), len(pca.components_)), dtype=float)

            for ii in range(len(pca.components_)):
                for jj in range(len(pca.components_)):
                    R_matrix_orig[ii, jj] = Com_pca[ii, jj]
                    R_matrix[ii + i_subset * len(pca.components_), each_subset[jj]] = R_matrix_orig[ii, jj]

        x_transformed = x_train.dot(R_matrix)

        model = DecisionTreeClassifier(criterion='entropy', max_depth=3,
                                       min_samples_leaf=4)  # criterion='entropy' or 'gini'
        model.fit(x_transformed, y_train)
        models.append(model)
        r_matrices.append(R_matrix)

    final_prediction = []
    for j in range(len(x_test)):
        x_test0 = x_test
        predicted_y_all = []
        for s, model in enumerate(models):
            x_test_new = x_test0[j].dot(r_matrices[s])
            x_test_new = x_test_new.reshape(1, -1)
            predicted_y = model.predict_proba(x_test_new)[0, 1]
            predicted_y_all.append(predicted_y)
        is_one = sum(predicted_y_all) / len(models)
        final_prediction.append(is_one)

    ypre = np.array(final_prediction)
    return ypre

def feature_ablation_experiment(Xs0, Ys, Xt0, y_true_dsw, y_true_conserv, dsw_name, conservation_name, pred_name,
                                kernel_name):
    num_features = Xs0.shape[1]

    tca = TCA(kernel_type=kernel_name, dim=14, miu=100, delta=0.01)
    Xs, Xt = tca.fit(Xs0, Xt0)
    y_pred_all = fit_predict(Xs, Ys, Xt)

    y_pred_dsw = []
    for a in range(len(dsw_name)):
        if str(dsw_name[a]) in list(pred_name):
            bb = list(pred_name).index(dsw_name[a])
            aa = y_pred_all[bb]
            y_pred_dsw.append(aa)
    print('DSW correlation analysis')
    pearson_dsw_base, _ = stats.pearsonr(y_true_dsw, y_pred_dsw)
    spearman_dsw_base, _ = stats.spearmanr(y_true_dsw, y_pred_dsw)
    kendall_dsw_base, _ = stats.kendalltau(y_true_dsw, y_pred_dsw)
    print('Pearson', stats.pearsonr(y_true_dsw, y_pred_dsw))
    print('', stats.spearmanr(y_true_dsw, y_pred_dsw, axis=None))
    print('', stats.kendalltau(y_true_dsw, y_pred_dsw))
    print('-------------------------------------')

    # Conservation score
    y_pred_conserv = []
    for a in range(len(conservation_name)):
        if str(conservation_name[a]) in list(pred_name):
            bb = list(pred_name).index(conservation_name[a])
            aa = y_pred_all[bb]
            y_pred_conserv.append(aa)
    print('Conservation score correlation analysis')
    pearson_conserv_base, _ = stats.pearsonr(y_true_conserv, y_pred_conserv)
    spearman_conserv_base, _ = stats.spearmanr(y_true_conserv, y_pred_conserv)
    kendall_conserv_base, _ = stats.kendalltau(y_true_conserv, y_pred_conserv)
    print('Pearson', stats.pearsonr(y_true_conserv, y_pred_conserv))
    print('', stats.spearmanr(y_true_conserv, y_pred_conserv, axis=None))
    print('', stats.kendalltau(y_true_conserv, y_pred_conserv))
    print('-------------------------------------')

    base_results = {
        'pearson_dsw': pearson_dsw_base,
        'spearman_dsw': spearman_dsw_base,
        'kendall_dsw': kendall_dsw_base,
        'pearson_conserv': pearson_conserv_base,
        'spearman_conserv': spearman_conserv_base,
        'kendall_conserv': kendall_conserv_base
    }

    for feature_idx in range(num_features):
        Xs0_ablated = np.delete(Xs0, feature_idx, axis=1)
        Xt0_ablated = np.delete(Xt0, feature_idx, axis=1)

        tca = TCA(kernel_type=kernel_name, dim=14, miu=100, delta=0.01)
        Xs_ablated, Xt_ablated = tca.fit(Xs0_ablated, Xt0_ablated)

        y_pred_all_ablated = fit_predict(Xs_ablated, Ys, Xt_ablated)

        # DSW 
        y_pred_dsw_ablated = []
        for a in range(len(dsw_name)):
            if str(dsw_name[a]) in list(pred_name):
                bb = list(pred_name).index(dsw_name[a])
                aa = y_pred_all_ablated[bb]
                y_pred_dsw_ablated.append(aa)
        print('DSW correlation analysis')
        pearson_dsw, _ = stats.pearsonr(y_true_dsw, y_pred_dsw_ablated)
        spearman_dsw, _ = stats.spearmanr(y_true_dsw, y_pred_dsw_ablated)
        kendall_dsw, _ = stats.kendalltau(y_true_dsw, y_pred_dsw_ablated)
        print('Pearson', stats.pearsonr(y_true_dsw, y_pred_dsw_ablated))
        print('', stats.spearmanr(y_true_dsw, y_pred_dsw_ablated, axis=None))
        print('', stats.kendalltau(y_true_dsw, y_pred_dsw_ablated))
        print(
            f'Pearson = {pearson_dsw - pearson_dsw_base:.4f}, Spearman = {spearman_dsw - spearman_dsw_base:.4f}, Kendall = {kendall_dsw - kendall_dsw_base:.4f}')
        print('-------------------------------------')

        # Conservation score 
        y_pred_conserv_ablated = []
        for a in range(len(conservation_name)):
            if str(conservation_name[a]) in list(pred_name):
                bb = list(pred_name).index(conservation_name[a])
                aa = y_pred_all_ablated[bb]
                y_pred_conserv_ablated.append(aa)
        print('Conservation score correlation analysis')
        pearson_conserv, _ = stats.pearsonr(y_true_conserv, y_pred_conserv_ablated)
        spearman_conserv, _ = stats.spearmanr(y_true_conserv, y_pred_conserv_ablated)
        kendall_conserv, _ = stats.kendalltau(y_true_conserv, y_pred_conserv_ablated)
        print('Pearson', stats.pearsonr(y_true_conserv, y_pred_conserv_ablated))
        print('', stats.spearmanr(y_true_conserv, y_pred_conserv_ablated, axis=None))
        print('', stats.kendalltau(y_true_conserv, y_pred_conserv_ablated))
        print(
            f'Pearson = {pearson_conserv - pearson_conserv_base:.4f}, Spearman = {spearman_conserv - spearman_conserv_base:.4f}, Kendall = {kendall_conserv - kendall_conserv_base:.4f}')
        print('-------------------------------------')
    return base_results

if __name__ == '__main__':
    start = datetime.now()
    # data loading
    hsa_feature = np.loadtxt('hsa_feature1913×18.txt', dtype=float)
    hsa_label_dsw_score = np.loadtxt('hsa_dsw_score_1913.txt', dtype=float)
    hsa_label_conserv_score = np.loadtxt('hsa_conserv_score_1913.txt', dtype='float32')

    mmu_feature = np.loadtxt('mmu_feature182×18.txt', dtype=float)
    mmu_label = np.loadtxt('mmu_label.txt', dtype=float)

    pred_name = np.loadtxt('pred_name_1913.txt', dtype=str)  # 1913
    # correlation metrics
    dsw_name = np.loadtxt('dsw_name_1913.txt', dtype=str)  # 1913
    conservation_name = np.loadtxt('conservation_name_1913.txt', dtype=str)  # 1011

    Xs0, Ys, Xt0 = mat(mmu_feature), mmu_label, mat(hsa_feature)
    y_true_dsw = list(hsa_label_dsw_score)
    y_true_conserv = list(hsa_label_conserv_score)

    kernel_list = ['laplacian']  # ['rbf', 'linear', 'laplacian']
    for i in range(len(kernel_list)):
        kernel_name = kernel_list[i]
        print('####################### kernel =', kernel_name, '#######################')

        base_results = feature_ablation_experiment(
            Xs0, Ys, Xt0, y_true_dsw, y_true_conserv,
            dsw_name, conservation_name, pred_name, kernel_name
        )

    end = datetime.now()
    print(f"\ntotal time: {end - start}")