import numpy as np
import scipy.io
import scipy.linalg
import sklearn.metrics
from datetime import datetime
from numpy import *
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA  
from scipy import stats
import cvxopt
#from cvxopt import *
from cvxopt import matrix, solvers
from sklearn import preprocessing
import warnings
warnings.filterwarnings("ignore")

# model 2 = LinearRegression
from sklearn.linear_model import LogisticRegression
# model 3 = RandomForest
from sklearn.ensemble import RandomForestClassifier
# model 4 = XGboost
from xgboost import XGBClassifier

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

def kernel_KMM(ker, X1, X2, gamma):
    K = None
    if not ker or ker == 'primal':
        K = X1
    elif ker == 'linear':
        if X2 is not None:
            K = sklearn.metrics.pairwise.linear_kernel(np.asarray(X1), np.asarray(X2))
        else:
            K = sklearn.metrics.pairwise.linear_kernel(np.asarray(X1))
    elif ker == 'rbf':
        if X2 is not None:
            K = sklearn.metrics.pairwise.rbf_kernel(np.asarray(X1), np.asarray(X2), gamma)
        else:
            K = sklearn.metrics.pairwise.rbf_kernel(np.asarray(X1), None, gamma)
            
    elif ker == 'laplacian':
        if X2 is not None:
            K = sklearn.metrics.pairwise.laplacian_kernel(np.asarray(X1), np.asarray(X2), gamma)
        else:
            K = sklearn.metrics.pairwise.laplacian_kernel(np.asarray(X1), None, gamma)                       
    return K

class ReTCA:
    def __init__(self, kernel_type='linear', dim = 14, miu = 1, delta = 0.1):
        
        self.kernel_type = kernel_type  
        self.dim = dim      
        self.miu = miu     
        self.delta = delta 

    def fit_ReducedTCA(self, Xs, Xt):

        X = np.hstack((Xs.T, Xt.T))     
        m, n = X.shape   
        ns, nt = len(Xs), len(Xt)   
        l = np.vstack((1 / ns * np.ones((ns, 1)), -1 / nt * np.ones((nt, 1))))  
        L = l * l.T  
        K = kernel(self.kernel_type, X, None, delta = self.delta)     
        
        a = np.linalg.multi_dot([K, L, K]) + self.miu * np.eye(n)
        b = np.eye(n)

        A_inv = np.linalg.inv(a)
        C = np.dot(A_inv, b)
        w, V = scipy.linalg.eig(C)
        
        w =  np.real(w)
        V =  np.real(V)
        
        sorted_indices = np.argsort(w)[::-1]
        W = V[:, sorted_indices[:self.dim]]      

        Z = np.dot(W.T, K)                        
        Xs_new, Xt_new = Z[:, :ns].T, Z[:, ns:].T 
        return Xs_new, Xt_new

class TCA:
    def __init__(self, kernel_type='linear', dim = 14, miu = 1, delta = 0.1):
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
        K = kernel(self.kernel_type, X, None, delta = self.delta)     

        a, b = np.linalg.multi_dot([K, L, K]) + self.miu * np.eye(n), np.linalg.multi_dot([K, H, K])
        
        A_inv = np.linalg.inv(a)
        C = np.dot(A_inv, b)
        w, V = scipy.linalg.eig(C)
        
        w =  np.real(w)
        V =  np.real(V)
        
        sorted_indices = np.argsort(w)[::-1]
        W = V[:, sorted_indices[:self.dim]]    
        
        Z = np.dot(W.T, K)                         
        Xs_new, Xt_new = Z[:, :ns].T, Z[:, ns:].T  
        return Xs_new, Xt_new

class KMM:
    def __init__(self, kernel_type='linear', gamma=1.0, B=1.0, eps=None):
        self.kernel_type = kernel_type
        self.gamma = gamma
        self.B = B
        self.eps = eps

    def fit(self, Xs, Xt):
        ns = Xs.shape[0]
        nt = Xt.shape[0]
        if self.eps == None:
            self.eps = self.B / np.sqrt(ns)

        K_daxie = kernel_KMM(self.kernel_type, Xs, None, self.gamma)
        K_daxie = matrix(K_daxie.astype(np.double))
        K_xiaoxie = kernel_KMM(self.kernel_type, Xs, Xt, self.gamma)
        K_xiaoxie = np.sum(K_xiaoxie * float(ns) / float(nt), axis=1)
        K_xiaoxie = matrix(K_xiaoxie.astype(np.double))

        G = matrix(np.r_[np.ones((1, ns)), -np.ones((1, ns)), np.eye(ns), -np.eye(ns)])
        h = matrix(np.r_[ns * (1 + self.eps), ns * (self.eps - 1), self.B * np.ones((ns,)), np.zeros((ns,))])

        sol = cvxopt.solvers.qp(K_daxie, -K_xiaoxie, G, h, kktsolver='ldl', options={'kktreg':1e-9})
        beta = np.array(sol['x'])
    
        return beta

def cov_pca(x, dimension):      
# Z-score normalization
    data = preprocessing.scale(x) 
# covariance matrix
    dot = np.dot(data.T, data)
    cov = dot/(len(x)-1)
# Find the eigenvalues and eigenvectors of  covariance matrix 
    eig_val, eig_vec = scipy.linalg.eig(cov)           
    feature_mat = np.real(eig_vec)[:,: dimension]  
    return feature_mat

class SA(object):
    def __init__(self, dimension = 14):
        self.dimension = dimension
    def fit(self, Xs0, Xt0):
        Xs = cov_pca(Xs0, self.dimension)
        Xt = cov_pca(Xt0, self.dimension)
        Xa =  np.linalg.multi_dot([Xs, Xs.T, Xt]) 
        Xa = np.around(Xa, decimals=3)
        Xs_new = np.linalg.multi_dot([Xs0, Xa]) 
        Xt_new = np.linalg.multi_dot([Xt0, Xt]) 
        return Xs_new, Xt_new    
    
# model 2 = LinearRegression
def evaluate_LR(Xs, Ys, Xt):  
    Xs_new, Xt_new = Xs, Xt

    x_train = Xs_new  
    y_train = Ys    
    y_train.reshape(1, -1)
    x_test = Xt_new
      
    model1 = LogisticRegression(solver='liblinear',random_state=0) 
    model1.fit(x_train,y_train)
    pp1 = model1.predict_proba(x_test)   
    pp1.tolist()
    ypre = pp1[:,1]
    return  ypre 

# model 3 = RandomForest   
def evaluate_RF(Xs, Ys, Xt):  
    Xs_new, Xt_new = Xs, Xt

    x_train = Xs_new  
    y_train = Ys  
    y_train.reshape(1, -1)
    x_test = Xt_new    
    
    model2 = RandomForestClassifier(max_depth=2, random_state=0)
    model2.fit(x_train, y_train)  
    pp2 = model2.predict_proba(x_test)    
    pp2.tolist()
    ypre = pp2[:,1]   
    return  ypre 

# model = XGboost
def evaluate_XGboost(Xs, Ys, Xt):  
    Xs_new, Xt_new = Xs, Xt

    x_train = Xs_new 
    y_train = Ys  
    y_train.reshape(1, -1)
    x_test = Xt_new
      
    model3 = XGBClassifier(max_depth=6, learning_rate=0.01, n_estimators=1000,eval_metric=['logloss','auc','error'])
    model3.fit(x_train,y_train)
    pp3 = model3.predict_proba(x_test)    
    pp3.tolist()
    ypre = pp3[:,1] 
    return  ypre 
    
# model 4 = Rotation forest 
def fit_predict(Xs, Ys, Xt):    
    Xs_new, Xt_new = Xs, Xt
    
    x_train = Xs_new 
    y_train = Ys   
    y_train.reshape(1, -1)
    x_test = Xt_new

    # Rotation Forest Algorithm
    models = [] 
    r_matrices = []  
    feature_subsets =[] 
    d = 500       
    for i in range(d):
        feature_index = [i for i in range(Xs_new.shape[1])]
        np.random.shuffle(feature_index) 

        subset1 = feature_index[0:7]
        subset2 = feature_index[7:14]            
        feature_subsets = [subset1, subset2]    
  
        R_matrix = np.zeros((Xs_new.shape[1],Xs_new.shape[1]),dtype=float)   
   
        for i_subset in range(2):
            each_subset = feature_subsets[i_subset]         
            # 75% training sample
            index0 = [i for i in range(x_train.shape[0])]
            np.random.shuffle(index0)    
            x_subset0 = x_train[:,each_subset]     
            x_subset1 = x_subset0[index0]
            x_subset = x_subset1[:int(len(x_train)*0.75)]   
            
            # PCA
            pca = PCA()
            pca.fit(x_subset) 
            Com_pca = pca.components_.T
            
            R_matrix_orig = np.zeros((len(pca.components_),len(pca.components_)),dtype=float)  

            for ii in range(len(pca.components_)):
                for jj in range(len(pca.components_)):
                    R_matrix_orig[ii, jj] = Com_pca[ii, jj]
                    R_matrix[ii + i_subset * len(pca.components_), each_subset[jj]] = R_matrix_orig[ii, jj]  
                                          
        x_transformed = x_train.dot(R_matrix)
        
        model = DecisionTreeClassifier(criterion='entropy',max_depth = 3, min_samples_leaf = 4)    # criterion='entropy' or 'gini'
        model.fit(x_transformed,y_train)
        models.append(model)
        r_matrices.append(R_matrix)
        
    final_prediction = []      
    for j in range(len(x_test)):      
        x_test0 = x_test
        predicted_y_all = []
        for s,model in enumerate(models):  
            x_test_new = x_test0[j].dot(r_matrices[s])   
            x_test_new = x_test_new.reshape(1, -1)
            predicted_y = model.predict_proba(x_test_new)[0,1]
            predicted_y_all.append(predicted_y)
        is_one = sum(predicted_y_all)/len(models)  
        final_prediction.append(is_one) 
            
    ypre  = np.array(final_prediction) 
    return  ypre  
    
if __name__ == '__main__':
    start = datetime.now()
    # data loading
    hsa_feature = np.loadtxt('hsa_feature1913×18.txt',dtype=float)
    hsa_label_dsw_score = np.loadtxt('hsa_dsw_score_1913.txt',dtype=float) 
    hsa_conserv_score = np.loadtxt('hsa_conserv_score_1913.txt',dtype=float)   

    mmu_feature = np.loadtxt('mmu_feature182×18.txt',dtype=float) 
    mmu_label = np.loadtxt('mmu_label.txt',dtype=float)

    pred_name = np.loadtxt('pred_name_1913.txt',dtype=str) # 1913
    dsw_name = np.loadtxt('dsw_name_1913.txt',dtype=str) # 1913
    conserv_name = np.loadtxt('conservation_name_1913.txt',dtype=str) # 1913  
    
    Xs0, Ys, Xt0 = mat(mmu_feature), mmu_label, mat(hsa_feature)  
    y_true_dsw = list(hsa_label_dsw_score)
    y_true_cons = list(hsa_conserv_score)
    
    # Compare with other machine learning methods: LR, RaF, XG, RoF
    #kernel_list = ['laplacian']
    kernel_list = ['rbf', 'linear', 'laplacian']
    for i in range(len(kernel_list)):
        kernel_name = kernel_list[i]
        print('####################### kernel =', kernel_name , '#######################')   
        if kernel_name == 'laplacian':
        # use  TCA
            tca = TCA(kernel_type = kernel_name, dim = 14, miu = 100, delta = 0.01) 
            Xs_TCA, Xt_TCA = tca.fit(Xs0, Xt0)
        # use  KMM
            kmm = KMM(kernel_type = kernel_name, gamma = 0.01, B = 1000)  
            beta = kmm.fit(Xs0, Xt0)
            beta = beta.tolist()
            beta_diag = np.diagflat(beta)
            Xs_KMM, Xt_KMM = beta_diag * Xs0, Xt0
        # use SA
            sa = SA(dimension = 14) 
            Xs_SA, Xt_SA = sa.fit(Xs0, Xt0)
        # use TCAReduced
            ReTCA = ReTCA(kernel_type = kernel_name, dim = 14, miu = 100, delta = 0.01)    
            Xs_ReTCA, Xt_ReTCA = ReTCA.fit_ReducedTCA(Xs0, Xt0)
    ##### LR model
            y_pred_TCA_LR = evaluate_LR(Xs_TCA, Ys, Xt_TCA) 
            y_pred_TCA_LR_dsw = []
            for a in range(len(dsw_name)):           
               if str(dsw_name[a]) in list(pred_name):   
                   bb = list(pred_name).index(dsw_name[a])
                   aa = y_pred_TCA_LR[bb]
                   y_pred_TCA_LR_dsw.append(aa)  
                    
            y_pred_TCA_LR_cons = []
            for a in range(len(conserv_name)):           
                if str(conserv_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(conserv_name[a])
                    aa = y_pred_TCA_LR[bb]
                    y_pred_TCA_LR_cons.append(aa)  
            
            print('TCA with LR Result')
            # # performance evaluation
            print('TCA with LR Result---DSW')
            print('Pearson', stats.pearsonr(y_true_dsw, y_pred_TCA_LR_dsw))
            print('', stats.spearmanr(y_true_dsw, y_pred_TCA_LR_dsw, axis=None))
            print('', stats.kendalltau(y_true_dsw, y_pred_TCA_LR_dsw))
            
            print('TCA with LR Result-----Conservation')
            print('Pearson', stats.pearsonr(y_true_cons, y_pred_TCA_LR_cons))
            print('', stats.spearmanr(y_true_cons, y_pred_TCA_LR_cons, axis=None))
            print('', stats.kendalltau(y_true_cons, y_pred_TCA_LR_cons))
            print('-------------------------------------')
            
    ###### Random Forest model 
            y_pred_TCA_RaF = evaluate_RF(Xs_TCA, Ys, Xt_TCA) 
            y_pred_TCA_RaF_dsw = []
            for a in range(len(dsw_name)):           
               if str(dsw_name[a]) in list(pred_name):   
                   bb = list(pred_name).index(dsw_name[a])
                   aa = y_pred_TCA_RaF[bb]
                   y_pred_TCA_RaF_dsw.append(aa)   
            
            y_pred_TCA_RaF_cons = []
            for a in range(len(conserv_name)):           
                if str(conserv_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(conserv_name[a])
                    aa = y_pred_TCA_RaF[bb]
                    y_pred_TCA_RaF_cons.append(aa)   
                    
            print('TCA with RaF Result')
            # # performance evaluation
            print('TCA with RaF Result---DSW')
            print('Pearson', stats.pearsonr(y_true_dsw, y_pred_TCA_RaF_dsw))
            print('', stats.spearmanr(y_true_dsw, y_pred_TCA_RaF_dsw, axis=None))
            print('', stats.kendalltau(y_true_dsw, y_pred_TCA_RaF_dsw))
            
            print('TCA with RaF Result-----Conservation')
            print('Pearson', stats.pearsonr(y_true_cons, y_pred_TCA_RaF_cons))
            print('', stats.spearmanr(y_true_cons, y_pred_TCA_RaF_cons, axis=None))
            print('', stats.kendalltau(y_true_cons, y_pred_TCA_RaF_cons))
            print('-------------------------------------')
        
    ###### XGboost model
            y_pred_TCA_XG = evaluate_XGboost(Xs_TCA, Ys, Xt_TCA) 
            y_pred_TCA_XG_dsw = []
            for a in range(len(dsw_name)):           
                if str(dsw_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(dsw_name[a])
                    aa = y_pred_TCA_XG[bb]
                    y_pred_TCA_XG_dsw.append(aa)  
                    
            y_pred_TCA_XG_cons = []
            for a in range(len(conserv_name)):           
                if str(conserv_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(conserv_name[a])
                    aa = y_pred_TCA_XG[bb]
                    y_pred_TCA_XG_cons.append(aa) 
                    
            print('TCA with XG Result')
            # # performance evaluation
            print('TCA with XG Result---DSW')
            print('Pearson', stats.pearsonr(y_true_dsw, y_pred_TCA_XG_dsw))
            print('', stats.spearmanr(y_true_dsw, y_pred_TCA_XG_dsw, axis=None))
            print('', stats.kendalltau(y_true_dsw, y_pred_TCA_XG_dsw))
            
            print('TCA with XG Result-----Conservation')
            print('Pearson', stats.pearsonr(y_true_cons, y_pred_TCA_XG_cons))
            print('', stats.spearmanr(y_true_cons, y_pred_TCA_XG_cons, axis=None))
            print('', stats.kendalltau(y_true_cons, y_pred_TCA_XG_cons))
            print('-------------------------------------')
        
    ###### RoF model with TCA 
            y_pred_TCA_RoF = fit_predict(Xs_TCA, Ys, Xt_TCA)  
            y_pred_TCA_RoF_dsw = []
            for a in range(len(dsw_name)):           
                if str(dsw_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(dsw_name[a])
                    aa = y_pred_TCA_RoF[bb]
                    y_pred_TCA_RoF_dsw.append(aa)    
            
            y_pred_TCA_RoF_cons = []
            for a in range(len(conserv_name)):           
                if str(conserv_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(conserv_name[a])
                    aa = y_pred_TCA_RoF[bb]
                    y_pred_TCA_RoF_cons.append(aa) 
                    
            print('TCA with RoF Result---DSW')
            # # performance evaluation
            print('TCA with RoF Result')
            print('Pearson', stats.pearsonr(y_true_dsw, y_pred_TCA_RoF_dsw))
            print('', stats.spearmanr(y_true_dsw, y_pred_TCA_RoF_dsw, axis=None))
            print('', stats.kendalltau(y_true_dsw, y_pred_TCA_RoF_dsw))
            
            print('TCA with RoF Result-----Conservation')
            print('Pearson', stats.pearsonr(y_true_cons, y_pred_TCA_RoF_cons))
            print('', stats.spearmanr(y_true_cons, y_pred_TCA_RoF_cons, axis=None))
            print('', stats.kendalltau(y_true_cons, y_pred_TCA_RoF_cons))
            print('-------------------------------------')
        # KMM with RoF        
            y_pred_all_KMM = fit_predict(Xs_KMM, Ys, Xt_KMM)    
            y_pred_KMM_dsw = []
            for a in range(len(dsw_name)):           
                if str(dsw_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(dsw_name[a])
                    aa = y_pred_all_KMM[bb]
                    y_pred_KMM_dsw.append(aa)    
                    
            y_pred_KMM_cons = []
            for a in range(len(conserv_name)):           
                if str(conserv_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(conserv_name[a])
                    aa = y_pred_all_KMM[bb]
                    y_pred_KMM_cons.append(aa) 
                     
            print('KMM with RoF Result')
            # # performance evaluation
            print('KMM with RoF Result---DSW')
            print('Pearson', stats.pearsonr(y_true_dsw, y_pred_KMM_dsw))
            print('', stats.spearmanr(y_true_dsw, y_pred_KMM_dsw, axis=None))
            print('', stats.kendalltau(y_true_dsw, y_pred_KMM_dsw))
            
            print('KMM with RoF Result-----Conservation')
            print('Pearson', stats.pearsonr(y_true_cons, y_pred_KMM_cons))
            print('', stats.spearmanr(y_true_cons, y_pred_KMM_cons, axis=None))
            print('', stats.kendalltau(y_true_cons, y_pred_KMM_cons))
            print('-------------------------------------')
        # SA with RoF        
            y_pred_all_SA = fit_predict(Xs_SA, Ys, Xt_SA)
            y_pred_SA_dsw = []
            for a in range(len(dsw_name)):           
                if str(dsw_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(dsw_name[a])
                    aa = y_pred_all_SA[bb]
                    y_pred_SA_dsw.append(aa) 
                    
            y_pred_SA_cons = []
            for a in range(len(conserv_name)):           
                if str(conserv_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(conserv_name[a])
                    aa = y_pred_all_SA[bb]
                    y_pred_SA_cons.append(aa) 
                    
            print('SA with RoF Result')
            # # performance evaluation
            print('SA with RoF Result---DSW')
            print('Pearson', stats.pearsonr(y_true_dsw, y_pred_SA_dsw))
            print('', stats.spearmanr(y_true_dsw, y_pred_SA_dsw, axis=None))
            print('', stats.kendalltau(y_true_dsw, y_pred_SA_dsw))
            
            print('SA with RoF Result-----Conservation')
            print('Pearson', stats.pearsonr(y_true_cons, y_pred_SA_cons))
            print('', stats.spearmanr(y_true_cons, y_pred_SA_cons, axis=None))
            print('', stats.kendalltau(y_true_cons, y_pred_SA_cons))
            print('-------------------------------------')
        # ReTCA with RoF 
            y_pred_all_ReTCA = fit_predict(Xs_ReTCA, Ys, Xt_ReTCA) 
            y_pred_ReTCA_dsw = []
            for a in range(len(dsw_name)):           
                if str(dsw_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(dsw_name[a])
                    aa = y_pred_all_ReTCA[bb]
                    y_pred_ReTCA_dsw.append(aa)  
                    
            y_pred_ReTCA_cons = []
            for a in range(len(conserv_name)):           
                if str(conserv_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(conserv_name[a])
                    aa = y_pred_all_ReTCA[bb]
                    y_pred_ReTCA_cons.append(aa)  
                    
            print('ReTCA with RoF Result')       
            # # performance evaluation   
            print('ReTCA with RoF Result---DSW')  
            print('Pearson', stats.pearsonr(y_true_dsw, y_pred_ReTCA_dsw))
            print('', stats.spearmanr(y_true_dsw, y_pred_ReTCA_dsw, axis=None))
            print('', stats.kendalltau(y_true_dsw, y_pred_ReTCA_dsw))
            
            print('ReTCA with RoF Result-----Conservation')  
            print('Pearson', stats.pearsonr(y_true_cons, y_pred_ReTCA_cons))
            print('', stats.spearmanr(y_true_cons, y_pred_ReTCA_cons, axis=None))
            print('', stats.kendalltau(y_true_cons, y_pred_ReTCA_cons))
            print('---------------------------------------')
        else:
            # use  TCA
            tca = TCA(kernel_type = kernel_name, dim = 14, miu = 100, delta = 0.01) 
            Xs_TCA, Xt_TCA = tca.fit(Xs0, Xt0)
            
            y_pred_TCA_RoF = fit_predict(Xs_TCA, Ys, Xt_TCA)  
            y_pred_TCA_RoF_dsw = []
            for a in range(len(dsw_name)):           
                if str(dsw_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(dsw_name[a])
                    aa = y_pred_TCA_RoF[bb]
                    y_pred_TCA_RoF_dsw.append(aa)    
                    
            y_pred_TCA_RoF_cons = []
            for a in range(len(conserv_name)):           
                if str(conserv_name[a]) in list(pred_name):   
                    bb = list(pred_name).index(conserv_name[a])
                    aa = y_pred_TCA_RoF[bb]
                    y_pred_TCA_RoF_cons.append(aa)     
                    
            print('TCA with RoF Result with', kernel_name)
            # # performance evaluation
            print('TCA with RoF Result with---DSW')
            print('Pearson', stats.pearsonr(y_true_dsw, y_pred_TCA_RoF_dsw))
            print('', stats.spearmanr(y_true_dsw, y_pred_TCA_RoF_dsw, axis=None))
            print('', stats.kendalltau(y_true_dsw, y_pred_TCA_RoF_dsw))
            
            print('TCA with RoF Result with---Consrvation')
            print('Pearson', stats.pearsonr(y_true_cons, y_pred_TCA_RoF_cons))
            print('', stats.spearmanr(y_true_cons, y_pred_TCA_RoF_cons, axis=None))
            print('', stats.kendalltau(y_true_cons, y_pred_TCA_RoF_cons))
            print('-------------------------------------')

    end = datetime.now()
    print((end-start))


