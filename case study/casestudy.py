import numpy as np
import scipy.io
import scipy.linalg
import sklearn.metrics
from datetime import datetime
from numpy import *
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA  
from scipy import stats
from openpyxl import Workbook

def kernel(ker, X1, X2, gamma):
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
            K = sklearn.metrics.pairwise.rbf_kernel(np.asarray(X1).T, np.asarray(X2).T, gamma)
        else:
            K = sklearn.metrics.pairwise.rbf_kernel(np.asarray(X1).T, None, gamma)
            
    elif ker == 'laplacian':
        if X2 is not None:
            K = sklearn.metrics.pairwise.laplacian_kernel(np.asarray(X1).T, np.asarray(X2).T, gamma)
        else:
            K = sklearn.metrics.pairwise.laplacian_kernel(np.asarray(X1).T, None, gamma)                       
    return K

class TCA:
    def __init__(self, kernel_type='linear', dim = 14, miu = 1, gamma = 0.1):
        
        self.kernel_type = kernel_type  
        self.dim = dim     
        self.miu = miu      
        self.gamma = gamma  

    def fit(self, Xs, Xt):
        X = np.hstack((Xs.T, Xt.T))      
        m, n = X.shape    
        ns, nt = len(Xs), len(Xt) 
        l = np.vstack((1 / ns * np.ones((ns, 1)), -1 / nt * np.ones((nt, 1))))  
        L = l * l.T     
        H = np.eye(n) - 1 / n * np.ones((n, n))   
        K = kernel(self.kernel_type, X, None, gamma = self.gamma)     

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

# Rotation forest 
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
        
        model = DecisionTreeClassifier(criterion='entropy',max_depth = 3, min_samples_leaf = 4)  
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
    
    wb1 = Workbook()
    ws1 = wb1.active
    ws1.title = 'all prediction result'
    ws1.append(['Rank', 'Name', 'Score'])  

    # data loading
    hsa_feature = np.loadtxt('hsa_feature1913×18.txt',dtype=float)  
    mmu_feature = np.loadtxt('mmu_feature182×18.txt',dtype=float) 
    mmu_label = np.loadtxt('mmu_label_01.txt',dtype=float)

    name = np.loadtxt('name.txt',dtype=str)   # 1913
    Xs, Xt, Ys = mat(mmu_feature),  mat(hsa_feature), mmu_label

# use TCA
    tca = TCA(kernel_type='laplacian', dim = 14, miu = 100, gamma = 0.01)  
    Xs_new, Xt_new = tca.fit(Xs, Xt)
    
    ypre = fit_predict(Xs_new, Ys, Xt_new)  
    
    for i in range(len(ypre)):
        ws1.append([i+1, str(name[i]), ypre[i]])   
   
    wb1.save(r'all prediction result.xlsx')
    end = datetime.now()
    print((end-start))





