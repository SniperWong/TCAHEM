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
import pandas as pd

warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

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

class FeatureExtractor(nn.Module):
    def __init__(self, input_dim=18, hidden_dim=64, feature_dim=14):
        super(FeatureExtractor, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
    
    def forward(self, x):
        return self.layer(x)

class Classifier(nn.Module):
    def __init__(self, input_dim=14):
        super(Classifier, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(input_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.layer(x)

class Discriminator(nn.Module):
    def __init__(self, input_dim=14):
        super(Discriminator, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.layer(x)

# 1. DANN (Domain Adversarial Neural Networks)
class DANN:
    def __init__(self, input_dim=18, epochs=100, batch_size=32, learning_rate=0.001):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.feature_extractor = FeatureExtractor(input_dim).to(self.device)
        self.classifier = Classifier().to(self.device)
        self.discriminator = Discriminator().to(self.device)
        
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate

        self.optimizer_fe = optim.Adam(self.feature_extractor.parameters(), lr=learning_rate)
        self.optimizer_clf = optim.Adam(self.classifier.parameters(), lr=learning_rate)
        self.optimizer_disc = optim.Adam(self.discriminator.parameters(), lr=learning_rate)

        self.clf_criterion = nn.BCELoss()
        self.disc_criterion = nn.BCELoss()
    
    def fit(self, Xs, Ys, Xt):
        Xs_tensor = torch.FloatTensor(Xs).to(self.device)
        Ys_tensor = torch.FloatTensor(Ys).view(-1, 1).to(self.device)
        Xt_tensor = torch.FloatTensor(Xt).to(self.device)

        source_dataset = TensorDataset(Xs_tensor, Ys_tensor)
        target_dataset = TensorDataset(Xt_tensor)
        
        source_loader = DataLoader(source_dataset, batch_size=self.batch_size, shuffle=True)
        target_loader = DataLoader(target_dataset, batch_size=self.batch_size, shuffle=True)

        for epoch in range(self.epochs):
            for (Xs_batch, Ys_batch), (Xt_batch,) in zip(source_loader, target_loader):
                self.optimizer_fe.zero_grad()
                self.optimizer_clf.zero_grad()

                features_src = self.feature_extractor(Xs_batch)

                clf_output = self.classifier(features_src)
                clf_loss = self.clf_criterion(clf_output, Ys_batch)

                self.optimizer_disc.zero_grad()

                features_src = self.feature_extractor(Xs_batch).detach()
                features_tar = self.feature_extractor(Xt_batch).detach()

                disc_src_output = self.discriminator(features_src)
                disc_tar_output = self.discriminator(features_tar)
                
                disc_loss_src = self.disc_criterion(disc_src_output, torch.ones_like(disc_src_output))
                disc_loss_tar = self.disc_criterion(disc_tar_output, torch.zeros_like(disc_tar_output))
                disc_loss = (disc_loss_src + disc_loss_tar) / 2
                
                disc_loss.backward()
                self.optimizer_disc.step()

                self.optimizer_fe.zero_grad()
                
                features_src = self.feature_extractor(Xs_batch)
                features_tar = self.feature_extractor(Xt_batch)

                disc_src_output = self.discriminator(features_src)
                disc_tar_output = self.discriminator(features_tar)

                adv_loss_src = self.disc_criterion(disc_src_output, torch.zeros_like(disc_src_output))
                adv_loss_tar = self.disc_criterion(disc_tar_output, torch.ones_like(disc_tar_output))
                adv_loss = (adv_loss_src + adv_loss_tar) / 2

                gamma = 0.1
                total_loss = clf_loss + gamma * adv_loss
                
                total_loss.backward()
                self.optimizer_fe.step()
                self.optimizer_clf.step()

        with torch.no_grad():
            Xs_features = self.feature_extractor(Xs_tensor).cpu().numpy()
            Xt_features = self.feature_extractor(Xt_tensor).cpu().numpy()
        
        return Xs_features, Xt_features
    
    def predict(self, Xt):
        Xt_tensor = torch.FloatTensor(Xt).to(self.device)
        with torch.no_grad():
            features = self.feature_extractor(Xt_tensor)
            predictions = self.classifier(features).cpu().numpy().flatten()
        return predictions

# 2. Deep CORAL
class DeepCORAL:
    def __init__(self, input_dim=18, epochs=100, batch_size=32, learning_rate=0.001, lambda_coral=1):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.feature_extractor = FeatureExtractor(input_dim).to(self.device)
        self.classifier = Classifier().to(self.device)
        
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.lambda_coral = lambda_coral

        self.optimizer = optim.Adam(
            list(self.feature_extractor.parameters()) + list(self.classifier.parameters()),
            lr=learning_rate
        )

        self.clf_criterion = nn.BCELoss()
    
    def coral_loss(self, source, target):
        batch_size_s = source.size(0)
        batch_size_t = target.size(0)

        source_centered = source - torch.mean(source, dim=0, keepdim=True)
        target_centered = target - torch.mean(target, dim=0, keepdim=True)

        cov_source = torch.mm(source_centered.t(), source_centered) / (batch_size_s - 1)
        cov_target = torch.mm(target_centered.t(), target_centered) / (batch_size_t - 1)

        loss = torch.sum(torch.pow(cov_source - cov_target, 2)) / (4 * source.size(1) * source.size(1))
        
        return loss
    
    def fit(self, Xs, Ys, Xt):
        Xs_tensor = torch.FloatTensor(Xs).to(self.device)
        Ys_tensor = torch.FloatTensor(Ys).view(-1, 1).to(self.device)
        Xt_tensor = torch.FloatTensor(Xt).to(self.device)

        source_dataset = TensorDataset(Xs_tensor, Ys_tensor)
        target_dataset = TensorDataset(Xt_tensor)
        
        source_loader = DataLoader(source_dataset, batch_size=self.batch_size, shuffle=True)
        target_loader = DataLoader(target_dataset, batch_size=self.batch_size, shuffle=True)

        for epoch in range(self.epochs):
            for (Xs_batch, Ys_batch), (Xt_batch,) in zip(source_loader, target_loader):
                self.optimizer.zero_grad()

                features_src = self.feature_extractor(Xs_batch)
                features_tar = self.feature_extractor(Xt_batch)

                clf_output = self.classifier(features_src)
                clf_loss = self.clf_criterion(clf_output, Ys_batch)

                coral_loss = self.coral_loss(features_src, features_tar)

                total_loss = clf_loss + self.lambda_coral * coral_loss
                
                total_loss.backward()
                self.optimizer.step()

        with torch.no_grad():
            Xs_features = self.feature_extractor(Xs_tensor).cpu().numpy()
            Xt_features = self.feature_extractor(Xt_tensor).cpu().numpy()
        
        return Xs_features, Xt_features
    
    def predict(self, Xt):
        Xt_tensor = torch.FloatTensor(Xt).to(self.device)
        with torch.no_grad():
            features = self.feature_extractor(Xt_tensor)
            predictions = self.classifier(features).cpu().numpy().flatten()
        return predictions

# 3. DDC (Deep Domain Confusion)
class DDC:
    def __init__(self, input_dim=18, epochs=100, batch_size=32, learning_rate=0.001, lambda_ddc=0.1):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.feature_extractor = FeatureExtractor(input_dim).to(self.device)
        self.classifier = Classifier().to(self.device)
        
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.lambda_ddc = lambda_ddc

        self.optimizer = optim.Adam(
            list(self.feature_extractor.parameters()) + list(self.classifier.parameters()),
            lr=learning_rate
        )

        self.clf_criterion = nn.BCELoss()
    
    def mmd_loss(self, source, target, kernel_type='rbf', kernel_param=1.0):
        n_s = source.size(0)
        n_t = target.size(0)

        X = torch.cat([source, target], dim=0)

        if kernel_type == 'linear':
            K = torch.mm(X, X.t())
        elif kernel_type == 'rbf':
            XX = torch.sum(X * X, dim=1, keepdim=True)
            XY = torch.mm(X, X.t())
            K = torch.exp(-(XX - 2 * XY + XX.t()) / (2 * kernel_param ** 2))

        K_ss = K[:n_s, :n_s]
        K_st = K[:n_s, n_s:]
        K_ts = K[n_s:, :n_s]
        K_tt = K[n_s:, n_s:]

        mmd = K_ss.sum() / (n_s * n_s) + K_tt.sum() / (n_t * n_t) - 2 * K_st.sum() / (n_s * n_t)
        
        return mmd
    
    def fit(self, Xs, Ys, Xt):

        Xs_tensor = torch.FloatTensor(Xs).to(self.device)
        Ys_tensor = torch.FloatTensor(Ys).view(-1, 1).to(self.device)
        Xt_tensor = torch.FloatTensor(Xt).to(self.device)

        source_dataset = TensorDataset(Xs_tensor, Ys_tensor)
        target_dataset = TensorDataset(Xt_tensor)
        
        source_loader = DataLoader(source_dataset, batch_size=self.batch_size, shuffle=True)
        target_loader = DataLoader(target_dataset, batch_size=self.batch_size, shuffle=True)

        for epoch in range(self.epochs):
            for (Xs_batch, Ys_batch), (Xt_batch,) in zip(source_loader, target_loader):
                self.optimizer.zero_grad()

                features_src = self.feature_extractor(Xs_batch)
                features_tar = self.feature_extractor(Xt_batch)

                clf_output = self.classifier(features_src)
                clf_loss = self.clf_criterion(clf_output, Ys_batch)

                mmd_loss = self.mmd_loss(features_src, features_tar)

                total_loss = clf_loss + self.lambda_ddc * mmd_loss
                
                total_loss.backward()
                self.optimizer.step()

        with torch.no_grad():
            Xs_features = self.feature_extractor(Xs_tensor).cpu().numpy()
            Xt_features = self.feature_extractor(Xt_tensor).cpu().numpy()
        
        return Xs_features, Xt_features
    
    def predict(self, Xt):
        Xt_tensor = torch.FloatTensor(Xt).to(self.device)
        with torch.no_grad():
            features = self.feature_extractor(Xt_tensor)
            predictions = self.classifier(features).cpu().numpy().flatten()
        return predictions

# Rotation forest
def fit_predict(Xs, Ys, Xt):    
    Xs_new, Xt_new = Xs, Xt
    
    x_train = Xs_new 
    y_train = Ys   
    y_train.reshape(1, -1)
    x_test = Xt_new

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
        
        model = DecisionTreeClassifier(criterion='entropy',max_depth=3, min_samples_leaf=4)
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
            
    ypre = np.array(final_prediction) 
    return ypre  

def evaluate_correlation(y_true, y_pred):
    pearson_corr, pearson_p = stats.pearsonr(y_true, y_pred)
    spearman_corr, spearman_p = stats.spearmanr(y_true, y_pred, axis=None)
    kendall_corr, kendall_p = stats.kendalltau(y_true, y_pred)
    
    return {
        'pearson': (pearson_corr, pearson_p),
        'spearman': (spearman_corr, spearman_p),
        'kendall': (kendall_corr, kendall_p)
    }

def format_correlation_result(corr, p_value):
    corr_formatted = round(corr, 4)
    p_formatted = round(p_value, 4)
    if p_value < 1e-4:
        p_str = f"{p_value:.4e}"
    else:
        p_str = f"{p_formatted:.4f}"
    return f"{corr_formatted:.4f} ({p_str})"

def save_results_to_excel(results_dict, excel_file_path):

    methods = ['DeepCoral', 'DDC', 'DANN', 'TCAHEM']

    data = {
        'Methods': methods,
        'DSW-Pearson': [''] * len(methods),
        'DSW-Spearman': [''] * len(methods),
        'DSW-Kendall': [''] * len(methods),
        'Conservation-Pearson': [''] * len(methods),
        'Conservation-Spearman': [''] * len(methods),
        'Conservation-Kendall': [''] * len(methods)
    }

    for idx, method in enumerate(methods[:3]):  # DeepCoral, DDC, DANN
        if method in results_dict and 'dsw_direct' in results_dict[method]:
            data['DSW-Pearson'][idx] = format_correlation_result(*results_dict[method]['dsw_direct']['pearson'])
            data['DSW-Spearman'][idx] = format_correlation_result(*results_dict[method]['dsw_direct']['spearman'])
            data['DSW-Kendall'][idx] = format_correlation_result(*results_dict[method]['dsw_direct']['kendall'])

            data['Conservation-Pearson'][idx] = format_correlation_result(*results_dict[method]['conserv_direct']['pearson'])
            data['Conservation-Spearman'][idx] = format_correlation_result(*results_dict[method]['conserv_direct']['spearman'])
            data['Conservation-Kendall'][idx] = format_correlation_result(*results_dict[method]['conserv_direct']['kendall'])

    if 'TCA' in results_dict:
        idx = methods.index('TCAHEM')
        data['DSW-Pearson'][idx] = format_correlation_result(*results_dict['TCA']['dsw']['pearson'])
        data['DSW-Spearman'][idx] = format_correlation_result(*results_dict['TCA']['dsw']['spearman'])
        data['DSW-Kendall'][idx] = format_correlation_result(*results_dict['TCA']['dsw']['kendall'])

        data['Conservation-Pearson'][idx] = format_correlation_result(*results_dict['TCA']['conserv']['pearson'])
        data['Conservation-Spearman'][idx] = format_correlation_result(*results_dict['TCA']['conserv']['spearman'])
        data['Conservation-Kendall'][idx] = format_correlation_result(*results_dict['TCA']['conserv']['kendall'])

    df = pd.DataFrame(data)

    with pd.ExcelWriter(excel_file_path, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Correlation Results')

        ws = writer.sheets['Correlation Results']

        ws.merge_cells('B1:D1')
        ws.merge_cells('E1:G1')
        ws['B1'] = 'DSW score-based correlation analysis'
        ws['E1'] = 'Conservation score-based correlation analysis'

        ws.column_dimensions['A'].width = 12
        for col in ['B', 'C', 'D', 'E', 'F', 'G']:
            ws.column_dimensions[col].width = 25

        from openpyxl.styles import Font, Alignment

        header_font = Font(bold=True)
        for cell in ws['1:2']:
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')

        for row in ws.iter_rows(min_row=3, max_row=len(methods) + 2):
            for cell in row[1:]:
                cell.alignment = Alignment(horizontal='center')
    
    print(f"results: {excel_file_path}")

if __name__ == '__main__':
    start = datetime.now()
    hsa_feature = np.loadtxt('hsa_feature1913×18.txt', dtype=float)
    hsa_label_dsw_score = np.loadtxt('hsa_dsw_score_1913.txt', dtype=float) 
    hsa_label_conserv_score = np.loadtxt('hsa_conserv_score_1913.txt', dtype='float32') 
    
    mmu_feature = np.loadtxt('mmu_feature182×18.txt', dtype=float) 
    mmu_label = np.loadtxt('mmu_label.txt', dtype=float)

    pred_name = np.loadtxt('pred_name_1913.txt', dtype=str) # 1913

    dsw_name = np.loadtxt('dsw_name_1913.txt', dtype=str) # 1913
    conservation_name = np.loadtxt('conservation_name_1913.txt', dtype=str) # 1011
    
    Xs0, Ys, Xt0 = np.asarray(mmu_feature), mmu_label, np.asarray(hsa_feature)
    y_true_dsw = list(hsa_label_dsw_score)
    y_true_conserv = list(hsa_label_conserv_score)

    all_results = {}

    kernel_list = ['laplacian']
    for kernel_name in kernel_list:

        tca = TCA(kernel_type=kernel_name, dim=14, miu=100, delta=0.01)
        Xs_tca, Xt_tca = tca.fit(Xs0, Xt0)
        y_pred_tca = fit_predict(Xs_tca, Ys, Xt_tca) 

        y_pred_dsw_tca = []
        for a in range(len(dsw_name)):
            if str(dsw_name[a]) in list(pred_name):
                bb = list(pred_name).index(dsw_name[a])
                aa = y_pred_tca[bb]
                y_pred_dsw_tca.append(aa)

        tca_dsw_results = evaluate_correlation(y_true_dsw, y_pred_dsw_tca)
        print(f'Pearson: {tca_dsw_results["pearson"]}')
        print(f'Spearman: {tca_dsw_results["spearman"]}')
        print(f'Kendall: {tca_dsw_results["kendall"]}')
        print('-------------------------------------')

        y_pred_conserv_tca = []
        for a in range(len(conservation_name)):
            if str(conservation_name[a]) in list(pred_name):
                bb = list(pred_name).index(conservation_name[a])
                aa = y_pred_tca[bb]
                y_pred_conserv_tca.append(aa)

        tca_conserv_results = evaluate_correlation(y_true_conserv, y_pred_conserv_tca)
        print(f'Pearson: {tca_conserv_results["pearson"]}')
        print(f'Spearman: {tca_conserv_results["spearman"]}')
        print(f'Kendall: {tca_conserv_results["kendall"]}')
        print('-------------------------------------')

        all_results['TCA'] = {
            'dsw': tca_dsw_results,
            'conserv': tca_conserv_results
        }

    from sklearn.preprocessing import StandardScaler
    scaler_src = StandardScaler()
    scaler_tar = StandardScaler()
    
    Xs_scaled = scaler_src.fit_transform(array(Xs0))
    Xt_scaled = scaler_tar.fit_transform(array(Xt0))

    deep_da_methods = {
        'DANN': DANN(input_dim=Xs_scaled.shape[1], epochs=200, batch_size=32, learning_rate=0.001),
        'DeepCoral': DeepCORAL(input_dim=Xs_scaled.shape[1], epochs=200, batch_size=32, learning_rate=0.001, lambda_coral=1),
        'DDC': DDC(input_dim=Xs_scaled.shape[1], epochs=200, batch_size=32, learning_rate=0.001, lambda_ddc=1),
    }

    for method_name, method in deep_da_methods.items():

        start_time = datetime.now()

        Xs_features, Xt_features = method.fit(Xs_scaled, Ys, Xt_scaled)
        train_time = datetime.now() - start_time
        y_pred_direct = method.predict(Xt_scaled)

        y_pred_dsw_direct = []
        for a in range(len(dsw_name)):
            if str(dsw_name[a]) in list(pred_name):
                bb = list(pred_name).index(dsw_name[a])
                aa = y_pred_direct[bb]
                y_pred_dsw_direct.append(aa)
        
        dsw_direct_results = evaluate_correlation(y_true_dsw, y_pred_dsw_direct)
        print(f'Pearson: {dsw_direct_results["pearson"]}')
        print(f'Spearman: {dsw_direct_results["spearman"]}')
        print(f'Kendall: {dsw_direct_results["kendall"]}')
        print('-------------------------------------')

        y_pred_conserv_direct = []
        for a in range(len(conservation_name)):
            if str(conservation_name[a]) in list(pred_name):
                bb = list(pred_name).index(conservation_name[a])
                aa = y_pred_direct[bb]
                y_pred_conserv_direct.append(aa)
        
        conserv_direct_results = evaluate_correlation(y_true_conserv, y_pred_conserv_direct)
        print(f'Pearson: {conserv_direct_results["pearson"]}')
        print(f'Spearman: {conserv_direct_results["spearman"]}')
        print(f'Kendall: {conserv_direct_results["kendall"]}')
        print('-------------------------------------')

        all_results[method_name] = {
            'dsw_direct': dsw_direct_results,
            'conserv_direct': conserv_direct_results,
            'train_time': train_time
        }

    excel_file = 'correlation_analysis_results888.xlsx'
    save_results_to_excel(all_results, excel_file)
    
    end = datetime.now()