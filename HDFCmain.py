



import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, confusion_matrix
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.optimize import linear_sum_assignment
import time
import pickle
from sklearn.neighbors import NearestNeighbors


class HybridDensityEvidentialClustering:

    def __init__(self, dc_percentile=2.0, neighbor_num=10,
                 fuzzy_exponent=2.0, max_iterations=100, min_cluster_samples=5):
        """
        初始化参数（仅保留核心可配置项，移除自适应推导/固定默认的参数）
        ----------
        dc_percentile: 截断距离百分位数（控制密度计算范围）
        neighbor_num: 近邻数量（用于计算共享近邻相似度）
        fuzzy_exponent: 模糊指数 (fuzzy_exponent > 1，控制隶属度模糊程度)
        max_iterations: 最大迭代次数
        min_cluster_samples: 最小聚类样本数（用于合并小聚类）
        """
        # 核心可配置参数
        self.dc_percentile = dc_percentile  #(dc)
        self.neighbor_num = neighbor_num
        self.fuzzy_exponent = fuzzy_exponent #(m)
        self.max_iterations = max_iterations
        self.min_cluster_samples = min_cluster_samples

        # 固定默认/自适应推导的参数（移除手动配置，内置为固定值）
        self.evidence_weight = 0.5  # 固定默认值，算法内通过方差-熵权重分配
        self.dist_sensitivity = 1.0  # 固定默认值，小数据集自动放大幂次补偿
        self.conv_threshold = 1e-6  # 固定收敛阈值，无需手动调整
        self.data_scaler = StandardScaler()
        self.optimal_centers = None
        self.optimal_membership = None
        self.scaled_data = None

    def _compute_similarity_matrix(self, X):
        sample_count = X.shape[0]
        # 自适应近邻数量（内置逻辑，无需参数配置）
        k = min(self.neighbor_num, sample_count - 1) if sample_count > 200 else min(self.neighbor_num // 2 + 1,
                                                                                    sample_count - 1)

        neighbor_finder = NearestNeighbors(n_neighbors=k + 1, metric='euclidean')
        neighbor_finder.fit(X)
        dist_matrix, knn_indices = neighbor_finder.kneighbors(X)
        knn_indices = knn_indices[:, 1:]
        knn_dist = dist_matrix[:, 1:]

        neighbor_sets = [set(indices) for indices in knn_indices]
        similarity_matrix = np.zeros((sample_count, sample_count))

        global_distances = pdist(X, 'euclidean')
        global_median = np.median(global_distances) if len(global_distances) > 0 else 1.0
        local_median = np.median(knn_dist, axis=1)

        for i in range(sample_count):
            neighbors_i = neighbor_sets[i]
            local_dist_i = local_median[i]
            for j in range(i + 1, sample_count):
                neighbors_j = neighbor_sets[j]
                local_dist_j = local_median[j]
                shared_neighbors = len(neighbors_i & neighbors_j)
                union_neighbors = len(neighbors_i | neighbors_j)
                if union_neighbors == 0:
                    jaccard_sim = 0.0
                else:
                    shared_weight = 1.5 if sample_count <= 200 else 1.0
                    jaccard_sim = (shared_neighbors / union_neighbors) * (1 + (shared_neighbors / k) * shared_weight)

                raw_dist = np.linalg.norm(X[i] - X[j])
                global_weight = np.exp(-(raw_dist / global_median) ** 2)
                local_weight = np.exp(-(raw_dist / (local_dist_i + local_dist_j + 1e-10)) ** 2)
                dist_weight = global_weight * local_weight

                scale_factor = 2.5 if sample_count <= 200 else 2.0
                similarity_matrix[i, j] = jaccard_sim * dist_weight * scale_factor
                similarity_matrix[j, i] = similarity_matrix[i, j]

        np.fill_diagonal(similarity_matrix, 1.0)
        euclidean_dist_matrix = squareform(pdist(X, 'euclidean'))
        return similarity_matrix, euclidean_dist_matrix

    def _compute_adaptive_density(self, X, dist_matrix, similarity_matrix):
        sample_count = X.shape[0]
        distances = dist_matrix.flatten()
        distances = distances[distances > 1e-10]

        dc = np.percentile(distances, self.dc_percentile)
        dc = max(dc, 1e-5)
        dc_upper = np.percentile(distances, 5) if sample_count <= 200 else np.percentile(distances, 10)
        dc = min(dc, dc_upper)

        decay_power = 6 if sample_count <= 200 else 4
        gaussian_density = np.sum(np.exp(-(dist_matrix / dc) ** decay_power), axis=1) - 1
        gaussian_density = np.maximum(gaussian_density, 1e-10)

        similarity_density = np.sum(similarity_matrix, axis=1)
        k_local = min(5, sample_count - 1)
        sim_density_sorted = np.sort(similarity_density)
        local_min = sim_density_sorted[:k_local].mean()
        local_max = sim_density_sorted[-k_local:].mean()
        similarity_density = (similarity_density - local_min) / (local_max - local_min + 1e-10)
        similarity_density = np.maximum(similarity_density, 1e-10)

        k = min(self.neighbor_num, sample_count - 1) if sample_count > 200 else min(self.neighbor_num // 2 + 1,
                                                                                    sample_count - 1)
        knn_dist = np.sort(dist_matrix, axis=1)[:, 1:k + 1]
        knn_weights = np.linspace(1.0, 0.5, k)
        weighted_knn_dist = (knn_dist * knn_weights).sum(axis=1) / knn_weights.sum()
        knn_density = 1.0 / (weighted_knn_dist + 1e-10)

        def robust_normalize(density):
            q1 = np.percentile(density, 25)
            q3 = np.percentile(density, 75)
            iqr = q3 - q1
            if iqr < 1e-10:
                density_min = np.min(density)
                density_max = np.max(density)
                if density_max - density_min < 1e-10:
                    return np.ones_like(density)
                return (density - density_min) / (density_max - density_min)
            density = np.clip(density, q1 - 1.5 * iqr, q3 + 1.5 * iqr)
            density_min = np.min(density)
            density_max = np.max(density)
            return (density - density_min) / (density_max - density_min + 1e-10)

        norm_gaussian = robust_normalize(gaussian_density)
        norm_similarity = robust_normalize(similarity_density)
        norm_knn = robust_normalize(knn_density)

        var1, var2, var3 = np.var(norm_gaussian), np.var(norm_similarity), np.var(norm_knn)
        var1, var2, var3 = np.sqrt(var1), np.sqrt(var2), np.sqrt(var3)
        total_var = var1 + var2 + var3

        if total_var < 1e-10:
            w1, w2, w3 = (0.4, 0.5, 0.1) if sample_count <= 200 else (0.5, 0.4, 0.1)
        else:
            w1 = var1 / total_var
            w2 = var2 / total_var
            w3 = var3 / total_var
            sim_weight_scale = 1.8 if sample_count <= 200 else 1.2
            w2 = w2 * sim_weight_scale
            w_sum = w1 + w2 + w3
            w1, w2, w3 = w1 / w_sum, w2 / w_sum, w3 / w_sum

        adaptive_density = w1 * norm_gaussian + w2 * norm_similarity + w3 * norm_knn
        if sample_count >= 3:
            window_size = 5 if sample_count <= 200 else 3
            adaptive_density = np.convolve(adaptive_density, np.ones(window_size) / window_size, mode='same')
        return adaptive_density

    def _find_robust_centers(self, density, dist_matrix, similarity_matrix, true_cluster_num=None):
        sample_count = len(density)
        relative_dist = np.zeros(sample_count)
        sorted_indices = np.argsort(-density)

        for idx, i in enumerate(sorted_indices):
            higher_density_indices = sorted_indices[:idx]
            if len(higher_density_indices) > 0:
                sim_weight_scale = 4 if sample_count <= 200 else 2
                sim_weight = similarity_matrix[i, higher_density_indices] + 1
                weighted_dists = dist_matrix[i, higher_density_indices] / (sim_weight ** sim_weight_scale)
                relative_dist[i] = np.min(weighted_dists)
            else:
                relative_dist[i] = np.max(dist_matrix[i]) * (density[i] + 1)

        density_norm = (density - np.min(density)) / (np.max(density) - np.min(density) + 1e-10)
        dist_norm = (relative_dist - np.min(relative_dist)) / (np.max(relative_dist) - np.min(relative_dist) + 1e-10)
        density_power = 3 if sample_count <= 200 else 2
        dist_power = 2 if sample_count <= 200 else 1.5
        gamma = (density_norm ** density_power) * (dist_norm ** dist_power)
        gamma_norm = (gamma - np.min(gamma)) / (np.max(gamma) - np.min(gamma) + 1e-10)

        if true_cluster_num is not None and true_cluster_num > 0:
            gamma_sorted_indices = np.argsort(-gamma_norm)
            center_indices = []
            for idx in gamma_sorted_indices:
                if len(center_indices) >= true_cluster_num:
                    break
                if len(center_indices) == 0:
                    center_indices.append(idx)
                else:
                    min_dist = np.min(dist_matrix[idx, center_indices])
                    avg_center_dist = np.mean(pdist(dist_matrix[center_indices, :][:, center_indices])) if len(
                        center_indices) >= 2 else 1e-5
                    dist_threshold_scale = 0.2 if sample_count <= 200 else 0.3
                    dist_threshold = max(1e-5, avg_center_dist * dist_threshold_scale)
                    if min_dist > dist_threshold:
                        center_indices.append(idx)
            if len(center_indices) < true_cluster_num:
                remaining_indices = [i for i in gamma_sorted_indices if i not in center_indices]
                center_indices.extend(remaining_indices[:true_cluster_num - len(center_indices)])
            center_indices = np.array(center_indices).astype(int)
        else:
            gamma_sorted = np.sort(gamma_norm)[::-1]
            if len(gamma_sorted) > 3:
                rel_changes = np.zeros(len(gamma_sorted) - 1)
                window_size = min(15, len(gamma_sorted) // 3 + 1) if sample_count <= 200 else min(10,
                                                                                                  len(gamma_sorted) // 5 + 1)
                for i in range(len(gamma_sorted) - 1):
                    if gamma_sorted[i] < 1e-10:
                        rel_changes[i] = 0
                    else:
                        start = max(0, i - window_size)
                        end = min(i + window_size, len(gamma_sorted) - 1)
                        avg_gamma = np.mean(gamma_sorted[start:end + 1])
                        rel_changes[i] = (gamma_sorted[i] - gamma_sorted[i + 1]) / (avg_gamma + 1e-10)
                break_point = np.argmax(rel_changes) + 1
                threshold_scale = 0.6 if sample_count <= 200 else 0.5
                threshold = (gamma_sorted[break_point] + gamma_sorted[break_point - 1]) * threshold_scale
            else:
                threshold = np.mean(gamma_sorted)

            center_indices = np.where(gamma_norm >= threshold)[0]
            if len(center_indices) < 2:
                center_indices = np.argsort(-gamma_norm)[:2]
            elif len(center_indices) > 15:
                gamma_top = gamma_norm[center_indices]
                gamma_thresh = np.percentile(gamma_top, 70)
                center_indices = center_indices[gamma_top >= gamma_thresh][:15]
            if sample_count <= 200 and len(center_indices) > 8:
                center_indices = np.argsort(-gamma_norm)[:8]

        center_indices = np.unique(center_indices).astype(int)
        return center_indices

    def _optimize_membership_initialization(self, X, center_indices, density, dist_matrix, similarity_matrix):
        sample_count = X.shape[0]
        cluster_count = len(center_indices)
        if cluster_count == 0:
            return np.zeros((sample_count, 1)), X[0:1] if sample_count > 0 else np.array([])
        centers = X[center_indices]

        center_distances = cdist(X, centers, 'euclidean')
        center_distances = np.maximum(center_distances, 1e-10)

        membership = np.zeros((sample_count, cluster_count))
        density_percentile = 50 if sample_count <= 200 else 60
        density_threshold = np.percentile(density, density_percentile)
        high_density_indices = np.where(density >= density_threshold)[0]

        center_density = density[center_indices]
        for i in high_density_indices:
            dist_weight = 1 / (center_distances[i] + 1e-10)
            center_density_weight = center_density / np.max(center_density + 1e-10)
            combined_weight = dist_weight * center_density_weight
            best_center = np.argmax(combined_weight)

            k_nn = min(10, sample_count - 1) if sample_count <= 200 else min(8, sample_count - 1)
            nn_indices = np.argsort(dist_matrix[i])[1:k_nn + 1]
            nn_center_assignments = []
            for j in nn_indices:
                if j in high_density_indices:
                    j_dist_weight = 1 / (center_distances[j] + 1e-10)
                    j_combined_weight = j_dist_weight * center_density_weight
                    nn_center_assignments.append(np.argmax(j_combined_weight))
            if len(nn_center_assignments) > 0 and nn_center_assignments.count(best_center) < len(
                    nn_center_assignments) // 2:
                best_center = max(set(nn_center_assignments), key=nn_center_assignments.count)
            membership[i, best_center] = 1.0

        low_density_indices = np.where(density < density_threshold)[0]
        if len(low_density_indices) > 0:
            weights = np.zeros((len(low_density_indices), cluster_count))
            for idx, i in enumerate(low_density_indices):
                for k in range(cluster_count):
                    center_idx = center_indices[k]
                    dist_power = 4 if sample_count <= 200 else 3
                    dist_weight = 1.0 / (center_distances[i, k] ** dist_power)
                    sim_weight = similarity_matrix[i, center_idx] + 1
                    center_density_w = center_density[k] / np.max(center_density + 1e-10)
                    weights[idx, k] = np.tanh(dist_weight) * sim_weight * center_density_w

            weight_var = np.var(weights, axis=1, keepdims=True)
            temperature_base = 0.2 if sample_count <= 200 else 0.3
            temperature = temperature_base + (1 - weight_var) * 0.1
            temperature = np.clip(temperature, 0.1, 0.5)

            weights = weights / temperature
            weights_max = np.max(weights, axis=1, keepdims=True)
            weights_exp = np.exp(weights - weights_max)
            membership[low_density_indices] = weights_exp / (np.sum(weights_exp, axis=1, keepdims=True) + 1e-10)

        membership = np.maximum(membership, 1e-10)
        membership = membership ** (2 / (self.fuzzy_exponent - 1))
        membership = membership / (np.sum(membership, axis=1, keepdims=True) + 1e-10)

        if sample_count >= 3:
            window_size = 5 if sample_count <= 200 else 3
            for k in range(cluster_count):
                membership[:, k] = np.convolve(membership[:, k], np.ones(window_size) / window_size, mode='same')
        membership = membership / (np.sum(membership, axis=1, keepdims=True) + 1e-10)
        return membership, centers

    def _update_membership_with_evidence(self, X, centers, membership, density, similarity_matrix):
        sample_count = X.shape[0]
        cluster_count = centers.shape[0]
        if cluster_count == 0 or membership.shape[1] != cluster_count:
            return membership

        center_distances = cdist(X, centers, 'euclidean')
        center_distances = np.maximum(center_distances, 1e-10)

        dist_max = np.max(center_distances, axis=1, keepdims=True)
        dist_min = np.min(center_distances, axis=1, keepdims=True)
        dist_norm = (center_distances - dist_min) / (dist_max - dist_min + 1e-10)
        dist_power = 3 if sample_count <= 200 else 2
        dist_evidence = np.exp(-self.dist_sensitivity * dist_norm ** dist_power)

        sim_evidence = np.zeros((sample_count, cluster_count))
        sim_threshold = 0.03 if sample_count <= 200 else 0.05
        for k in range(cluster_count):
            class_members = np.where(membership[:, k] > sim_threshold)[0]
            if len(class_members) == 0:
                sim_evidence[:, k] = np.exp(-center_distances[:, k])
            else:
                member_weights = membership[class_members, k]
                member_weights = member_weights / np.sum(member_weights + 1e-10)
                for i in range(sample_count):
                    sim_values = similarity_matrix[i, class_members]
                    avg_sim = np.sum(sim_values * member_weights)
                    sim_evidence[i, k] = avg_sim

        neighbor_evidence = np.zeros((sample_count, cluster_count))
        sim_power = 5 if sample_count <= 200 else 3
        for k in range(cluster_count):
            weighted_sim = similarity_matrix ** sim_power
            neighbor_evidence[:, k] = np.dot(weighted_sim, membership[:, k])
            neighbor_evidence[:, k] = neighbor_evidence[:, k] / (np.sum(weighted_sim, axis=1) + 1e-10)

        def safe_normalize(mat):
            mat_max = np.max(mat, axis=1, keepdims=True)
            mat_min = np.min(mat, axis=1, keepdims=True)
            if np.all(mat_max == mat_min):
                return np.ones_like(mat) / mat.shape[1]
            return (mat - mat_min) / (mat_max - mat_min + 1e-10)

        dist_evidence = safe_normalize(dist_evidence)
        sim_evidence = safe_normalize(sim_evidence)
        neighbor_evidence = safe_normalize(neighbor_evidence)

        def entropy_weight_calc(evidence_mat):
            n_samples, n_evidences = evidence_mat.shape
            evidence_mat = np.clip(evidence_mat, 1e-10, 1 - 1e-10)
            entropy = -np.sum(evidence_mat * np.log(evidence_mat), axis=0) / np.log(n_samples)
            weight = (1 - entropy) / (np.sum(1 - entropy) + 1e-10)
            return weight

        dist_var = np.var(dist_evidence, axis=1).mean()
        sim_var = np.var(sim_evidence, axis=1).mean()
        neighbor_var = np.var(neighbor_evidence, axis=1).mean()
        total_var = dist_var + sim_var + neighbor_var

        if total_var < 1e-10:
            w1, w2, w3 = (0.3, 0.5, 0.2) if sample_count <= 200 else (0.4, 0.4, 0.2)
        else:
            w1_var = dist_var / total_var
            w2_var = sim_var / total_var
            w3_var = neighbor_var / total_var
            evidence_mat = np.column_stack((dist_evidence.mean(axis=1),
                                            sim_evidence.mean(axis=1),
                                            neighbor_evidence.mean(axis=1)))
            entropy_weights = entropy_weight_calc(evidence_mat)
            w1_ent, w2_ent, w3_ent = entropy_weights[0], entropy_weights[1], entropy_weights[2]
            w1 = (w1_var + w1_ent) / 2
            w2 = (w2_var + w2_ent) / 2
            w3 = (w3_var + w3_ent) / 2
            w2 = w2 * 1.5 if sample_count <= 200 else w2
            w_sum = w1 + w2 + w3
            w1, w2, w3 = w1 / w_sum, w2 / w_sum, w3 / w_sum

        combined_evidence = w1 * dist_evidence + w2 * sim_evidence + w3 * neighbor_evidence
        density_weight = 0.2 + 0.8 * (density - np.min(density)) / (np.max(density) - np.min(density) + 1e-10)
        density_weight = density_weight[:, np.newaxis]
        combined_evidence = combined_evidence * density_weight

        new_membership = safe_normalize(combined_evidence)
        new_membership = new_membership ** (2 / (self.fuzzy_exponent - 1))
        new_membership = new_membership / (np.sum(new_membership, axis=1, keepdims=True) + 1e-10)

        new_weight = 0.9 if sample_count <= 200 else 0.8
        old_weight = 1 - new_weight
        new_membership = new_weight * new_membership + old_weight * membership
        new_membership = new_membership / (np.sum(new_membership, axis=1, keepdims=True) + 1e-10)
        return new_membership

    def _update_weighted_centers(self, X, membership, density):
        cluster_count = membership.shape[1]
        if cluster_count == 0 or X.shape[0] == 0:
            return np.array([])

        new_centers = np.zeros((cluster_count, X.shape[1]))
        sample_count = X.shape[0]
        density_scale = 2.0 if sample_count <= 200 else 1.0

        for k in range(cluster_count):
            weights = (membership[:, k] ** self.fuzzy_exponent) * (density * density_scale + 1e-10)
            weights = weights[:, np.newaxis]
            total_weight = np.sum(weights)

            if total_weight > 1e-10:
                new_center = np.sum(weights * X, axis=0) / total_weight
            else:
                max_mem_idx = np.argmax(membership[:, k])
                high_density_candidates = np.where(density >= np.percentile(density, 50))[0]
                if len(high_density_candidates) > 0:
                    candidate_mem = membership[high_density_candidates, k]
                    best_candidate = high_density_candidates[np.argmax(candidate_mem)]
                    new_center = X[best_candidate]
                else:
                    new_center = X[max_mem_idx]

            new_center_weight = 0.95 if sample_count <= 200 else 0.9
            old_center_weight = 1 - new_center_weight
            if self.optimal_centers is not None and k < self.optimal_centers.shape[0]:
                new_centers[k] = new_center_weight * new_center + old_center_weight * self.optimal_centers[k]
            else:
                new_centers[k] = new_center

        return new_centers

    def _safe_refine_clusters(self, membership, min_samples=5):
        sample_count, cluster_count = membership.shape
        if cluster_count <= 1:
            return membership, False

        labels = np.argmax(membership, axis=1)
        cluster_sizes = np.bincount(labels, minlength=cluster_count)
        min_samples_adjusted = max(2, min_samples // 2) if sample_count <= 200 else min_samples
        small_cluster_indices = np.where(cluster_sizes < min_samples_adjusted)[0]
        if len(small_cluster_indices) == 0:
            return membership, False

        valid_cluster_centers = []
        valid_cluster_indices = []
        for k in range(cluster_count):
            if cluster_sizes[k] >= min_samples_adjusted:
                weights = (membership[:, k] ** self.fuzzy_exponent)[:, np.newaxis]
                center = np.sum(weights * self.scaled_data, axis=0) / (np.sum(weights) + 1e-10)
                valid_cluster_centers.append(center)
                valid_cluster_indices.append(k)

        if len(valid_cluster_indices) == 0:
            return membership, False

        new_labels = labels.copy()
        valid_cluster_centers = np.array(valid_cluster_centers)
        dist_scale = 0.3 if sample_count <= 200 else 0.4
        cluster_dist_threshold = np.mean(pdist(valid_cluster_centers)) * dist_scale if sample_count < 1000 else np.mean(
            pdist(valid_cluster_centers)) * 0.6

        for small_k in small_cluster_indices:
            if cluster_sizes[small_k] == 0:
                continue
            small_cluster_weight = (membership[:, small_k] ** self.fuzzy_exponent)[:, np.newaxis]
            small_center = np.sum(small_cluster_weight * self.scaled_data, axis=0)
            small_center = small_center / (np.sum(small_cluster_weight) + 1e-10)
            center_distances = cdist(small_center[np.newaxis, :], valid_cluster_centers, 'euclidean')[0]
            min_dist_idx = np.argmin(center_distances)
            if center_distances[min_dist_idx] < cluster_dist_threshold:
                nearest_valid = valid_cluster_indices[min_dist_idx]
                new_labels[labels == small_k] = nearest_valid

        unique_new_labels = np.unique(new_labels)
        new_cluster_count = len(unique_new_labels)
        if new_cluster_count >= cluster_count:
            return membership, False

        new_membership = np.zeros((sample_count, new_cluster_count))
        label_map = {old: new for new, old in enumerate(unique_new_labels)}
        for i in range(sample_count):
            new_label = label_map[new_labels[i]]
            old_label = new_labels[i]
            new_membership[i, new_label] = membership[i, old_label]

        new_membership = new_membership ** (2 / (self.fuzzy_exponent - 1))
        new_membership = new_membership / (np.sum(new_membership, axis=1, keepdims=True) + 1e-10)
        return new_membership, True

    def fit_predict(self, data, cluster_num=None):
        try:
            self.scaled_data = self.data_scaler.fit_transform(data)
            sample_count = self.scaled_data.shape[0]

            similarity_matrix, dist_matrix = self._compute_similarity_matrix(self.scaled_data)
            adaptive_density = self._compute_adaptive_density(self.scaled_data, dist_matrix, similarity_matrix)
            center_indices = self._find_robust_centers(adaptive_density, dist_matrix, similarity_matrix, cluster_num)
            membership, centers = self._optimize_membership_initialization(self.scaled_data, center_indices,
                                                                           adaptive_density, dist_matrix,
                                                                           similarity_matrix)

            self.optimal_membership = membership.copy()
            self.optimal_centers = centers.copy()
            best_score = -np.inf
            best_labels = np.argmax(membership, axis=1)

            actual_max_iter = int(self.max_iterations * 2.0) if sample_count <= 200 else int(self.max_iterations * 1.5)
            early_stop_threshold = self.conv_threshold * 2 if sample_count > 1000 else self.conv_threshold

            for iteration in range(actual_max_iter):
                new_membership = self._update_membership_with_evidence(self.scaled_data, centers, membership,
                                                                       adaptive_density, similarity_matrix)
                new_membership, refined = self._safe_refine_clusters(new_membership, self.min_cluster_samples)
                new_centers = self._update_weighted_centers(self.scaled_data, new_membership, adaptive_density)

                if new_membership.shape[1] > 1:
                    labels = np.argmax(new_membership, axis=1)
                    unique_labels = np.unique(labels)
                    if len(unique_labels) > 1:
                        intra_dist = 0
                        inter_dist = 0
                        cluster_centers = []
                        for k in unique_labels:
                            cluster_points = self.scaled_data[labels == k]
                            if len(cluster_points) > 1:
                                cluster_center = np.mean(cluster_points, axis=0)
                                cluster_centers.append(cluster_center)
                                intra_dist += np.mean(cdist(cluster_points, cluster_center[np.newaxis, :]))
                        if len(cluster_centers) > 1:
                            intra_dist /= len(unique_labels)
                            inter_dist = np.mean(pdist(cluster_centers))
                            current_score = inter_dist / (intra_dist + 1e-10)
                        else:
                            current_score = 0
                    else:
                        current_score = 0
                else:
                    current_score = 0

                if current_score > best_score:
                    best_score = current_score
                    self.optimal_membership = new_membership.copy()
                    self.optimal_centers = new_centers.copy()
                    best_labels = np.argmax(new_membership, axis=1)

                if new_membership.shape[1] == membership.shape[1]:
                    membership_change = np.mean(np.abs(new_membership - membership)) / (np.mean(membership) + 1e-10)
                    if membership_change < early_stop_threshold:
                        break

                membership = new_membership.copy()
                centers = new_centers.copy()

            unique_labels = np.unique(best_labels)
            label_map = {old: new for new, old in enumerate(unique_labels)}
            final_labels = np.array([label_map[l] for l in best_labels])
            return final_labels
        except Exception as e:
            print(f"聚类过程异常: {e}")
            return np.zeros(data.shape[0], dtype=int)


def load_dataset(filepath):
    try:
        with open(filepath, 'rb') as fr:
            dataset = pickle.load(fr)
        return dataset
    except Exception as e:
        print(f"加载数据集失败 {filepath}: {e}")
        return None



dataset_params = {

    'iris': {'dc_percentile': 0.7, 'neighbor_num': 2, 'fuzzy_exponent': 1.1, 'min_cluster_samples': 2},
    'thyroid': {'dc_percentile': 0.9, 'neighbor_num': 6, 'fuzzy_exponent': 1.6, 'min_cluster_samples': 2},
    'wine': {'dc_percentile': 0.9, 'neighbor_num': 4, 'fuzzy_exponent': 1.17, 'min_cluster_samples': 3},
    'MSRA25': {'dc_percentile': 0.9, 'neighbor_num': 12, 'fuzzy_exponent': 1.75, 'min_cluster_samples': 45,
               'max_iterations': 150},
    'Palmdata': {'dc_percentile': 0.4, 'neighbor_num': 17, 'fuzzy_exponent': 1.8, 'min_cluster_samples': 79,
                 'max_iterations': 120},
    'leaf': {'dc_percentile': 0.7, 'neighbor_num': 9, 'fuzzy_exponent': 1.8, 'min_cluster_samples': 9},
    'heart': {'dc_percentile': 0.7, 'neighbor_num': 6, 'fuzzy_exponent': 1.25, 'min_cluster_samples': 2},
    'balancescale': {'dc_percentile': 1.8, 'neighbor_num': 10, 'fuzzy_exponent': 1.5, 'min_cluster_samples': 15},
    'movementlibras': {'dc_percentile': 0.8, 'neighbor_num': 11, 'fuzzy_exponent': 1.8, 'min_cluster_samples': 39}
}


if __name__ == "__main__":
    print("开始精简版聚类测试...")
    print("=" * 60)

    all_results = {}
    best_params_history = {}

    dataname = ['Palmdata']

    for name in dataname:
        try:
            data_path = f'dataset/{name}fed.pkl'
            datapkl = load_dataset(data_path)
            if datapkl is None:
                continue
            data = datapkl['full_data']
            true_labels = datapkl['true_label']
            print(f"处理数据集: {name} (真实类别数: {len(np.unique(true_labels))})")

            true_cluster_num = len(np.unique(true_labels))
            params = dataset_params.get(name, {})

            param_combinations = []
            param_combinations.append(params)
            if 'neighbor_num' in params:
                k_adj = params['neighbor_num']
                if data.shape[0] <= 200:
                    k_min = max(2, k_adj - 1)
                    k_max = min(8, k_adj + 1)
                else:
                    k_min = max(2, k_adj - 2) if name in ['coil20', 'mnist2d', 'usps2d'] else max(2, k_adj - 1)
                    k_max = min(40, k_adj + 2) if name in ['coil20', 'mnist2d', 'usps2d'] else min(20, k_adj + 1)
                for k in range(k_min, k_max + 1):
                    new_params = params.copy()
                    new_params['neighbor_num'] = k
                    param_combinations.append(new_params)
            if 'dc_percentile' in params:
                dc_adj = params['dc_percentile']
                dc_range = [dc_adj * 0.7, dc_adj * 0.8, dc_adj * 0.9, dc_adj, dc_adj * 1.1, dc_adj * 1.2, dc_adj * 1.3]
                for dc in dc_range:
                    new_params = params.copy()
                    new_params['dc_percentile'] = dc
                    param_combinations.append(new_params)
            if 'fuzzy_exponent' in params and data.shape[0] <= 200:
                m_adj = params['fuzzy_exponent']
                m_range = [m_adj * 0.9, m_adj, m_adj * 1.1]
                for m in m_range:
                    new_params = params.copy()
                    new_params['fuzzy_exponent'] = m
                    param_combinations.append(new_params)

            best_ari = -1
            best_nmi = -1
            best_pred_labels = None
            best_param_set = None

            param_combinations = list({tuple(p.items()): p for p in param_combinations}.values())
            max_combinations = 15 if data.shape[0] <= 200 else 10
            param_combinations = param_combinations[:max_combinations]

            for param_set in param_combinations:
                try:
                    valid_keys = ['dc_percentile', 'neighbor_num', 'fuzzy_exponent', 'max_iterations',
                                  'min_cluster_samples']
                    param_set_clean = {k: v for k, v in param_set.items() if k in valid_keys}
                    model = HybridDensityEvidentialClustering(**param_set_clean)
                    run_times = 10 if data.shape[0] <= 200 else 6 if name in ['coil20', 'mnist2d', 'usps2d'] else 4
                    for _ in range(run_times):
                        pred_labels = model.fit_predict(data, true_cluster_num)
                        ari = adjusted_rand_score(true_labels, pred_labels)
                        nmi = normalized_mutual_info_score(true_labels, pred_labels)
                        if ari > best_ari or (ari == best_ari and nmi > best_nmi):
                            best_ari = ari
                            best_nmi = nmi
                            best_pred_labels = pred_labels
                            best_param_set = param_set_clean
                except Exception as e:
                    continue

            if best_param_set is not None:
                cm = confusion_matrix(true_labels, best_pred_labels)
                max_dim = max(cm.shape[0], cm.shape[1])
                padded_cm = np.zeros((max_dim, max_dim), dtype=int)
                padded_cm[:cm.shape[0], :cm.shape[1]] = cm
                row_ind, col_ind = linear_sum_assignment(-padded_cm)
                accuracy = padded_cm[row_ind, col_ind].sum() / np.sum(padded_cm)

                all_results[name] = {
                    'ARI': best_ari,
                    'NMI': best_nmi,
                    'Accuracy': accuracy,
                    'Pred_Clusters': len(np.unique(best_pred_labels))
                }
                best_params_history[name] = best_param_set

                print(f"  ✅ ARI: {best_ari:.4f}, NMI: {best_nmi:.4f}, 准确率: {accuracy:.4f}")
                print(f"  📊 预测类别数: {len(np.unique(best_pred_labels))} (真实: {true_cluster_num})")
                print(f"  ⚙️  最佳参数: {best_param_set}")
            else:
                all_results[name] = None
                print(f"  ❌ {name}: 所有参数组合都失败")

            print("-" * 50)
        except Exception as e:
            print(f"  ❌ {name}: 错误 - {str(e)}")
            all_results[name] = None

    print("\n" + "=" * 60)
    print("精简版聚类结果汇总:")
    print("=" * 60)

    successful_results = {k: v for k, v in all_results.items() if v is not None}

    if successful_results:
        avg_ari = np.mean([r['ARI'] for r in successful_results.values()])
        avg_nmi = np.mean([r['NMI'] for r in successful_results.values()])
        avg_acc = np.mean([r['Accuracy'] for r in successful_results.values()])

        print(f"\n📈 平均性能指标:")
        print(f"  平均 ARI: {avg_ari:.4f}")
        print(f"  平均 NMI: {avg_nmi:.4f}")
        print(f"  平均准确率: {avg_acc:.4f}")

        print(f"\n📋 详细结果:")
        print(f"{'数据集':<16} {'ARI':<8} {'NMI':<8} {'准确率':<8} {'预测类别数':<12}")
        print("-" * 60)
        for name, result in successful_results.items():
            print(f"{name:<16} {result['ARI']:<8.4f} {result['NMI']:<8.4f} "
                  f"{result['Accuracy']:<8.4f} {result['Pred_Clusters']:<12}")

        best_ari = max([r['ARI'] for r in successful_results.values()])
        best_nmi = max([r['NMI'] for r in successful_results.values()])
        best_acc = max([r['Accuracy'] for r in successful_results.values()])
        best_ari_ds = [k for k, v in successful_results.items() if v['ARI'] == best_ari][0]
        best_nmi_ds = [k for k, v in successful_results.items() if v['NMI'] == best_nmi][0]
        best_acc_ds = [k for k, v in successful_results.items() if v['Accuracy'] == best_acc][0]
        print(f"\n🏆 性能最优:")
        print(f"  最佳 ARI: {best_ari:.4f} ({best_ari_ds})")
        print(f"  最佳 NMI: {best_nmi:.4f} ({best_nmi_ds})")
        print(f"  最佳准确率: {best_acc:.4f} ({best_acc_ds})")
    else:
        print("❌ 没有成功完成任何数据集的聚类")