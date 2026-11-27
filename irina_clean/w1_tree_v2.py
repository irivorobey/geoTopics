import pandas as pd
import numpy as np
from scipy import sparse
from typing import Optional, List

np.seterr(divide='ignore', over='ignore', invalid='ignore')

class W1Tree():

    def __init__(
            self,
            df_tree: pd.DataFrame,
            level_columns: Optional[List[str]] = None,
            weight_list: Optional[List[float]] = None,
            weight_base = 10.0,
            norm: float = 1
        ):

        """
        Initialize the W1TreeDistance object.
        This class computes Wasserstein-1 (Earth Mover's) distances between 
        distributions supported on the leaves of a hierarchical tree.

        Parameters
        ----------
        df_tree : pd.DataFrame
            DataFrame describing the hierarchical tree structure. Each column 
            corresponds to a level in the hierarchy, and each row represents 
            a path from the root to a leaf.

        level_columns : list of str, optional
            Ordered list of column names defining the hierarchy levels.
            If None, all columns of `df_tree` are used.

        weight_list : list of float, optional
            Weights associated with each level of the tree. Must have the same 
            length as the number of levels. If None, default exponentially 
            decaying weights are used.

        norm : optional
            Maximum distance on a tree.

        Notes
        -----

        - The tree is augmented with an artificial root node.
        - The adjacency and distance matrices are precomputed for efficiency.

        """

        df_tree_root = df_tree.drop_duplicates().copy()
        df_tree_root.insert(0, "root", 0)
        self._df_tree = df_tree_root

        self._level_columns = level_columns
        self._n_by_levels = None
        self._n_leaves = len(df_tree_root.index)
        self._df_tree = df_tree_root[self.level_columns].sort_values(self.level_columns)

        if weight_list is None:
            a = norm / (2 * (1 / (weight_base ** np.arange(len(self._level_columns))))[1:].sum())
            self._weight_list = a * (weight_base ** np.arange(0, -len(self._level_columns), -1))
            # self._weight_list = a * (weight_base ** np.arange(0, len(self._level_columns), 1))
        else:
            # TODO: check size (the same as level_list)
            self._weight_list = weight_list
    
        self._adjacency_matrix = self.get_tree_adjacency_matrix()
        self.__distance_matrix = self.__get_distance_matrix()
        self._B_sparse = None
        
        return

    @property
    def distance_matrix(self):
        """
        Wasserstein distance transformation matrix.

        Returns
        -------
        np.ndarray
            Matrix used to transform differences of leaf distributions into 
            Wasserstein distances.
        """
        return self.__distance_matrix

    @property
    def level_columns(self):
        """
        List of columns defining the hierarchical levels.

        Returns
        -------
        list of str
            Ordered list of level column names.
        """
        if self._level_columns is None:
            self._level_columns = self._df_tree.columns.tolist()
        return self._level_columns

    @property
    def ordered_leaves(self):
        """
        Ordered list of leaf nodes.

        Returns
        -------
        list
            Leaf identifiers corresponding to the last level of the hierarchy,
            sorted according to the internal tree representation.
        """
        return self._df_tree[self.level_columns[-1]].to_list()

    @property
    def n_by_levels(self):
        """
        Number of unique nodes at each level of the tree.
        
        Returns
        -------
        np.ndarray
            Array where each entry corresponds to the number of unique nodes 
            at a given level.
        """
        if self._n_by_levels is None:
            n_by_levels = []
            for level in self.level_columns:
                n_by_levels.append(self._df_tree[level].nunique())
            self._n_by_levels = np.array(n_by_levels)
        return self._n_by_levels

    def get_tree_adjacency_matrix(
            self,
        ) -> np.ndarray:
        """
        Construct the adjacency matrix of the hierarchical tree.
        The adjacency matrix encodes directed edges from parent nodes to 
        child nodes across consecutive levels.

        Returns
        -------
        np.ndarray
            A square binary matrix of shape (n_nodes, n_nodes), where entry 
            (i, j) is 1 if there is an edge from node i to node j, and 0 otherwise.

        Notes
        -----
        - Nodes are indexed in the order they appear across levels.
        - Only edges between consecutive levels are considered.
        """
        
        # Build mapping from node values to indices
        node_to_idx = {}
        idx_counter = 0
        
        for level in self.level_columns:
            for node in self._df_tree[level].unique():
                if node not in node_to_idx:
                    node_to_idx[node] = idx_counter
                    idx_counter += 1
        
        adj_matrix_size = len(node_to_idx)
        adj_matrix = np.zeros((adj_matrix_size, adj_matrix_size), dtype=np.int8)
        
        # Build edges between consecutive levels
        prev_level = self.level_columns[0]
        
        for level in self.level_columns[1:]:
            # Get unique parent-child relationships
            edges = self._df_tree[[prev_level, level]].drop_duplicates()
            
            # Vectorized assignment
            parent_indices = edges[prev_level].map(node_to_idx).values
            child_indices = edges[level].map(node_to_idx).values
            adj_matrix[parent_indices, child_indices] = 1
            
            prev_level = level
        
        return adj_matrix

    @property
    def weight_array(self):
        """
        Expanded weight vector aligned with all tree nodes.
        Each level weight is repeated according to the number of nodes 
        at that level.

        Returns
        -------

        np.ndarray
            One-dimensional array of weights corresponding to all nodes 
            in the tree.
        """
        weights = []
        n_by_levels = self.n_by_levels
        for i in range(len(self._n_by_levels)):
            weights += [self._weight_list[i]] * n_by_levels[i]
        weights_array = np.array(weights).T
        return weights_array

    def __get_distance_matrix(
            self
        ):
        """
        Compute the Wasserstein distance transformation matrix.
        This matrix encodes the contribution of each node in the tree to 
        the Wasserstein-1 distance between distributions on the leaves.

        Returns
        -------
        np.ndarray
            Matrix used to transform differences of leaf distributions into 
            Wasserstein distances.

        Notes
        -----
        - The computation is based on a block decomposition of the adjacency matrix.
        - Internal nodes and leaves are treated separately.
        - Matrix inversion is used; numerical issues may arise if the matrix 
        is ill-conditioned.
        """
        adj_matrix = self._adjacency_matrix
        
        n_nodes = self._adjacency_matrix.shape[0]
        n_leaves = self._n_leaves
        n_internal = n_nodes - n_leaves 

        adj_internal = adj_matrix[: n_internal, : n_internal]
        adj_leaves = adj_matrix[: n_internal, n_internal:]

        q11 = np.linalg.inv(np.eye(n_internal) - adj_internal)
        q12 = np.matmul(q11, adj_leaves)
        q21 = np.zeros((n_leaves, n_internal))
        q22 = np.eye(q12.shape[1])

        r1 = np.concatenate([q11, q12], axis=1)
        r2 = np.concatenate([q21, q22], axis=1)
        wass_array = np.concatenate([r1, r2])
        return np.tile(self.weight_array, (wass_array.shape[1], 1)).T * wass_array

    def dist(self, df1: pd.DataFrame, df2: pd.DataFrame):
        """
        Compute pairwise Wasserstein-1 distances between two sets of distributions.

        Parameters
        ----------

        df1 : pd.DataFrame
            First set of distributions. Rows correspond to observations and 
            columns correspond to leaf nodes.

        df2 : pd.DataFrame
            Second set of distributions, with the same structure as `df1`.

        Returns
        -------
        pd.DataFrame
            DataFrame of pairwise distances with rows indexed by `df1` and 
            columns indexed by `df2`.

        Notes
        -----
        - Input dataframes are aligned to the tree leaves; missing values are 
        filled with zeros.

        - The computation is fully vectorized for efficiency.

        - The result is reshaped into a pivot table format.
        """
        df1_aligned = df1.T.reindex(self.ordered_leaves).T.fillna(0)
        df2_aligned = df2.T.reindex(self.ordered_leaves).T.fillna(0)

        index1 = df1_aligned.index.to_list()
        index2 = df2_aligned.index.to_list()
        iterables = [index1, index2]
        m_index = pd.MultiIndex.from_product(iterables, names=["first", "second"])

        df_cross = (
            df1_aligned
            .merge(df2_aligned, how="cross")
        )

        diff_array = (df_cross.values[:, :len(self.ordered_leaves)] - df_cross.values[:, -len(self.ordered_leaves):])
        dist_array = np.sum((np.abs(self.__distance_matrix[:, -self._n_leaves:] @ diff_array.T)), axis=0)
        self._test = (np.abs(self.__distance_matrix[:, -self._n_leaves:] @ diff_array.T))
        self._test2 =  diff_array
        return pd.DataFrame(dist_array,
                            index=m_index,
                            columns=["distance"]).reset_index().pivot(index="first", columns="second").droplevel(0, axis=1)

    def project_to_simplex(self, v):
        """
        Euclidean projection of v onto the probability simplex:
            {x : x >= 0, sum(x) = 1}
        """
        v = v.flatten()
        n = len(v)
        u = np.sort(v)[::-1]  # sort descending
        cssv = np.cumsum(u)

        rho = np.nonzero(u * np.arange(1, n + 1) > (cssv - 1))[0][-1]
        theta = (cssv[rho] - 1) / (rho + 1)

        w = np.maximum(v - theta, 0)
        return np.array([w]).T

    # ------------------------------------------------------------------
    # Fixed-support tree-Wasserstein barycenter (FS-TWB)
    # Takezawa, Sato, Kozareva, Ravi, Yamada. "Fixed Support Tree-Sliced
    # Wasserstein Barycenter", AISTATS 2022 (Algorithm 2, FastPSD).
    # ------------------------------------------------------------------

    @property
    def _B(self):
        """
        Sparse matrix B of the paper (Eq. 6), restricted to the rows that matter.

        B has one row per tree node and one column per leaf; B[v, l] = w_v if
        leaf l lies in the subtree of v, else 0.  Then  W1(a, a') = ||B (a - a')||_1.
        Rows that are non-zero for *every* leaf (the root, or any node that
        is an ancestor of all leaves) and rows with zero weight are dropped:
        they cancel in B(a - a_i) for probability vectors and would only
        inject floating-point noise into the subgradient.
        """
        if self._B_sparse is None:
            dense = self.__distance_matrix[:, -self._n_leaves:]
            nnz = np.count_nonzero(dense, axis=1)
            keep = (nnz > 0) & (nnz < self._n_leaves)
            self._B_sparse = sparse.csr_matrix(dense[keep])
        return self._B_sparse

    def barycenter(self,
                   df: pd.DataFrame,
                   init_step_size: Optional[float] = None,
                   step_size_decay: Optional[float] = 0.25,
                   max_iter: Optional[int] = 1000,
                   tie_tol: float = 1e-9,
                   return_history: bool = False
                   ):
        """
        Fixed-support tree-Wasserstein barycenter (FS-TWB) of a set of 
        distributions on the leaves of the tree.

        Solves   min_{a in simplex}  (1/N) sum_i W1_tree(a, a_i)
                 = min_a (1/N) sum_i || B a - B a_i ||_1
        with projected subgradient descent (Algorithm 1 of the paper), 
        using the sorting-based "FastPSD" evaluation of the subgradient and 
        of the objective (Algorithm 2, Eqs. 10-13), so that one iteration 
        costs O(|V| log N) instead of O(|V| N).

        Parameters
        ----------
        df : pd.DataFrame
            Rows are distributions, columns are leaf identifiers. Leaves 
            missing from `df` get probability 0 in every distribution. Each 
            row is normalised to sum to 1.

        init_step_size : float, optional
            gamma_1 in the paper. Step at iteration k is
            gamma_1 / ((k + 1) ** gamma_2 * ||g_k||_2). The paper uses a fixed 
            0.05, which only suits low-dimensional supports (e.g. 784 pixels): 
            with thousands of leaves it is far larger than the iterate itself 
            and the search never leaves the starting mean. If None (default), 
            gamma_1 = 0.1 * ||a_0||_2 is used so the step scales with the problem.

        step_size_decay : float
            gamma_2 in the paper (0 < gamma_2 <= 1).

        max_iter : int
            Number of subgradient iterations K.

        tie_tol : float
            Relative tolerance (w.r.t. the range of the node masses) under 
            which two node masses are considered tied, so that sign(0) = 0 
            is used in the subgradient instead of a floating-point-noise ±1.

        return_history : bool
            If True, also return the array of objective values f(a_k).

        Returns
        -------
        pd.DataFrame
            One-row DataFrame ("barycenter") over all leaves, in the order 
            of `ordered_leaves`. If `return_history`, a tuple (df, history).

        Notes
        -----
        - The barycenter lives on *all* leaves of the tree (fixed support), as 
        in the paper, and may therefore put mass on leaves that are zero in
        every input. The projection onto the simplex typically sets 
        most such entries to exactly zero.
        - The initial point is the arithmetic mean of the inputs.
        - The best iterate (lowest objective) is returned, not the last one.
        """
        leaves = self.ordered_leaves
        unknown = set(df.columns) - set(leaves)
        if unknown:
            raise ValueError(f"Columns not found among tree leaves: {sorted(unknown, key=str)[:5]} ...")

        A = df.T.reindex(leaves).T.fillna(0).to_numpy(dtype=float)
        if (A < 0).any():
            raise ValueError("Distributions must be non-negative.")
        A = A / A.sum(axis=1, keepdims=True)
        N = A.shape[0]

        if N == 1:
            return pd.DataFrame(A, columns=leaves, index=["barycenter"])

        B = self._B
        Bt = B.T.tocsr()
        V = B.shape[0]

        # ---- pre-computation (Algorithm 2, lines 3-12) ----------------
        BA = np.asarray(B @ A.T)                       # (V, N): b_i = B a_i
        BA_sorted = np.sort(BA, axis=1)                # sigma_j
        prefix = np.concatenate(                       # sum of the l smallest
            [np.zeros((V, 1)), np.cumsum(BA_sorted, axis=1)], axis=1)
        total = prefix[:, -1]                          # sum_i [b_i]_j

        # Row-wise binary search in one vectorised call: normalise to [0, 1],
        # shift row j by 2*j, flatten -> one globally sorted array.
        lo = BA_sorted.min()
        span = BA_sorted.max() - lo
        span = span if span > 0 else 1.0
        stride = 2.0
        row_off = stride * np.arange(V)
        flat = ((BA_sorted - lo) / span + row_off[:, None]).ravel()
        row_base = N * np.arange(V)
        rows = np.arange(V)

        def search(b, side, eps=0.0):
            q = np.clip((b - lo) / span + eps, -0.5, 1.5) + row_off
            return np.searchsorted(flat, q, side=side) - row_base

        def evaluate(a):
            b = B @ a
            # l_j - 1 in the paper's notation (number of b_i strictly below b)
            n_below = search(b, "left")
            f = (total - 2.0 * prefix[rows, n_below]
                 - (N - 2.0 * n_below) * b).sum() / N          # Eqs. (12)-(13)
            # z_j = sum_i sign(b_j - b_ij), with sign(0) = 0 (Eq. 11 / tie rule)
            z = search(b, "left", -tie_tol) + search(b, "right", tie_tol) - N
            return f, z

        # ---- projected subgradient descent (Algorithm 1 / 2) ----------
        a = A.mean(axis=0)
        if init_step_size is None:
            init_step_size = 0.1 * np.linalg.norm(a)
        a_best, f_best = a.copy(), np.inf
        history = []

        for k in range(max_iter + 1):
            f, z = evaluate(a)
            history.append(f)
            if f < f_best:
                f_best, a_best = f, a.copy()
            if k == max_iter:
                break

            g = (Bt @ z) / N
            g_norm = np.linalg.norm(g)
            if g_norm == 0:                 # 0 in the subdifferential -> optimal
                break
            step = init_step_size / ((k + 1) ** step_size_decay * g_norm)
            a = self.project_to_simplex(a - step * g).ravel()

        df_best = pd.DataFrame(a_best[None, :], columns=leaves, index=["barycenter"])
        if return_history:
            return df_best, np.array(history)
        return df_best