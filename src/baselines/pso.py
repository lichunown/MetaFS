import numpy as np
from numpy.random import rand
# from .functionHO import Fun
import time
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from .base import FS


# error rate
def error_rate(xtrain, ytrain, x, opts):
    # parameters
    k = opts['k']
    fold = opts['fold']
    xt = fold['xt']
    yt = fold['yt']
    xv = fold['xv']
    yv = fold['yv']

    # Define selected features
    xtrain = xt[:, np.where(x == 1)[0]]
    xvalid = xv[:, np.where(x == 1)[0]]

    # Training
    mdl = KNeighborsClassifier(n_neighbors=k)
    #     mdl = SVC()
    mdl.fit(xtrain, yt)
    # Prediction
    ypred = mdl.predict(xvalid)
    acc = np.sum(yv == ypred) / len(yv)
    error = 1 - acc

    return error


def Fun(xtrain, ytrain, x, opts):
    # Parameters
    alpha = 0.99
    beta = 1 - alpha
    # Original feature size
    max_feat = len(x)
    # Number of selected features
    num_feat = np.sum(x == 1)
    # Solve if no feature selected
    if num_feat == 0:
        cost = 1
    else:
        # Get error rate
        error = error_rate(xtrain, ytrain, x, opts)
        # Objective function
        cost = alpha * error + beta * (num_feat / max_feat)

    return cost


def init_position(lb, ub, N, dim):
    X = np.zeros([N, dim], dtype='float')
    for i in range(N):
        for d in range(dim):
            X[i, d] = lb[0, d] + (ub[0, d] - lb[0, d]) * rand()

    return X


def init_velocity(lb, ub, N, dim):
    V = np.zeros([N, dim], dtype='float')
    Vmax = np.zeros([1, dim], dtype='float')
    Vmin = np.zeros([1, dim], dtype='float')
    # Maximum & minimum velocity
    for d in range(dim):
        Vmax[0, d] = (ub[0, d] - lb[0, d]) / 2
        Vmin[0, d] = -Vmax[0, d]

    for i in range(N):
        for d in range(dim):
            V[i, d] = Vmin[0, d] + (Vmax[0, d] - Vmin[0, d]) * rand()

    return V, Vmax, Vmin


def binary_conversion(X, thres, N, dim):
    Xbin = np.zeros([N, dim], dtype='int')
    Xbin[np.where(X > thres)] = 1
    return Xbin


def boundary(x, lb, ub):
    if isinstance(lb, (int, float)):
        x[np.where(x < lb)] = lb
        x[np.where(x > ub)] = ub
    else:
        x[np.where(x < lb)] = lb.repeat(len(x), axis=0)[np.where(x < lb)]
        x[np.where(x > ub)] = ub.repeat(len(x), axis=0)[np.where(x > ub)]
    return x


def jfs(xtrain, ytrain, opts):
    # Parameters
    ub = 1
    lb = 0
    thres = 0.5
    w = 0.9  # inertia weight
    c1 = 2  # acceleration factor
    c2 = 2  # acceleration factor

    N = opts['N']
    max_iter = opts['T']
    if 'w' in opts:
        w = opts['w']
    if 'c1' in opts:
        c1 = opts['c1']
    if 'c2' in opts:
        c2 = opts['c2']
    if 'thres' in opts:
        thres = opts['thres']
        # Dimension

    dim = np.size(xtrain, 1)
    if np.size(lb) == 1:
        ub = ub * np.ones([1, dim], dtype='float')
        lb = lb * np.ones([1, dim], dtype='float')

    # Initialize position & velocity
    X = init_position(lb, ub, N, dim)
    V, Vmax, Vmin = init_velocity(lb, ub, N, dim)

    # Pre
    fit = np.zeros([N, 1], dtype='float')
    Xgb = np.zeros([1, dim], dtype='float')
    fitG = float('inf')
    Xpb = np.zeros([N, dim], dtype='float')
    fitP = float('inf') * np.ones([N, 1], dtype='float')
    curve = np.zeros([1, max_iter], dtype='float')
    t = 0
    _last_time = time.time()
    print('PSO Init [ok].')

    while t < max_iter:
        # Binary conversion
        Xbin = binary_conversion(X, thres, N, dim)
        # Fitness
        for i in range(N):
            print(f'\r{t}/{max_iter}     {i}/{N}          use_time:{time.time() - _last_time}s', end='')
            _last_time = time.time()
            fit[i, 0] = Fun(xtrain, ytrain, Xbin[i, :], opts)
            if fit[i, 0] < fitP[i, 0]:
                Xpb[i, :] = X[i, :]
                fitP[i, 0] = fit[i, 0]
            if fitP[i, 0] < fitG:
                Xgb[0, :] = Xpb[i, :]
                fitG = fitP[i, 0]

        # Store result
        curve[0, t] = fitG.copy()
        print("Iteration:", t + 1)
        print("Best (PSO):", curve[0, t])
        t += 1

        r1 = np.random.rand(N, dim)
        r2 = np.random.rand(N, dim)
        V = w * V + c1 * r1 * (Xpb - X) + c2 * r2 * (Xgb - X)
        V = boundary(V, Vmin, Vmax)
        X = X + V
        X = boundary(X, lb, ub)

        # for i in range(N):
        #     for d in range(dim):
        #         # Update velocity
        #         r1     = rand()
        #         r2     = rand()
        #         V[i,d] = w * V[i,d] + c1 * r1 * (Xpb[i,d] - X[i,d]) + c2 * r2 * (Xgb[0,d] - X[i,d])
        #         # Boundary
        #         V[i,d] = boundary(V[i,d], Vmin[0,d], Vmax[0,d])
        #         # Update position
        #         X[i,d] = X[i,d] + V[i,d]
        #         # Boundary
        #         X[i,d] = boundary(X[i,d], lb[0,d], ub[0,d])

    # Best feature subset
    Gbin = binary_conversion(Xgb, thres, 1, dim)
    Gbin = Gbin.reshape(dim)
    pos = np.asarray(range(0, dim))
    sel_index = pos[Gbin == 1]
    num_feat = len(sel_index)
    # Create dictionary
    pso_data = {'sf': sel_index, 'c': curve, 'nf': num_feat}

    return pso_data


class PSOSelect(FS):
    def __init__(self, N, T, thres=0.5, k=5):
        super().__init__(k)
        self.N = N  # agents
        self.T = T  # iteration
        self.k = k  # KNN cluster
        self.result = None
        self.thres = thres

    def fit(self, x, y, eval_x=None, eval_y=None):
        fold = {'xt': x, 'yt': y, 'xv': eval_x, 'yv': eval_y}
        res = jfs(x, y, {'N': self.N, 'T': self.T, 'k': self.k, 'thres':self.thres, 'fold': fold})
        self.result = res

    def select(self, k=None):
        return self.result['sf']
