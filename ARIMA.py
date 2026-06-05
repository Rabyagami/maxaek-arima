import numpy as np

class CustomARIMA:
    def __init__(self, p, d, q):
        self.p = p
        self.q = q
        self.d = d

        #stored the fitted coefficients
        self.AR_coeff = None
        self.MA_coeff = None
        self.AR_lag = None
        self.MA_lag = None

        #stored fitted data
        self.y = None
        self.y_diff = None
        self.res = None

    # 1. differencing the original data
    def difference(self, y, d=1):
        result = np.array(y, dtype=float)
        if d == 0:
          return result
        else:
          return np.diff(result, n = d)

    # 2. Get lags
    def get_lags(self, pattern = 'standard', order = 4 ):
      if pattern == 'standard':
        return list(range(1, order+1))
      elif pattern == 'squared':
        return [i**2 for i in range(1, order+1)]
      else:
        raise ValueError('Invalid pattern. Choose: standard or squared')

    # 3. Lag matrix
    def build_lag_matrix(self, y, lags):
      max_lag = max(lags)
      n_sample = len(y) - max_lag

      if n_sample <= 0:
        return None, None

      X = np.zeros((n_sample, len(lags)+1))
      y_actual = np.zeros(n_sample)

      for i in range(n_sample):
            X[i, 0] = 1
            for j, lag in enumerate(lags):
                X[i, j+1] = y[max_lag + i - lag]
            y_actual[i] = y[max_lag + i]
      return X, y_actual

    # 4. Objective function of MaxAEk
    def MAE(self, coeff, X, y):
      errors = np.abs(y - X @ coeff)
      MAE = np.mean(errors)
      return MAE

    def MaxAE(self, coeff, X, y):
      errors = np.abs(y - X @ coeff)
      MaxAE = np.max(errors)
      return MaxAE

    def MaxAEk(self, coeff, X, y, k):
      # MaxAEk where k = [0, 0.1, 0.2, 0.5, 1, 2]
      errors = np.abs(y - X @ coeff)
      R = int(len(errors) * (1-(k/100)))
      MaxAEk = np.partition(errors,R-1)[:R].max()
      return MaxAEk

    # Warm start for PSO uing LSQ (baseline)
    def fit_LSQ(self, X, y):
      result = np.linalg.lstsq(X, y, rcond=None)
      return result[0]

    # fit PSO
    def fit_PSO(self, X, y, objective, n_particles=30,
                max_iter=200, w=0.7, c1=1.5, c2=1.5, seed=None):

      if seed is not None:
        np.random.seed(seed)

      n_coeffs = X.shape[1]
      sigma = np.std(y)
      intercept_half = 5.0 * sigma if sigma > 1e-10 else 5.0
      bounds = np.array([(-intercept_half, intercept_half)] + [(-2.0, 2.0)] * (n_coeffs - 1))
      lower = bounds[:,0]
      upper = bounds[:,1]

      # initialize_swarm
      positions = np.random.uniform(bounds[:,0], bounds[:,1], (n_particles, n_coeffs))
      velocities = np.random.uniform(-1, 1, positions.shape)

      # particle[0] using LSQ warm start
      lsq_coeff = self.fit_LSQ(X, y)
      positions[0] = lsq_coeff

      # fitness
      fitness = np.array([objective(positions[i]) for i in range(n_particles)])

      personal_best_position = positions.copy()
      personal_best_fitness = fitness.copy()
      best_idx = np.argmin(personal_best_fitness)
      global_best_position = personal_best_position[best_idx].copy()
      global_best_fitness = personal_best_fitness[best_idx].copy()
      diversity_history = []

      for t in range(max_iter):
        n_particles, n_dims = positions.shape  #tuple with two variables
        r1 = np.random.uniform(0, 1, ( n_particles, n_dims))
        r2 = np.random.uniform(0, 1, ( n_particles, n_dims))
        new_velocities =(w * velocities + c1 * r1 * (personal_best_position - positions) +
                        c2 * r2 * (global_best_position - positions))

        # update positions
        new_positions = positions + new_velocities
        new_positions = np.clip(new_positions, lower, upper)
        positions = new_positions
        velocities = new_velocities

        diversity = np.mean(np.std(positions, axis=0))
        diversity_history.append(diversity)

        # evaluate fitness
        new_fitness = np.array([objective(new_positions[i]) for i in range(n_particles)])

        #personal best using mask
        new_personal_best_mask = new_fitness < personal_best_fitness
        personal_best_fitness[new_personal_best_mask] = new_fitness[new_personal_best_mask]
        personal_best_position[new_personal_best_mask] = new_positions[new_personal_best_mask]

        #find the best
        best_idx = np.argmin(personal_best_fitness)

        #Update global best
        if personal_best_fitness[best_idx] < global_best_fitness:
          global_best_position = personal_best_position[best_idx].copy()
          global_best_fitness = personal_best_fitness[best_idx]

      return global_best_position, diversity_history
        

    # main fitting
    def fit(self, y, objective='MaxAE', k=0, pattern='standard', seed=None):
      self.y = y
      self.y_diff = self.difference(y, self.d)
      self.AR_lag = self.get_lags(pattern, self.p)
      X, y_actual = self.build_lag_matrix(self.y_diff, self.AR_lag)

      if objective == 'MAE':
          obj_func = lambda c: self.MAE(c, X, y_actual)
      elif objective == 'MaxAE':
          obj_func = lambda c: self.MaxAE(c, X, y_actual)
      elif objective == 'MaxAEk':
          obj_func = lambda c: self.MaxAEk(c, X, y_actual, k)
      else:
          raise ValueError(f'Unknown objective: {objective}')

      coeff, diversity = self.fit_PSO(X, y_actual, obj_func, seed=seed)
      self.AR_coeff = coeff
      self.res = y_actual - X @ coeff

      return self

    # prediction
    def walk_forward_predict(self, y, train_size):
      if self.AR_coeff is None:
        raise ValueError ('Model need to be fitted')
      
      predictions_original_scale = []
            
      # 1. Difference
      y_diff = self.difference(y, d=self.d)
      y_test = len(y) - train_size

      for t in range (y_test):

        # 2. Predict next diff (scaled)
          pred_diff = self.AR_coeff[0] # intercept
          diff_idx = (train_size - self.d) + t
          for j, lag in enumerate(self.AR_lag):
            pred_diff += self.AR_coeff[j+1] * y_diff[diff_idx-lag]
              
        # 3. Undifference (scaled space)
          last_val_scaled = y[train_size + t - 1]
          pred_val_scaled = last_val_scaled + pred_diff
          predictions_original_scale.append(pred_val_scaled)
              
      return np.array(predictions_original_scale)

    # evaluation metrics using MAE and MaxAE for every k tolerant
    def evaluate(self, y_true, y_pred):
        errors = np.abs(y_true - y_pred)
        sorted_errors = np.sort(errors)
        n = len(errors)

        metrics = {
            'MAE': np.mean(errors),
            'MaxAE': np.max(errors),
        }

        # scale-invariant metric for cross-series comparison
        denom = (np.abs(y_true) + np.abs(y_pred)) / 2
        mask = denom > 0
        if mask.any():
            metrics['sMAPE'] = np.mean(errors[mask] / denom[mask]) * 100

        for k in [0.1, 0.2, 0.5, 1, 2]:
            R = int(n * (1 - k/100))
            if R > 0:
                metrics[f'MaxAE_{k}'] = np.max(sorted_errors[:R])

        return metrics