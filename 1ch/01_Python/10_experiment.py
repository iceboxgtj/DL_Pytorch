import numpy as np

def run_experiment(data):
    return np.mean(data)

print(run_experiment(np.array([1, 2, 3, 4])))
