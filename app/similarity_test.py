import numpy as np 

def calculate_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


if __name__ == "__main__":
    a=[1,2,3]
    b=[0,0,0]
    print(calculate_similarity(a, b))