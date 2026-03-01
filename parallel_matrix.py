import numpy as np
import time
from multiprocessing import Pool, cpu_count

def multiply_row(data):
    row, B = data
    return np.dot(row, B)

if __name__ == "__main__":
    N = 800
    A = np.random.rand(N, N)
    B = np.random.rand(N, N)

    # SERIAL
    start = time.time()
    C1 = np.dot(A, B)
    end = time.time()
    serial_time = end - start

    # PARALLEL
    start = time.time()
    with Pool(cpu_count()) as p:
        C2 = p.map(multiply_row, [(row, B) for row in A])
    C2 = np.array(C2)
    end = time.time()
    parallel_time = end - start

    print("Jumlah Core:", cpu_count())
    print("Waktu Serial   :", serial_time)
    print("Waktu Parallel :", parallel_time)