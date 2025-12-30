import numpy as np
import matplotlib.pyplot as plt

# 目标函数 polynomial_function（计算平方和）
def polynomial_function(x):
    return np.sum(x ** 2)  # 计算平方和

# Logistic混沌映射初始化种群
def initialize_population_logistic(num_wolves, dim, lower_bound, upper_bound):
    population = np.zeros((num_wolves, dim))
    for j in range(dim):
        z = np.zeros(num_wolves)
        z[0] = np.random.rand()
        for i in range(1, num_wolves):
            z[i] = 4 * z[i - 1] * (1 - z[i - 1])
        population[:, j] = lower_bound[j] + (upper_bound[j] - lower_bound[j]) * z
    return np.clip(population, lower_bound, upper_bound)

# 计算收敛因子
def update_convergence_factor(t, max_iter):
    return np.pi / 4 * np.arccos(t / max_iter)

# 更新位置（自适应调整策略）
def update_position(population, alpha, beta, delta, a, lower_bound, upper_bound):
    r1, r2, r3 = np.random.rand(population.shape[0], population.shape[1]), np.random.rand(population.shape[0], population.shape[1]), np.random.rand(population.shape[0], population.shape[1])
    A1, A2, A3 = 2 * a * r1 - a, 2 * a * r2 - a, 2 * a * r3 - a
    C1, C2, C3 = 2 * r1, 2 * r2, 2 * r3

    D_alpha = np.abs(C1 * alpha - population)
    D_beta = np.abs(C2 * beta - population)
    D_delta = np.abs(C3 * delta - population)

    X1 = alpha - A1 * D_alpha
    X2 = beta - A2 * D_beta
    X3 = delta - A3 * D_delta

    Xbest = (X1 + X2 + X3) / 3

    # 判定值P
    P = (np.abs(A1) + np.abs(A2) + np.abs(A3)) / 3
    new_population = np.where(P < 1, X1 - Xbest * P, Xbest)

    return np.clip(new_population, lower_bound, upper_bound)

# 泊松跳跃扰动
def poisson_jump(population, best_position, lower_bound, upper_bound, lambda_=0.01, p=1.5, jump_prob=0.1):
    for i in range(len(population)):
        if np.random.rand() < jump_prob:  # 以一定概率进行跳跃
            u = np.random.rand()
            jump = lambda_ * np.sign(u - 0.5) * np.abs(population[i] - best_position) ** p
            population[i] += jump
            population[i] = np.clip(population[i], lower_bound, upper_bound)  # 确保边界约束
    return population

# IGWO主算法（结合泊松跳跃）
def IGWO_with_poisson_jump(num_wolves, dim, lower_bound, upper_bound, max_iter, lambda_=0.01, p=1.5, jump_prob=0.1):
    population = initialize_population_logistic(num_wolves, dim, lower_bound, upper_bound)
    fitness = np.array([polynomial_function(wolf) for wolf in population])

    # 初始化α、β、δ狼
    alpha = population[np.argmin(fitness)]
    beta = population[np.argsort(fitness)[1]]
    delta = population[np.argsort(fitness)[2]]

    best_fitness = np.min(fitness)
    best_position = alpha.copy()

    best_fitness_history = []
    for t in range(max_iter):
        a = update_convergence_factor(t, max_iter)
        population = update_position(population, alpha, beta, delta, a, lower_bound, upper_bound)

        # 泊松跳跃补充
        population = poisson_jump(population, best_position, lower_bound, upper_bound, lambda_, p, jump_prob)

        # 计算新的适应度
        fitness = np.array([polynomial_function(wolf) for wolf in population])
        alpha = population[np.argmin(fitness)]
        best_fitness = np.min(fitness)

        if best_fitness < np.min(best_fitness_history or [np.inf]):
            best_position = alpha.copy()

        beta = population[np.argsort(fitness)[1]]
        delta = population[np.argsort(fitness)[2]]

        best_fitness_history.append(best_fitness)

    return best_fitness_history

# 主函数
def main():
    num_wolves = 30
    dim = 30
    lower_bound = np.full(dim, -100)
    upper_bound = np.full(dim, 100)
    max_iter = 500
    num_runs = 30

    all_results = []
    final_best_fitness = []  # 保存每次运行的最终最优值

    for run in range(num_runs):
        print(f"运行第 {run + 1} 次...")
        best_fitness_history = IGWO_with_poisson_jump(num_wolves, dim, lower_bound, upper_bound, max_iter)
        all_results.append(best_fitness_history)
        final_best_fitness.append(best_fitness_history[-1])  # 保存每次运行的最终最优值

    # 统计结果
    best_value = np.min(final_best_fitness)
    worst_value = np.max(final_best_fitness)
    average_value = np.mean(final_best_fitness)
    std_deviation = np.std(final_best_fitness)

    print("\n统计结果:")
    print("最优值:", best_value)
    print("最差值:", worst_value)
    print("平均值:", average_value)
    print("标准差:", std_deviation)

    # 绘制统计结果的直方图
    plt.hist(final_best_fitness, bins=10, alpha=0.75, color="blue", edgecolor="black")
    plt.title("Fitness Distribution Across Runs")
    plt.xlabel("Best Fitness")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.show()

    # 绘制收敛曲线
    avg_results = np.mean(all_results, axis=0)
    plt.plot(avg_results, label="Average Convergence")
    plt.xlabel("Iterations")
    plt.ylabel("Best Fitness")
    plt.title("Convergence Curve with Poisson Jump")
    plt.legend()
    plt.grid()
    plt.show()

if __name__ == "__main__":
    main()
