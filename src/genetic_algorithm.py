# src/genetic_algorithm.py

import numpy as np
import random
from deap import base, creator, tools, algorithms
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')


class GeneticOptimizer:
    """Genetic Algorithm optimizer for ML hyperparameters."""
    
    def __init__(self, X, y, random_state=42):
        self.X = np.array(X)
        self.y = np.array(y)
        self.random_state = random_state
        random.seed(random_state)
        np.random.seed(random_state)
        
    def _setup_ga(self):
        """Setup DEAP GA components."""
        if hasattr(creator, 'FitnessMax'):
            del creator.FitnessMax
        if hasattr(creator, 'Individual'):
            del creator.Individual
        
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMax)
    
    def optimize_knn(self, n_generations=15, pop_size=20):
        """Optimize KNN hyperparameters."""
        print("\n🧬 Optimizing KNN...")
        self._setup_ga()
        
        toolbox = base.Toolbox()
        toolbox.register("n_neighbors", random.randint, 1, 30)
        toolbox.register("weights", random.randint, 0, 1)
        toolbox.register("p", random.randint, 1, 2)
        
        toolbox.register("individual", tools.initCycle, creator.Individual,
                        (toolbox.n_neighbors, toolbox.weights, toolbox.p), n=1)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        
        def evaluate(individual):
            model = KNeighborsClassifier(
                n_neighbors=max(1, int(individual[0])),
                weights='uniform' if individual[1] == 0 else 'distance',
                p=int(individual[2])
            )
            try:
                scores = cross_val_score(model, self.X, self.y, cv=5, scoring='accuracy')
                return (scores.mean(),)
            except:
                return (0.0,)
        
        toolbox.register("evaluate", evaluate)
        toolbox.register("mate", tools.cxTwoPoint)
        toolbox.register("mutate", tools.mutUniformInt, low=[1, 0, 1], up=[30, 1, 2], indpb=0.2)
        toolbox.register("select", tools.selTournament, tournsize=3)
        
        pop = toolbox.population(n=pop_size)
        
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("max", np.max)
        
        pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.7, mutpb=0.2,
                                        ngen=n_generations, stats=stats, verbose=True)
        
        best = tools.selBest(pop, k=1)[0]
        params = {
            'n_neighbors': max(1, int(best[0])),
            'weights': 'uniform' if best[1] == 0 else 'distance',
            'p': int(best[2])
        }
        
        print(f"✅ Best KNN params: {params}")
        return params, log
    
    def optimize_svm(self, n_generations=15, pop_size=20):
        """Optimize SVM hyperparameters."""
        print("\n🧬 Optimizing SVM...")
        self._setup_ga()
        
        toolbox = base.Toolbox()
        toolbox.register("C", random.uniform, -2, 3)
        toolbox.register("gamma", random.uniform, -4, 1)
        toolbox.register("kernel", random.randint, 0, 2)
        
        toolbox.register("individual", tools.initCycle, creator.Individual,
                        (toolbox.C, toolbox.gamma, toolbox.kernel), n=1)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        
        def evaluate(individual):
            kernel_map = {0: 'linear', 1: 'rbf', 2: 'poly'}
            model = SVC(
                C=10 ** individual[0],
                gamma=10 ** individual[1] if kernel_map[int(individual[2])] != 'linear' else 'scale',
                kernel=kernel_map[int(individual[2])],
                random_state=42
            )
            try:
                scores = cross_val_score(model, self.X, self.y, cv=5, scoring='accuracy')
                return (scores.mean(),)
            except:
                return (0.0,)
        
        toolbox.register("evaluate", evaluate)
        toolbox.register("mate", tools.cxBlend, alpha=0.5)
        toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.5, indpb=0.2)
        toolbox.register("select", tools.selTournament, tournsize=3)
        
        pop = toolbox.population(n=pop_size)
        
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("max", np.max)
        
        pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.7, mutpb=0.3,
                                        ngen=n_generations, stats=stats, verbose=True)
        
        best = tools.selBest(pop, k=1)[0]
        kernel_map = {0: 'linear', 1: 'rbf', 2: 'poly'}
        params = {
            'C': 10 ** best[0],
            'gamma': 10 ** best[1],
            'kernel': kernel_map[int(best[2])]
        }
        
        print(f"✅ Best SVM params: {params}")
        return params, log
    
    def optimize_random_forest(self, n_generations=15, pop_size=20):
        """Optimize Random Forest hyperparameters."""
        print("\n🧬 Optimizing Random Forest...")
        self._setup_ga()
        
        toolbox = base.Toolbox()
        toolbox.register("n_estimators", random.randint, 50, 200)
        toolbox.register("max_depth", random.randint, 5, 30)
        toolbox.register("min_samples_split", random.randint, 2, 20)
        toolbox.register("min_samples_leaf", random.randint, 1, 10)
        
        toolbox.register("individual", tools.initCycle, creator.Individual,
                        (toolbox.n_estimators, toolbox.max_depth,
                         toolbox.min_samples_split, toolbox.min_samples_leaf), n=1)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        
        def evaluate(individual):
            model = RandomForestClassifier(
                n_estimators=int(individual[0]),
                max_depth=int(individual[1]),
                min_samples_split=int(individual[2]),
                min_samples_leaf=int(individual[3]),
                random_state=42,
                n_jobs=-1
            )
            try:
                scores = cross_val_score(model, self.X, self.y, cv=5, scoring='accuracy')
                return (scores.mean(),)
            except:
                return (0.0,)
        
        toolbox.register("evaluate", evaluate)
        toolbox.register("mate", tools.cxTwoPoint)
        toolbox.register("mutate", tools.mutUniformInt,
                        low=[50, 5, 2, 1], up=[200, 30, 20, 10], indpb=0.2)
        toolbox.register("select", tools.selTournament, tournsize=3)
        
        pop = toolbox.population(n=pop_size)
        
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("max", np.max)
        
        pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.7, mutpb=0.2,
                                        ngen=n_generations, stats=stats, verbose=True)
        
        best = tools.selBest(pop, k=1)[0]
        params = {
            'n_estimators': int(best[0]),
            'max_depth': int(best[1]),
            'min_samples_split': int(best[2]),
            'min_samples_leaf': int(best[3])
        }
        
        print(f"✅ Best RF params: {params}")
        return params, log