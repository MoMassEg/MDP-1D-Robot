
import numpy as np

class ValueIteration:
    """Value Iteration Solver for Gymnasium Environments"""
    
    def __init__(self, env, theta=1e-6):
        self.env = env
        self.theta = theta
        self.n_states = env.observation_space.n
        self.n_actions = env.action_space.n
        self.gamma = env.gamma
        
        self.V = np.zeros(self.n_states)
        self.iteration_count = 0
        self.history = []
    
    def compute_q_value(self, state, action):
        """Compute Q(s,a)"""
        q_value = 0.0
        
        for next_state, prob in self.env.get_all_transitions(state, action):
            old_state = self.env.current_state
            self.env.current_state = state
            reward = self.env._get_reward(state, next_state)
            self.env.current_state = old_state
            
            q_value += prob * (reward + self.gamma * self.V[next_state])
        
        return q_value
    
    def bellman_update(self, state):
        """Apply Bellman optimality equation"""
        if state == self.env.terminal_state:
            return 0.0
        
        q_values = [self.compute_q_value(state, action) for action in range(self.n_actions)]
        return max(q_values)
    
    def iterate_once(self):
        """Perform one iteration"""
        delta = 0.0
        new_V = np.zeros(self.n_states)
        
        for state in range(self.n_states):
            new_V[state] = self.bellman_update(state)
            delta = max(delta, abs(new_V[state] - self.V[state]))
        
        self.V = new_V
        self.history.append(delta)
        return delta
    
    def solve(self, verbose=True):
        """Run value iteration until convergence"""
        if verbose:
            print("\n" + "="*60)
            print("VALUE ITERATION ALGORITHM")
            print("="*60)
        
        while True:
            delta = self.iterate_once()
            self.iteration_count += 1
            
            if verbose and self.iteration_count % 5 == 0:
                print("Iteration %d: delta = %.8f" % (self.iteration_count, delta))
            
            if delta < self.theta:
                break
        
        if verbose:
            print("\nConverged in %d iterations!" % self.iteration_count)
            print("\nOptimal Value Function V*(s):")
            for state in range(self.n_states):
                print("  V*(%d) = %.4f" % (state, self.V[state]))
            print("="*60)
        
        return self.V